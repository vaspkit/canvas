"""Explain native trial grids and decide on archived observations."""

import numpy as np

from canvas.core.response_fit import finite_array

from .assessment import assess_observations
from .plan import expanded
from .presets import inactive_axes
from .schema import resolve_convergence_params


def scan_plan(task, parameter, preset, observable, unit, lattice_a, pbc,
              cutoff_a, absolute_tolerance, relative_tolerance, *,
              explicit=None, method="finite_difference", replicas=1,
              stable_steps=2, observations=None):
    """Recommend a starting trial, preserving all explicit native settings.

    For a diagonal repeat, face spacing along reciprocal normal i is
    1/|A^-1[:,i]|. A cell wider than 2*cutoff is a geometric screen,
    never a convergence certificate or a bound on message-passing range.
    """
    a = finite_array(lattice_a, 2)
    flags = np.asarray(pbc)
    if (a.shape != (3, 3) or abs(np.linalg.det(a)) < 1e-12 or
            flags.shape != (3,) or flags.dtype.kind != "b" or
            preset not in ("fast", "standard", "accurate") or
            method not in ("finite_difference", "autodiff", "tdep", "auto") or
            not 0 < cutoff_a < np.inf):
        raise ValueError("Check lattice, periodic axes, preset, method and cutoff")
    fixed = dict(explicit or {})
    user = fixed.pop(parameter, None)
    config = dict(scan_task=task, scan_parameter=parameter, scan_values=[preset],
                  observable=observable, observable_unit=unit,
                  absolute_tolerance=absolute_tolerance,
                  relative_tolerance=relative_tolerance, stable_steps=stable_steps,
                  fixed_parameters=fixed, scan_replicas=replicas)
    native = resolve_convergence_params(config)
    if explicit is not None and parameter in explicit:
        # Validate an override separately from the proposed refinement ladder.
        from canvas.io.json_config import _typed_value, task_specs
        spec = next(x for x in task_specs(task) if x.name == parameter)
        _typed_value(user, spec, parameter)
    method = fixed.get("derivative_method", method)
    if fixed.get("phonon_method") == "tdep":
        method = "tdep"
    inactive = inactive_axes(task, [parameter], observable, method)
    values = [expanded(parameter, x, flags) for x in native["scan_values"]]
    if ((parameter in ("qpoint_mesh", "supercell_matrix") and not flags.any())
            or (task == "phonon" and parameter == "qpoint_mesh"
                and fixed.get("k_spacing", 0) > 0)):
        inactive = [parameter]
    if inactive:
        if observations:
            raise ValueError("Cannot certify a scan over an inactive control")
        return dict(status="inactive", parameters=explicit or {}, trials=[],
                    inactive=inactive)
    spacings = 1/np.linalg.norm(np.linalg.inv(a), axis=0)
    needed = np.where(flags, np.floor(2*cutoff_a/spacings).astype(int)+1, 1)
    suggested = values[0]
    if parameter == "supercell_matrix":
        suggested = np.maximum(needed, values[0]).tolist()
    start = {parameter: suggested, **(explicit or {})}
    rows = [] if observations is None else observations
    if len(rows) > len(values):
        raise ValueError("Excess observations")
    if rows and any(len(row) > replicas for row in rows):
        raise ValueError("More observations than the planned replica count")
    decision = None
    status = "planned"
    if rows:
        decision = assess_observations(values[:len(rows)], rows, observable, unit,
                                       absolute_tolerance, relative_tolerance,
                                       stable_steps, replicas)
        status = decision["status"]
    # A stable scalar does not override a supplied model-range screen.
    adequate = parameter != "supercell_matrix"
    if not adequate and rows:
        viable = [x for x in values[:len(rows)] if np.all(np.asarray(x) >= needed)]
        adequate = bool(viable)
        if status == "stable" and not np.all(np.asarray(decision["recommended"]) >= needed):
            decision["recommended"] = viable[0] if viable else None
    stop = status == "stable" and method != "auto" and adequate
    return dict(status=status, stop=stop, budget_used=len(rows),
                parameter_source="explicit" if parameter in (explicit or {}) else "preset",
                parameters=start, geometric_minimum=needed, trials=values,
                scan=config, assessment=decision, branch=method,
                geometric_screen_passed=adequate,
                requires_branch_confirmation=method == "auto")


def diagnose_run(*, frequencies_thz=None, zero_tol_thz=1e-5, converged=None,
                 nonfinite_fields=(), effective_samples=None, minimum_samples=None,
                 outside_domain=None):
    """Keep independent flags. Repeated negative modes suggest, not prove, instability.

    Supply matched modes in rows of independently refined calculations.
    Nonfinite fields are names, since JSON itself must stay finite.
    """
    issues = []

    def flag(kind, action, **details):
        issues.append(dict(kind=kind, action=action, **details))

    if any(x is not None and type(x) is not bool for x in (converged, outside_domain)):
        raise ValueError("Convergence and domain evidence must be boolean")
    if outside_domain:
        flag("extrapolation", "Check model coverage against labeled configurations")
    if nonfinite_fields:
        if not isinstance(nonfinite_fields, (list, tuple)) or not all(
                isinstance(x, str) and x for x in nonfinite_fields):
            raise ValueError("List the nonfinite field names")
        flag("numerical", "Inspect units, close contacts and raw tensors",
             fields=nonfinite_fields)
    if converged is False:
        flag("unconverged", "Review force and stress histories before interpretation")
    if effective_samples is not None or minimum_samples is not None:
        if not (effective_samples is not None and minimum_samples is not None
                and 0 <= effective_samples < np.inf and 0 < minimum_samples < np.inf):
            raise ValueError("Supply effective and minimum sample sizes together")
        if effective_samples < minimum_samples:
            flag("undersampled", "Extend independent blocks and recheck uncertainty")
    if frequencies_thz is not None:
        f = finite_array(frequencies_thz, 2)
        if not 0 <= zero_tol_thz < np.inf:
            raise ValueError("Require a nonnegative frequency tolerance")
        negative = f < -zero_tol_thz
        persistent = negative.all(axis=0) & (len(f) > 1)
        if persistent.any():
            flag("persistent_imaginary", "Displace along matched eigenvectors and relax",
                 modes=np.flatnonzero(persistent))
        uncertain = negative.any(axis=0) & ~persistent
        if uncertain.any():
            flag("unresolved_imaginary", "Check ASR, step and supercell dependence",
                 modes=np.flatnonzero(uncertain))
    return dict(issues=issues, status="review" if issues else "no_flag_in_supplied_data")
