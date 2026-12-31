"""Discover one fixed-cell, labelled transition from a local minimum.

Cartesian rows are always unwrapped in Å. Optimizer iterates are kept in that
frame, so crossing a periodic face never relies on guessing the nearest image of
a *final* pair of wrapped positions. Only basin comparison uses nearest images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from canvas.constants import AMU_TO_KG, EV_TO_JOULE
from canvas.core.geometry import minimum_image
from canvas.dimer.engine import DimerEngine
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.neb.rigid import stationary_basis
from canvas.neb.validation import projected_hessian
from canvas.relax.solvers import guarded_lbfgs

from .branches import (
    periodic_starts, refine_midpoint, same_path, transverse_directions,
)


class _Search(DimerEngine):
    """Count potential evaluations without changing the backend's identity."""

    def __init__(self, structure, potential, params):
        super().__init__(structure, potential, params)
        self.calls = 0

    def _evaluate_structure(self, state):
        self.calls += 1
        return super()._evaluate_structure(state)


def _coordinates(structure, active):
    """Keep the input labels and enforce a subset of its mobile components."""
    mask = np.asarray(active, bool)
    if mask.shape != (len(structure), 3) or not mask.any():
        raise ValueError("Expected at least one free Cartesian component")
    allowed = structure.selective_mask
    if allowed is not None and (mask & ~allowed).any():
        raise ValueError("An AKMC selection cannot release fixed components")
    state = structure.copy()
    state.selective_mask = mask
    if not np.isfinite(state.cartesian_coords).all():
        raise ValueError("Invalid input coordinates")
    return state


def _params(params):
    return {
        key: params[key]
        for key in (
            "force_tol", "max_iters", "max_step", "dimer_separation",
            "rotation_tol", "downhill_step", "derivative_method",
        )
        if key in params
    }


def _relax(probe, image, path):
    """Use the common bounded L-BFGS solver with unwrapped Cartesian variables.

    Relaxation's ordinary fractional-coordinate adapter wraps images and its
    per-component masks refer to lattice axes. Use the same Cartesian basis B
    as Dimer here, including for an oblique cell. For x = x0 + B q the energy
    gradient is -B.T F. Record accepted iterates, never line-search probes.
    """
    origin = image.cartesian_coords.ravel()
    basis = probe.basis
    state = image.copy()
    params = probe.params

    def positions(q):
        return (origin + basis @ q).reshape(-1, 3)

    def evaluate(q):
        nonlocal gradient
        state.cartesian_coords = positions(q)
        energy, forces = probe._evaluate_structure(state)
        gradient = -basis.T @ forces.ravel()
        return energy

    gradient = None
    path.append(origin.reshape(-1, 3).tolist())
    result = guarded_lbfgs(
        evaluate, np.zeros(basis.shape[1]), jac=lambda q: gradient,
        callback=lambda q: path.append(positions(q).tolist()),
        max_step=params["max_step"], maxiter=params["max_iters"],
        gtol=min(1e-6, params["force_tol"] / 3),
    )
    # A termination message alone cannot certify or rule out convergence.
    # Verify the physical vector force and Hessian at the final accepted q.
    state.cartesian_coords = positions(result.x)
    return state


def _stationary(probe, image, index, tol):
    """Check stationarity and compute the stable ordinary frequencies in Hz.

    B spans the free internal Cartesian directions. For the projected
    Hessian H = B.T (-dF/dx) B in eV/Å², the reduced mass-weighted eigenvalues
    are those of L.T H L with L L.T = B.T M^-1 B (masses in u). This follows
    from the nonzero spectrum of M^-1/2 B H B.T M^-1/2. Weighting after the
    rigid projection with an arithmetic mean mass would be incorrect.
    """
    q = image.cartesian_coords
    basis = stationary_basis(image, image.selective_mask, probe.basis)
    energy, force = probe._evaluate_structure(image)
    free = probe.basis @ (probe.basis.T @ force.ravel())
    maximum = float(np.linalg.norm(free.reshape(-1, 3), axis=1).max())
    result = dict(xyz=q.tolist(), energy_eV=energy, force_eV_A=maximum)
    if maximum > probe.params["force_tol"]:
        return dict(result, status="unconverged", reason="Force tolerance exceeded")
    h, asym = projected_hessian(probe, q, basis, probe.params["dimer_separation"])
    values, vectors = np.linalg.eigh(h)
    result.update(spectrum=values.tolist(), asymmetry=asym,
                  derivative_method=probe.hessian_method)
    if min(abs(values)) <= max(tol, asym):
        return dict(result, status="unresolved", reason="Soft mode or Hessian noise")
    if int((values < 0).sum()) != index:
        return dict(result, status="wrong_index", reason="Unexpected negative modes")
    masses = np.repeat(image.masses, 3)
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Expected positive atomic masses in u")
    lower = np.linalg.cholesky(basis.T @ (basis / masses[:, None]))
    eigen = np.linalg.eigvalsh(lower.T @ h @ lower)
    if (not np.isfinite(eigen).all() or np.any(eigen == 0)
            or np.count_nonzero(eigen < 0) != index):
        return dict(result, status="unresolved", reason="Invalid mass-weighted modes")
    factor = np.sqrt(EV_TO_JOULE / (1e-20 * AMU_TO_KG)) / (2 * np.pi)
    result["frequencies_hz"] = (np.sqrt(eigen[index:]) * factor).tolist()
    if index:
        # Both signs are followed. Fix the sign only for reproducible logs.
        mode = basis @ vectors[:, 0]
        if mode[np.argmax(abs(mode))] < 0:
            mode = -mode
        result["mode"] = mode.reshape(-1, 3).tolist()
        result["imaginary_hz"] = -float(factor * np.sqrt(-eigen[0]))
    result["status"] = "first_order" if index else "minimum"
    return result


def validate_initial(structure, potential, active, params) -> dict:
    """Relax and verify the initial basin in the selected Cartesian subspace."""
    state = _coordinates(structure, active)
    probe = _Search(state, potential, _params(params))
    path = []
    relaxed = _relax(probe, state, path)
    result = _stationary(probe, relaxed, 0, params.get("curvature_tol", 1e-5))
    if params.get("workdir"):
        folder = Path(params["workdir"])
        folder.mkdir(parents=True, exist_ok=True)
        atomic_dump_json({"path_A": path, "result": result}, folder / "initial.json")
    return dict(result, force_calls=probe.calls)


def match_residual(delta, structure, active, position_tol):
    """Return labelled minimum-image residuals and rigid-shift-free error.

    A common translation is allowed only along a fully mobile Cartesian axis.
    Align to the first labelled atom before averaging, so a shift near a cell
    face does not spuriously split the cloud. Keep any lattice winding outside
    the returned residual. Distances and displacement components are in Å.
    """
    residual = minimum_image(delta, structure.lattice, structure.pbc)
    distance = np.linalg.norm(residual, axis=1).max()
    axes = np.all(active, axis=0)
    if distance > position_tol and np.any(axes):
        shift = residual[0] * axes
        aligned = minimum_image(delta - shift, structure.lattice, structure.pbc)
        residual = aligned + shift
        distance = np.linalg.norm(aligned - aligned.mean(axis=0)*axes, axis=1).max()
    return residual, float(distance)


def _classify(state, saddle, minima, source_energy, params):
    """Orient one channel by its labelled return branch, preserving winding."""
    tol = params.get("position_tol", 0.01)
    threshold = params.get("energy_tol", 1e-5)
    initial = state.cartesian_coords
    delta = np.array([b["xyz"] for b in minima]) - initial
    matches = [match_residual(d, state, state.selective_mask, tol) for d in delta]
    reduced, distance = (np.asarray(array) for array in zip(*matches))
    matching = np.flatnonzero(distance <= tol)
    if not len(matching):
        return dict(status="disconnected", reason="Neither minimum returns to source")
    for idx in matching:
        if abs(minima[idx]["energy_eV"] - source_energy) > threshold:
            return dict(status="ambiguous", reason="Geometry and energy disagree")
    if len(matching) == 2:
        if np.max(np.linalg.norm(delta[0] - delta[1], axis=1)) <= tol:
            return dict(status="same_basin", reason="No labelled net displacement")
        if np.max(np.linalg.norm(reduced[0] - reduced[1], axis=1)) > tol:
            return dict(status="ambiguous", reason="Unresolved return geometry")
    start = min(matching, key=lambda j: np.linalg.norm(delta[j]))
    end = 1 - start
    # Shift every atom's entire path by the same lattice multiple needed
    # to align *its own* return image with the input. Do not wrap the hop.
    aligned = reduced[start]
    correction = aligned - delta[start]
    correction -= aligned.mean(axis=0) * state.selective_mask.all(axis=0)
    target = dict(minima[end])
    target["xyz"] = (np.asarray(target["xyz"]) + correction).tolist()
    saddle = dict(saddle)
    saddle["xyz"] = (np.asarray(saddle["xyz"]) + correction).tolist()
    return dict(
        status="connected", source_branch=int(start), saddle=saddle, target=target,
        displacement_A=(delta[end] + correction).tolist(),
        saddle_displacement_A=(np.asarray(saddle["xyz"]) - initial).tolist(),
        check_step=bool(np.any((distance > tol / 2) & (distance <= 2 * tol))),
    )


def _downhill(probe, source, saddle, source_energy, params, step, path, axis=None):
    """Release both signs of a unit vector. Keep the true saddle mode intact."""
    if axis is None:
        axis = np.asarray(saddle["mode"])
    minima = []
    for sign in (-1, 1):
        image = source.copy()
        image.cartesian_coords = (
            np.asarray(saddle["xyz"]) + sign * step * axis
        )
        branch = []
        path.append(branch)
        if params.get("verify_connectivity"):
            energy = probe._evaluate_structure(image)[0]
            if not np.isfinite(energy) or energy >= saddle["energy_eV"]:
                branch.append(image.cartesian_coords.tolist())
                minima.append(dict(status="non_descending",
                                   reason="Release did not lower the saddle energy"))
                continue
        minimum = _relax(probe, image, branch)
        verified = _stationary(probe, minimum, 0, params.get("curvature_tol", 1e-5))
        if verified["status"] != "minimum" and not params.get("verify_connectivity"):
            return dict(status="downhill_failed", reason=verified["reason"],
                        branch=verified)
        minima.append(verified)
    for endpoint in minima:
        if endpoint["status"] != "minimum":
            return dict(status="downhill_failed", reason=endpoint["reason"],
                        branch=endpoint, endpoints=minima)
    result = _classify(source, saddle, minima, source_energy, params)
    if params.get("verify_connectivity"):
        result["endpoints"] = minima
    return result


def _restart_directory(workdir):
    """Retain incomplete, unreadable records for diagnostics after a crash.

    A parseable Dimer checkpoint is handed to its native identity validator.
    Never silently re-use or replace an incompatible calculation.
    """
    folder = Path(workdir)
    retry = 0
    while (folder / "checkpoint.json").is_file():
        if load_checkpoint(folder / "checkpoint.json") is not None:
            return folder
        retry += 1
        folder = Path(workdir) / f"retry-{retry}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def search_attempt(
    structure, potential, active, params, attempt, seed, workdir
) -> dict:
    """Search once from an independently displaced copy of the current basin.

    The attempt number and centre index are zero-based. Persist the full
    unwrapped descent, including integer windings implicitly in the Cartesian
    positions. The calling engine owns the outer calculation identity.
    """
    state = _coordinates(structure, active)
    folder = _restart_directory(workdir)
    starts = periodic_starts(state, active) if params.get("periodic_seeds") else []
    if attempt < len(starts):
        atom, axis = starts[attempt]
        image = state.copy()
        probe = _Search(state, potential, _params(params))
        shift = np.zeros_like(state.cartesian_coords)
        shift[atom] = state.lattice[axis] / 2
        # Remove only a permitted translation, preserving all relative images.
        shift -= shift.mean(axis=0) * active.all(axis=0)
        image.cartesian_coords = state.cartesian_coords + shift
        result = dict(attempt=int(attempt), center=atom, periodic_axis=axis,
                      start_A=image.cartesian_coords.tolist())
        try:
            tol = params.get("curvature_tol", 1e-5)
            steps, error = refine_midpoint(probe, image, tol)
            result["iterations"] = steps
            if error:
                result.update(status="seed_unresolved", reason=error)
            else:
                result.update(_connect(probe, state, image, params, folder))
        except ValueError as exc:
            if "Coincident atoms" not in str(exc):
                raise
            result.update(status="overlap", reason=str(exc))
        result["force_calls"] = probe.calls
        atomic_dump_json(result, folder / "attempt.json")
        return result
    centers = np.flatnonzero(np.any(active, axis=1))
    center = int(centers[(attempt-len(starts)) % len(centers)])
    rng = np.random.default_rng(seed)
    direction = np.zeros_like(state.cartesian_coords)
    direction[center] = rng.normal(size=3) * state.selective_mask[center]
    # Remove only allowed translations, just as in Dimer's active basis.
    direction -= direction.mean(axis=0) * state.selective_mask.all(axis=0)
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        raise ValueError("No internal perturbation in the selected subspace")
    direction /= norm
    start = state.copy()
    start.cartesian_coords = (
        state.cartesian_coords + params["initial_displacement"] * direction
    )
    # Dimer's built-in relaxation wraps positions. Perform the two mandatory
    # downhill checks explicitly instead, using unwrapped Cartesian paths.
    checkpoint = folder / "checkpoint.json"
    controls = dict(
        _params(params), random_seed=int(seed), direction=direction.ravel().tolist(),
        output_prefix=str(folder / "dimer"), checkpoint_file=str(checkpoint),
        resume_calc=checkpoint.is_file(), downhill_check=False,
    )
    probe = _Search(start, potential, controls)
    result = dict(attempt=int(attempt), seed=int(seed), center=center,
                  direction=direction.tolist(), start_A=start.cartesian_coords.tolist())
    try:
        result.update(_discover(probe, state, params, folder))
    except RuntimeError as error:
        if "Dimer rotation failed" not in str(error):
            raise
        result.update(status="rotation_failed", reason=str(error))
    except ValueError as error:
        if "Coincident atoms" not in str(error):
            raise
        result.update(status="overlap", reason=str(error))
    result["force_calls"] = probe.calls
    atomic_dump_json(result, folder / "attempt.json")
    return result


def _discover(probe, state, params, folder):
    row = probe.run().searches[0]
    if row["status"] != "first_order":
        status = row["status"]
        if np.count_nonzero(np.asarray(row.get("spectrum", [])) < 0) > 1:
            status = "higher_order"
        return dict(status=status, reason="Dimer did not verify an index-one saddle",
                    final=row)
    image = state.copy()
    image.cartesian_coords = np.asarray(row["xyz"])
    result = _connect(probe, state, image, params, folder)
    return dict(result, iterations=row["step"])


def _connect(probe, state, image, params, folder):
    saddle = _stationary(probe, image, 1, params.get("curvature_tol", 1e-5))
    if saddle["status"] != "first_order":
        return saddle
    source_energy = params.get("source_energy_eV")
    if source_energy is None:
        source_energy = probe._evaluate_structure(state)[0]
    return _verify_connection(probe, state, saddle, source_energy, params, folder)


def _verify_connection(probe, state, saddle, source_energy, params, folder):
    """Check signed downhill releases before committing a reversible edge.

    Compare both labels and unwrapped displacements in Å. Equal wrapped
    endpoints can have different winding. A change of orientation, saddle
    image or product energy (eV) indicates a step-sensitive connection.
    """
    angle = params.get("branch_angle_deg")
    if angle is None:
        return _verify_axis(probe, state, saddle, source_energy, params, folder)
    params = dict(params, verify_connectivity=True)
    mode = np.asarray(saddle["mode"])
    fan = [(0., None)]
    for tangent in transverse_directions(probe, state, saddle):
        fan.extend((t, tangent) for t in (angle, angle / 2, -angle, -angle / 2))
    rows, trials = [], []
    for i, (theta, tangent) in enumerate(fan):
        # d = cos(theta) e_minus + sin(theta) t. Both e_minus and t
        # are unit Cartesian vectors in the internal subspace.
        radians = np.radians(theta)
        axis = mode if not i else np.cos(radians)*mode + np.sin(radians)*tangent
        out = folder if not i else folder / f"tilt-{i}"
        out.mkdir(parents=True, exist_ok=True)
        trial = _verify_axis(probe, state, saddle, source_energy, params, out, axis)
        trials.append(trial)
        rows.append(dict(angle_deg=theta, status=trial["status"],
                         endpoints=trial["branch_status"]))
    result = _select_path(trials, params)
    selected = None
    if result["status"] == "connected":
        selected = next(i for i, t in enumerate(trials) if result is t)
    diagnostics = dict(direction_checks=rows, selected_direction=selected,
                       bifurcation=_split(trials, params))
    atomic_dump_json(diagnostics, folder / "directions.json")
    result.pop("_minima", None)
    return dict(result, **diagnostics)


def _select_path(trials, params):
    """One saddle has one HTST flux. Never sum it over launch directions."""
    hits = [t for t in trials if t["status"] == "connected"]
    if any(not same_path(hits[0], hit, params) for hit in hits[1:]):
        return dict(status="branch_ambiguous",
                    reason="Distinct source-connected outcomes share one saddle")
    if trials[0]["status"] == "connected" or not hits:
        return trials[0]
    # An off-axis recovery needs two angular magnitudes on the same side,
    # each already verified at both release distances.
    for i in range(1, len(trials), 2):
        if all(t["status"] == "connected" for t in trials[i:i+2]):
            return trials[i]
    return dict(status="angle_sensitive", reason="Half-angle did not confirm hop")


def _split(trials, params):
    """Detect distinct verified basins on the same side of a saddle."""
    for side in (0, 1):
        ends = [t["_minima"][side] for t in trials
                if t["_minima"][side] is not None]
        for end in ends[1:]:
            if np.linalg.norm(np.subtract(end, ends[0]), axis=1).max() > (
                params["position_tol"]
            ):
                return True
    return False


def _verify_axis(probe, state, saddle, source_energy, params, folder, axis=None):
    path = []
    step = probe.params["downhill_step"]
    result = _downhill(probe, state, saddle, source_energy, params, step, path, axis)
    audit = dict(saddle=saddle, step_A=step, branches_A=path)
    if axis is not None:
        audit["release_axis"] = axis.tolist()
    strict = params.get("verify_connectivity", False)
    if result.pop("check_step", False) or strict:
        repeat = []
        second = _downhill(
            probe, state, saddle, source_energy, params, step / 2, repeat, axis
        )
        audit.update(second_branches_A=repeat, second_result=second)
        if strict:
            audit["first_result"] = dict(result)
            result.pop("endpoints")
        if result["status"] == "connected":
            if not _same_connection(result, second, params):
                result = dict(status="step_sensitive",
                              reason="Downhill endpoints changed")
        elif second["status"] == "connected":
            result.update(status="step_sensitive",
                          reason="Only the half step connected")
        if strict:
            result["branch_status"] = [
                [ep["status"] for ep in check["endpoints"]]
                for check in (audit["first_result"], second)
            ]
    if result["status"] == "connected":
        # Apply one fixed image correction per labelled atom on both paths.
        first = result["source_branch"]
        shift = np.subtract(result["saddle"]["xyz"], saddle["xyz"])
        audit.update(source_branch=first, shift_A=shift.tolist())
    if axis is not None:
        # Use only minima reproduced at the two release distances.
        result["_minima"] = [
            a["xyz"] if a["status"] == b["status"] == "minimum"
            and np.linalg.norm(np.subtract(a["xyz"], b["xyz"]), axis=1).max()
            <= params["position_tol"] else None
            for a, b in zip(audit["first_result"]["endpoints"], second["endpoints"])
        ]
    atomic_dump_json(audit, folder / "branches.json")
    return result


def _same_connection(first, second, params):
    if (second["status"] != "connected"
            or second["source_branch"] != first["source_branch"]):
        return False
    fields = ["displacement_A"]
    if params.get("verify_connectivity"):
        fields.append("saddle_displacement_A")
        energy = first["target"]["energy_eV"] - second["target"]["energy_eV"]
        if abs(energy) > params.get("energy_tol", 1e-5):
            return False
    return all(
        np.linalg.norm(np.subtract(first[key], second[key]), axis=1).max()
        <= params.get("position_tol", .01) for key in fields
    )
