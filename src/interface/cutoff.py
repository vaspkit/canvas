"""One-sided stationarity checks for fixed-cell EAM interface contacts."""

from typing import Optional

import numpy as np
from scipy.optimize import minimize

from canvas.core.neighborlist import half_neighbors
from canvas.core.structure import Structure
from canvas.potentials.empirical.eam import EAMPotential
from canvas.relax.solvers import InvalidGeometry, guarded_lbfgs
from canvas.surface.energy import evaluate


def _minimize_cartesian(objective, initial, steps, gtol):
    """Resume from the last accepted step if a geometry guard stops SciPy."""
    accepted = 0
    current = initial

    def remember(values):
        nonlocal current, accepted
        current = values.copy()
        accepted += 1

    options = dict(maxiter=steps, ftol=0.0, maxls=50, gtol=gtol)
    try:
        return minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            callback=remember,
            options=options,
        )
    except InvalidGeometry:
        # The native line search shortens infeasible steps before computing
        # the energy. Leave model failures and nonfinite outputs visible.
        options["maxiter"] -= accepted
        result = minimize(
            objective, current, jac=True, method=guarded_lbfgs, options=options
        )
        result.nit += accepted
        return result


def _contacts(struct: Structure, cutoff: float, free: np.ndarray):
    """Find disjoint cutoff pairs, folding equivalent normal-only images."""
    i, j, shifts, delta, radius = half_neighbors(
        struct.cartesian_coords, struct.lattice, struct.pbc, cutoff + 1e-6
    )
    active = (i != j) & (abs(radius - cutoff) <= 1e-6)
    pairs = {}
    for k in np.flatnonzero(active):
        a, b = sorted((i[k], j[k]))
        sign = 1 if i[k] == a else -1
        offset = sign * (shifts[k] @ struct.lattice)[free]
        height2 = cutoff**2 - np.sum(delta[k, ~free] ** 2)
        if height2 <= 1e-12:
            return None
        constraint = np.r_[offset, np.sqrt(height2)]
        if (a, b) in pairs and not np.allclose(
            pairs[a, b], constraint, atol=1e-10, rtol=0
        ):
            return None
        pairs[a, b] = constraint
    if not pairs or np.unique(list(pairs)).size != 2 * len(pairs):
        return None
    keys = sorted(pairs)
    i, j = np.array(keys).T
    constraints = np.array([pairs[key] for key in keys])
    return i, j, constraints[:, :-1], constraints[:, -1:]


def refine_cutoff(
    struct: Structure,
    potential: EAMPotential,
    force_tol: float,
    steps: int,
    *,
    validate=None,
) -> Optional[tuple[Structure, dict]]:
    """Polish a stalled contact without smoothing the potential or changing PBC.

    Return a copy and diagnostics only for continuous, isolated contacts
    whose two limiting forces point inward. The allowed Cartesian components
    must be all three or only z in an aligned slab. Distances are in Å.
    """
    if steps <= 0 or not isinstance(potential, EAMPotential):
        return None
    free = struct.selective_mask[0]
    normal_only = np.array_equal(free, [False, False, True]) and not np.any(
        struct.lattice[2, :2]
    )
    if not np.all(struct.selective_mask == free) or not (free.all() or normal_only):
        return None
    contacts = _contacts(struct, potential.cutoff, free)
    if contacts is None:
        return None
    i, j, offsets, target = contacts
    trial = struct.copy()
    xyz = struct.cartesian_coords.copy()
    start = evaluate(potential, struct)[0]

    def sample(values, offset):
        """Retract each pair at fixed midpoint and differentiate the map."""
        coords = values.reshape(len(xyz), -1).copy()
        delta = coords[j] - coords[i] + offsets
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        if np.any(norm < 1e-12):
            raise InvalidGeometry("Degenerate cutoff contact during relaxation")
        unit = delta / norm
        shift = 0.5 * (target + offset - norm) * unit
        coords[i] -= shift
        coords[j] += shift
        xyz[:, free] = coords
        trial.cartesian_coords = xyz
        if validate is not None:
            validate(trial)
        energy, forces, _ = evaluate(potential, trial)
        forces = forces[:, free]
        raw = np.linalg.norm(forces, axis=1).max()
        relative = 0.5 * (forces[j] - forces[i])
        radial = (relative * unit).sum(axis=1, keepdims=True)
        # d(R u)/dd = (R/|d|) (I - u u^T) with u = d/|d|.
        correction = (target + offset) / norm * (relative - radial * unit) - relative
        forces[i] -= correction
        forces[j] += correction
        return energy, forces, radial.ravel(), float(raw)

    def objective(values):
        energy, force, _, _ = sample(values, -1e-10)
        return energy, -force.ravel()

    result = _minimize_cartesian(
        objective, xyz[:, free].ravel().copy(), steps, min(1e-7, force_tol / 3)
    )
    # Probe each contact separately. Opposite jumps in energy must not cancel.
    objective(result.x)
    point = xyz[:, free].ravel().copy()
    probe = 1e-8
    inside, outside = np.empty(len(i)), np.empty(len(i))
    noise = 128 * np.finfo(float).eps * max(1.0, abs(start))
    tangent = 0.0
    for k in range(len(i)):
        offset = np.full_like(target, -1e-10)
        offset[k] = probe
        e_out, f_out, right, _ = sample(point, offset)
        offset[k] = -probe
        e_in, f_in, left, _ = sample(point, offset)
        inside[k], outside[k] = left[k], right[k]
        # Extrapolate each energy to the contact using its own radial force.
        jump = e_out - e_in + probe * (left[k] + right[k])
        if abs(jump) > noise or not left[k] > 0 > right[k]:
            return None
        tangent = max(tangent, np.linalg.norm(np.vstack((f_in, f_out)), axis=1).max())

    energy, force, _, raw = sample(point, -1e-10)
    if energy > start + noise:
        # An initial point exactly at the cusp can be below the inner probe.
        energy, force, _, raw = sample(point, 0.0)
    tangent = max(tangent, np.linalg.norm(force, axis=1).max())
    if energy > start + noise or tangent >= force_tol:
        return None
    # A new contact would require a different set of tangent constraints.
    final = _contacts(trial, potential.cutoff, free)
    if final is None or not all(
        np.array_equal(a, b) for a, b in zip(contacts[:2], final[:2])
    ):
        return None
    return trial, dict(
        status="cutoff_stationary",
        force_converged=raw < force_tol,
        force_tol_ev_a=force_tol,
        raw_fmax_ev_a=raw,
        tangent_fmax_ev_a=float(tangent),
        cutoff_a=potential.cutoff,
        contact_ids=(np.column_stack([i, j]) + 1).tolist(),
        inside_ev_a=inside.tolist(),
        outside_ev_a=outside.tolist(),
        refinement_steps=int(result.nit),
    )
