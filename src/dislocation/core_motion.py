"""Constrained atomistic glide and resolved-shear mobility."""

import numpy as np

from canvas.core.response_fit import finite_array
from canvas.fracture.relaxation import _minimize


def relax_core(structure, potential, mobile, *, force_tol=1e-6, max_iters=300):
    """Relax whole core atoms at fixed far field, preserving existing masks.

    The caller supplies a dislocated geometry and a Boolean list of mobile
    atoms. Return positions in input order. A local minimum need not retain
    the original core topology. Check glide and size convergence separately.
    """
    cell = structure.copy()
    mask = np.asarray(mobile)
    if (mask.dtype.kind != "b" or mask.shape != (len(cell),) or mask.all()
            or not 0 < force_tol < np.inf or type(max_iters) is not int
            or max_iters < 1):
        raise ValueError("Specify mobile core, fixed atoms and solver limits")
    cell.selective_mask[~mask] = False
    if not cell.selective_mask.any():
        raise ValueError("No mobile core coordinates")
    if np.any(cell.selective_mask.any(axis=1) & ~cell.selective_mask.all(axis=1)):
        e, forces, residual = _partial_core(cell, potential, force_tol, max_iters)
    else:
        e, forces, residual = _minimize(
            cell, potential, dict(force_tol=force_tol, max_iters=max_iters), "core"
        )
    return dict(energy_ev=e, positions_a=cell.cartesian_coords, forces_ev_a=forces,
                residual_ev_a=residual)


def _partial_core(cell, potential, force_tol, max_iters):
    """Use the fixed-cell projector for mixed fractional T/F rows."""
    from scipy.optimize import minimize

    from canvas.md.constraints import FixedCellMotion
    from canvas.surface.energy import evaluate

    motion = FixedCellMotion(cell)

    def objective(values):
        # x = x0 + P u, so dE/du = -P.T F. P is orthogonal and symmetric.
        cell.cartesian_coords = motion.anchor(values.reshape(-1, 3))
        energy, forces, _ = evaluate(potential, cell)
        return energy, -motion.project(forces).ravel()

    fit = minimize(objective, motion.reference.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iters, ftol=0., maxls=50,
                                gtol=force_tol/np.sqrt(3.)))
    cell.cartesian_coords = motion.anchor(fit.x.reshape(-1, 3))
    energy, forces, _ = evaluate(potential, cell)
    residual = np.linalg.norm(motion.project(forces), axis=1).max()
    if residual > force_tol:
        raise RuntimeError(f"Projected core force {residual} eV/A exceeds tolerance")
    return energy, forces, residual


def glide_mobility(times_ps, positions_a, resolved_mpa, burgers_a, window_ps):
    """Fit unwrapped line positions [load,time] within a steady time window.

    Fit v = v0 + M tau at multiple distinct imposed shears. Report
    B = b/M (Pa s) only for positive mobility. Positions are signed in
    the same glide direction as the resolved shear. 1 A/ps = 100 m/s.
    """
    t, x = finite_array(times_ps, 1), finite_array(positions_a, 2)
    tau = finite_array(resolved_mpa, 1)
    lo, hi = finite_array(window_ps, 1)
    take = (t >= lo) & (t <= hi)
    if (x.shape != (len(tau), len(t)) or (np.diff(t) <= 0).any()
            or take.sum() < 3 or len(np.unique(tau)) < 2
            or not 0 < burgers_a < np.inf or lo < t[0] or hi > t[-1]):
        raise ValueError("Require matched histories, distinct loads and a fit window")
    dt = t[take]-t[take].mean()
    dx = x[:, take]-x[:, take].mean(axis=1, keepdims=True)
    slope = dx @ dt / (dt @ dt)
    v = slope*100
    stress = (tau-tau.mean())*1e6
    mobility = (stress @ v)/(stress @ stress)
    return dict(speeds_m_s=v, mobility_m_pa_s=mobility,
                drift_m_s=v.mean()-mobility*tau.mean()*1e6,
                drag_pa_s=burgers_a*1e-10/mobility if mobility > 0 else None,
                rms_a=np.sqrt(np.mean((dx-slope[:, None]*dt)**2, axis=1)),
                samples=int(take.sum()), window_ps=[lo, hi])
