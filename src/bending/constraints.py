"""Fixed-curvature relaxation and directional buckling of open ribbons."""

import numpy as np
from scipy.optimize import minimize

from canvas.tensile.bending import bend_ribbon


def _measure(potential, structure):
    energy, forces, _ = potential.compute(structure)
    forces = np.asarray(forces, float)
    if (not np.isfinite(energy) or forces.shape != (len(structure), 3)
            or not np.isfinite(forces).all()):
        raise ValueError("Require finite energy (eV) and Cartesian forces (eV/A)")
    return float(energy), forces


def relax_cylinder(structure, potential, curvature_a_inv, *, axis, center,
                   force_tol=1.e-6, max_steps=200):
    """Relax axial degrees of freedom at fixed cylindrical cross section.

    The deformed ribbon has one axial shift q_i [A] per mobile site.
    dE/dq_i = -F_i dot axis. Radial distance and angular registry stay
    fixed, including distinct radii for top and bottom sublayers.
    Selective constraints apply to increments from the bent geometry.
    Nonconvergence keeps the last structure but sets converged to False.
    """
    if not 0 < force_tol < np.inf or type(max_steps) is not int or max_steps < 1:
        raise ValueError("Use a positive force tolerance and iteration budget")
    bent = bend_ribbon(structure, curvature_a_inv, axis=axis, center=center)
    direction = np.asarray(bent.info["bending_axis"])
    mobile = np.all(bent.selective_mask[:, abs(direction) > 1.e-12], axis=1)
    if not mobile.any():
        raise ValueError("No mobile axial degrees of freedom")
    xyz = bent.cartesian_coords.copy()

    def evaluate(q):
        trial = xyz.copy()
        trial[mobile] += q[:, None]*direction
        bent.cartesian_coords = trial
        e, force = _measure(potential, bent)
        return e, -force[mobile] @ direction

    solution = minimize(evaluate, np.zeros(mobile.sum()), jac=True, method="L-BFGS-B",
                        options=dict(gtol=force_tol, ftol=0., maxiter=max_steps))
    energy, gradient = evaluate(solution.x)
    residual = float(abs(gradient).max())
    return dict(structure=bent, energy_ev=energy, mobile=mobile, steps=solution.nit,
                converged=residual <= force_tol, reason=str(solution.message),
                max_axial_force_ev_a=residual, curvature_a_inv=float(curvature_a_inv))


def compression_scan(structure, potential, strains, *, axis, center, mode,
                     displacement_a=1.e-3, force_tol=1.e-6, stiffness_tol=1.e-8):
    """Test a prescribed buckling mode transverse to a fixed cylinder axis.

    Compress the flat ribbon along the open width. Negative engineering
    strains start at zero. The finite Cartesian trial pattern (N,3) must
    bend out of plane and respect clamps. At fixed boundaries all other
    coordinates are prescribed, so a sign change in k is a constrained
    instability, not necessarily the first unstable full-Hessian mode.

    For unit pattern v and amplitude q [A], Fq = F dot v [eV/A] and
    k = -dFq/dq [eV/A²]. Compare two central steps. A nonstationary
    branch, unresolved sign or unstable initial state cannot establish
    a critical strain on its own.
    """
    base = bend_ribbon(structure, 0., axis=axis, center=center)
    width = np.cross(base.info["bending_axis"], [0., 0., 1.])
    e = np.asarray(strains, float)
    v = np.asarray(mode, float)
    if (e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all() or e[0] != 0.
            or e[-1] <= -1. or np.any(np.diff(e) >= 0.)):
        raise ValueError("Use successively more compressive strains beginning at zero")
    if (v.shape != (len(base), 3) or not np.isfinite(v).all()
            or not np.ptp(v[:, 2]) or np.any(v[~base.selective_mask])):
        raise ValueError("Require a nonuniform transverse trial respecting clamps")
    if not all(0 < x < np.inf for x in (force_tol, stiffness_tol, displacement_a)):
        raise ValueError("Positive step and tolerances required")
    v = v/np.linalg.norm(v)
    initial = base.cartesian_coords.copy()
    affine = np.outer((initial - center) @ width, width)
    rows = []
    bracket = None
    last_stable = None
    intact = True
    for strain in e:
        xyz = initial + strain*affine

        def reaction(q):
            base.cartesian_coords = xyz + q*v
            return float((_measure(potential, base)[1]*v).sum())

        force = reaction(0.)
        coarse, fine = [(reaction(-h)-reaction(h))/(2*h)
                        for h in (displacement_a, displacement_a/2)]
        uncertainty = abs(fine-coarse)
        state = "marginal"
        if abs(force) > force_tol:
            state, intact = "nonstationary", False
        elif abs(fine) > max(stiffness_tol, uncertainty):
            if fine > 0:
                state = "stable"
                last_stable = float(strain)
            else:
                state = "unstable"
                if intact and last_stable is not None and rows[0]["state"] == "stable":
                    bracket = [last_stable, float(strain)]
                intact = False
        rows.append(dict(strain=float(strain), force_ev_a=force,
                         stiffness_ev_a2=fine, step_difference_ev_a2=uncertainty,
                         state=state))
    return dict(rows=rows, onset_bracket=bracket, mode=v)
