"""Epitaxial relaxation in a Cartesian frame tied to a reciprocal plane."""
import numpy as np
from scipy.optimize import minimize

from .gradients import _normalize_stress_tensor


def relax_epitaxial(structure, potential, hkl, *, allow_shear=False,
                    gradient_tolerance=1.e-7, max_steps=300):
    """Minimize energy at fixed film-plane metric and zero external traction."""
    h = np.asarray(hkl, float)
    if (h.shape != (3,) or not np.isfinite(h).all() or not np.linalg.norm(h)
            or not all(structure.pbc) or not 0 < gradient_tolerance < np.inf or max_steps < 1):
        raise ValueError("Require a nonzero plane in a periodic cell and a positive tolerance")
    cell = structure.lattice
    n = np.linalg.solve(cell, h)
    n /= np.linalg.norm(n)
    a = cell[np.argmin(abs(h)/np.linalg.norm(cell, axis=1))]
    e1 = a - n*(a@n)
    e1 /= np.linalg.norm(e1)
    axes = np.array([n, e1, np.cross(n, e1)])
    dof = 3 if allow_shear else 1
    mobile = structure.selective_mask
    s = structure.copy()

    def evaluate(q):
        stretch = np.exp(q[0])
        shift = (stretch-1)*n + q[1:dof] @ axes[1:dof]
        s.lattice = cell @ (np.eye(3) + np.outer(n, shift))
        frac = structure.frac_coords.copy()
        frac[mobile] = q[dof:]
        s.frac_coords = frac
        energy, forces, raw = potential.compute(s)
        if (np.size(raw) not in (6, 9) or np.shape(forces) != frac.shape
                or not all(np.isfinite(z).all() for z in (energy, forces, raw))):
            raise ValueError("Finite energy, forces and stress are required")
        stress = _normalize_stress_tensor(raw)
        grad = s.volume * (axes[:dof] @ stress @ n)
        grad[1:] /= stretch
        return energy, np.r_[grad, (-forces @ s.lattice.T)[mobile]], forces, stress

    q0 = np.r_[np.zeros(dof), structure.frac_coords[mobile]]
    opt = minimize(lambda q: evaluate(q)[:2], q0, jac=True, method="BFGS",
                   options=dict(gtol=gradient_tolerance, maxiter=max_steps))
    energy, grad, forces, stress = evaluate(opt.x)
    free = np.zeros_like(forces, dtype=float)
    for i, allowed in enumerate(mobile):
        basis = s.lattice[allowed].T
        free[i] = basis @ np.linalg.lstsq(basis, forces[i], rcond=None)[0]
    return dict(structure=s, energy_ev=float(energy), converged=bool(opt.success),
                reason=str(opt.message), gradient_ev=grad, axes=axes,
                free_forces_ev_a=free, constraint_reaction_ev_a=free-forces,
                stress_ev_a3=stress, film_stress_ev_a3=axes @ stress @ axes.T)
