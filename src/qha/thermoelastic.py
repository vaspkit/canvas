"""Finite-temperature thermoelastic tensors in a common material frame."""

import numpy as np
from scipy.constants import electron_volt
from scipy.optimize import linprog

from canvas.core.response_fit import finite_array, quadratic, temperature_grid


def thermoelastic_tensor(temperatures_k, strains, free_energy_ev, volume_a3,
                         heat_capacity_strain_ev_k):
    """Fit stress-free equilibria and tangent moduli in reference coordinates.

    F[T,probe] in eV per reference cell uses Green strains [xx,yy,zz,2yz,
    2xz,2xy]. The strain derivative of equilibrium strain is a material
    expansion coefficient, not a current-frame stretch rate at large strain.
    Supply C_eta at the fitted state, in eV/(cell K), not isobaric Cp.
    """
    t = temperature_grid(temperatures_k)
    x = finite_array(strains, 2)
    f = finite_array(free_energy_ev, 2)
    cv = finite_array(heat_capacity_strain_ev_k, 1)
    if (x.shape[1] != 6 or f.shape != (t.size, len(x)) or cv.shape != t.shape
            or not 0 < volume_a3 < np.inf or (cv < 0).any()
            or ((cv == 0) & (t > 0)).any()):
        raise ValueError("Check six strains, cell volume, temperatures and C_eta")
    g, h, rms = quadratic(x, f)
    if np.any(np.linalg.eigvalsh(h) <= 0):
        raise ValueError("Unstable strain curvature, no local QHA minimum")
    strain = np.linalg.solve(h, -g[..., None])[..., 0]
    # Maximize the smallest convex weight. An edge minimum has no
    # two-sided strain support. Scale coordinates for the feasibility test.
    n = len(x)
    scale = np.abs(x).max(axis=0)
    basis = np.vstack(((x/scale).T, np.ones(n)))
    for row in strain:
        result = linprog(np.r_[np.zeros(n), -1.0],
                         A_eq=np.column_stack((basis, basis.sum(axis=1))),
                         b_eq=np.r_[row/scale, 1.0], method="highs")
        if not result.success or result.x[-1] <= 1e-10:
            raise ValueError("Equilibrium outside the interior of strain probes")
    alpha = np.gradient(strain, t, axis=0, edge_order=2)
    conversion = electron_volt * 1e21 / volume_a3
    ct = h * conversion
    # Maxwell relation at zero applied stress: beta = -d stress/dT|eta
    # = C_T alpha. C_S - C_T = T beta (x) beta / (C_eta/V0).
    beta = np.einsum("tij,tj->ti", ct, alpha)
    factor = np.divide(t, cv*conversion, out=np.zeros_like(t), where=t > 0)
    cs = ct + np.einsum("t,ti,tj->tij", factor, beta, beta)
    return dict(temperatures_k=t, strain=strain, expansion_per_k=alpha,
                isothermal_gpa=ct, adiabatic_gpa=cs, rms_ev=rms,
                voigt=["xx", "yy", "zz", "yz", "xz", "xy"])
