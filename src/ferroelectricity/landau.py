"""Fit an inversion-symmetric, single-component zero-field double well."""

import numpy as np


def fit_landau(result):
    """Fit fixed-cell energy density vs signed polarization in SI units."""
    if np.any(result.get("field_v_a", 0)):
        raise ValueError("The even Landau fit requires zero electric field")
    p = np.asarray(result["delta_p_c_m2"])
    delta = np.asarray(result["delta_energy_mev_cell"])
    scale = np.linalg.norm(p[-1])
    if scale < 1e-7:
        raise ValueError("Cannot determine a polar axis")
    axis = p[-1] / scale
    x = p @ axis / scale
    if (
        np.max(abs(p / scale - x[:, None] * axis)) > 1e-3
        or np.max(abs(p + p[::-1])) > 1e-3 * scale
        or np.max(abs(delta - delta[::-1])) > max(1e-5, 1e-3 * np.ptp(delta))
    ):
        raise ValueError("Landau fitting requires opposite collinear symmetric states")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Polarization must be monotonic on the chosen path")
    # The constant term vanishes because the reference is subtracted.
    powers = np.array([2, 4, 6])
    design = x[:, None] ** powers / powers
    params, _, rank, _ = np.linalg.lstsq(design, delta, rcond=None)
    if rank != 3:
        raise ValueError("Rank deficient sixth-order fit")
    fit = design @ params
    a, b, c = params
    minima = []
    for root in np.roots([c, b, a]):
        if abs(root.imag) > 1e-10 or not 0 < root.real <= 1:
            continue
        u = np.sqrt(root.real)
        curvature = a + 3 * b * u**2 + 5 * c * u**4
        depth = -float((u**powers / powers) @ params)
        if curvature > 0 and depth > 0:
            minima.append((depth, u, curvature))
    if a >= 0 or len(minima) != 1 or minima[0][1] >= 1 - 1e-8:
        raise ValueError("Scan does not resolve two interior wells around a maximum")
    depth, u, curvature = minima[0]
    density = 1.602176634e8 / result["volume_a3"]
    coeff = params * density / scale**powers
    return dict(
        axis=axis.tolist(),
        signed_p_c_m2=(x * scale).tolist(),
        fit_mev_cell=fit.tolist(),
        rmse_mev_cell=float(np.sqrt(np.mean((delta - fit) ** 2))),
        alpha_si=float(coeff[0]),
        beta_si=float(coeff[1]),
        gamma_si=float(coeff[2]),
        fitted_ps_c_m2=float(scale * u),
        fitted_depth_mev_cell=depth,
        curvature_si=float(curvature * density / scale**2),
        bounded_at_large_p=bool(c > 0 or (c == 0 and b > 0)),
    )
