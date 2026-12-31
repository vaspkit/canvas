"""Zero-pressure QHA sensitivity on a common temperature grid."""

import numpy as np

ALPHA_LIMIT = 1e-6  # K^-1
CV_LIMIT = 0.20  # J/(mol-atom K)


def window_profile(temperatures, volumes, equilibrium, bulk, alpha, cv, atoms):
    """Keep cell and per-atom quantities distinct and reject extrapolation."""
    t, v, v0, b, a, c = [
        np.asarray(x, float)
        for x in (temperatures, volumes, equilibrium, bulk, alpha, cv)
    ]
    if (
        t.ndim != 1
        or t.size < 2
        or v.ndim != 1
        or v.size < 2
        or any(x.shape != t.shape for x in (v0, b, a, c))
        or not all(np.isfinite(x).all() for x in (t, v, v0, b, a, c))
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(v) <= 0)
        or v[0] <= 0
        or np.any(b <= 0)
        or np.any(c < 0)
        or atoms <= 0
    ):
        raise ValueError("Invalid QHA grid, bulk modulus or heat capacity.")
    outside = (v0 <= v[0]) | (v0 >= v[-1])
    if outside.any():
        raise ValueError(
            f"Equilibrium outside open volume window at {t[outside][0]:g} K."
        )
    return dict(
        temperatures=t.tolist(),
        volumes=v.tolist(),
        alpha_l=a.tolist(),
        cv_per_atom=(c / atoms).tolist(),
    )


def compare_windows(a, b):
    """Screen every sampled temperature, including the boundary derivatives."""
    if a["temperatures"] != b["temperatures"]:
        raise ValueError("QHA temperature grids differ.")
    if a["volumes"] == b["volumes"]:
        raise ValueError("Identical volume samples.")
    return compare_response(a, b)


def compare_response(a, b):
    """Compare thermal responses on identical temperature grids."""
    if a["temperatures"] != b["temperatures"]:
        raise ValueError("QHA temperature grids differ.")
    da = np.abs(np.subtract(a["alpha_l"], b["alpha_l"]))
    dc = np.abs(np.subtract(a["cv_per_atom"], b["cv_per_atom"]))
    passed = da.max() <= ALPHA_LIMIT and dc.max() <= CV_LIMIT
    return dict(
        status="within_tolerance" if passed else "sensitive",
        max_delta_alpha_l_per_k=float(da.max()),
        max_delta_cv_j_mol_atom_k=float(dc.max()),
        alpha_temperature_k=a["temperatures"][da.argmax()],
        cv_temperature_k=a["temperatures"][dc.argmax()],
        alpha_limit_per_k=ALPHA_LIMIT,
        cv_limit_j_mol_atom_k=CV_LIMIT,
        volume_counts=[len(x["volumes"]) for x in (a, b)],
        message=(
            f"max |delta alpha_L|={da.max():.4g} K^-1 at "
            f"{a['temperatures'][da.argmax()]:g} K (limit {ALPHA_LIMIT:g}), "
            f"max |delta Cv|={dc.max():.4g} J/mol-atom/K (limit {CV_LIMIT:g})."
        ),
    )
