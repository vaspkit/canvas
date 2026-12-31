"""Review signed fault energies and Cartesian derivatives on a periodic grid."""

import numpy as np

from canvas.gsfe.result import EV_PER_ANG2_TO_MJ_PER_M2
from canvas.gsfe.stress import compute_shear_stress_field
from canvas.io.quality_evidence import criterion, finite, missing, sensitivity


def evaluate(task, f, params):
    """Compare only sampled translations or separately held-out observations."""
    out = {
        "periodicity": missing("No repeated periodic translations."),
        "shear_stress": missing("Need a regular grid and Cartesian stresses."),
        "interpolation": missing("Need independent off-grid energies."),
    }
    if not all(k in f for k in ("disp_fractional", "energies", "slip_area", "e0")):
        return out
    u = finite(f["disp_fractional"])
    e = finite(f["energies"])
    area = float(finite(f["slip_area"]))
    if area <= 0 or u.shape != (e.size, 2) or e.ndim != 1:
        raise ValueError("Invalid area or slip grid.")
    gamma = (e - float(finite(f["e0"]))) * EV_PER_ANG2_TO_MJ_PER_M2 / area
    out["signed_energy"] = criterion(True, minimum_mj_m2=float(gamma.min()))
    groups = {}
    for i, p in enumerate(u):
        groups.setdefault(tuple(np.round(p - np.floor(p), 12) % 1), []).append(i)
    pairs = [g for g in groups.values() if len(g) > 1]
    if pairs:
        out["periodicity"] = sensitivity(
            max(np.ptp(gamma[g]) for g in pairs),
            f.get("gamma_limit_mj_m2"),
            unit="mJ/m^2",
            groups=len(pairs),
        )
    for key, indices in (("equivalent_stackings", f.get("equivalent_pairs")),):
        if indices is not None and len(indices):
            out[key] = sensitivity(
                max(abs(gamma[i] - gamma[j]) for i, j in indices),
                f.get("gamma_limit_mj_m2"),
                unit="mJ/m^2",
            )
    if f.get("heldout_fractional") is not None:
        points = finite(f["heldout_fractional"])
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or any(tuple(np.round(p % 1, 12) % 1) in groups for p in points)
        ):
            raise ValueError("Held-out points must differ from interpolation nodes.")
        measured, predicted = (
            finite(f["heldout_" + k]) for k in ("gamma", "prediction")
        )
        if measured.shape != predicted.shape or measured.shape != (len(points),):
            raise ValueError("Unmatched held-out data.")
        out["interpolation"] = sensitivity(
            max(abs(measured - predicted)), f.get("gamma_limit_mj_m2"), unit="mJ/m^2"
        )
    if f.get("grid_shape") is None or f.get("disp_cartesian") is None:
        return out
    n, m = f["grid_shape"]
    grid = np.indices((n, m)).reshape(2, -1).T / [n, m]
    if grid.shape != u.shape or not np.allclose(grid, u, atol=1e-12, rtol=0):
        out["grid"] = dict(status="WARNING", reason="Check periodic grid order.")
        return out
    xy = finite(f["disp_cartesian"])
    lattice = np.array([xy[m] * n, xy[1] * m])
    out["slip_geometry"] = criterion(
        np.allclose(u @ lattice, xy, atol=1e-10, rtol=0)
        and np.isclose(abs(np.linalg.det(lattice)), area, atol=1e-10, rtol=1e-12)
    )
    if all(f.get("shear_stress_" + k) is not None for k in "xy"):
        method = params.get("stress_method", f.get("stress_method", "fft_gradient"))
        expected = compute_shear_stress_field(gamma.reshape(n, m), lattice, method)
        actual = finite([f["shear_stress_x"], f["shear_stress_y"]])
        if actual.shape != (2, n, m):
            raise ValueError("Stress grid does not match the energy grid.")
        out["shear_stress"] = sensitivity(
            np.max(abs(actual - expected[:2])),
            f.get("stress_limit_gpa", 1e-10),
            unit="GPa",
            method=method,
        )
    return out
