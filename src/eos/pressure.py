"""Joint energy and hydrostatic-pressure fitting for one BM3 branch."""

import numpy as np
from scipy.optimize import least_squares

from .models import (
    eos_bm3_energy, eos_bm3_pressure, get_eos_bounds, get_eos_initial_guess,
)
from .result import EOSResult


def fit_joint_bm3(volumes, energies, pressure_gpa, *, energy_scale_ev,
                  pressure_scale_gpa):
    """Fit matched cell volumes (Å³), energies (eV) and raw compression (GPa)."""
    v, e, p = (np.asarray(x, float) for x in (volumes, energies, pressure_gpa))
    if (v.ndim != 1 or e.shape != v.shape or p.shape != v.shape or len(v) < 4
            or len(np.unique(v)) != len(v) or np.any(v <= 0)
            or not np.isfinite([v, e, p]).all() or np.ptp(e) == 0):
        raise ValueError("Provide at least four distinct positive volumes and finite E, P")
    scales = np.array([energy_scale_ev, pressure_scale_gpa], dtype=float)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Both physical residual scales must be positive and finite")

    def residual(params):
        energy = eos_bm3_energy(v, *params)
        pressure = eos_bm3_pressure(v, *params[1:])
        return np.r_[(energy - e) / scales[0], (pressure - p) / scales[1]]

    fit = least_squares(residual, get_eos_initial_guess(v, e, "bm3"),
                        bounds=get_eos_bounds(v, e, "bm3"), x_scale="jac", jac="cs")
    e0, b0, bp, v0 = map(float, fit.x)
    if (not fit.success or np.linalg.matrix_rank(fit.jac) < 4
            or not v.min() < v0 < v.max()):
        raise ValueError("Unresolved joint fit or equilibrium outside sampled window")
    de = eos_bm3_energy(v, *fit.x) - e
    pred = eos_bm3_pressure(v, *fit.x[1:])
    metadata = dict(
        fit_method="joint_energy_pressure", popt=fit.x.tolist(),
        raw_pressure_gpa=p.tolist(), energy_derivative_pressure_gpa=pred.tolist(),
        pressure_residual_gpa=(pred - p).tolist(), energy_residual_ev=de.tolist(),
        energy_scale_ev=float(scales[0]), pressure_scale_gpa=float(scales[1]),
    )
    return EOSResult(
        "bm3", e0, v0, b0, bp, v.copy(), e.copy(), float(np.sqrt(np.mean(de**2))),
        float(1 - np.sum(de**2) / np.sum((e - e.mean())**2)),
        dict(E0=e0, B0=b0, B_prime=bp, V0=v0), {"bm3": metadata},
    )


def pressure_sampling(result, targets_gpa):
    """Suggest midpoints or a single adjacent step, never extrapolated volumes."""
    volumes = np.unique(result.raw_volumes)
    if (len(volumes) < 3 or not np.isfinite(volumes).all() or volumes.min() <= 0
            or not volumes.min() < result.v0_ang3 < volumes.max()):
        raise ValueError("Require positive sampled volumes bracketing equilibrium")
    rows = []
    for target in targets_gpa:
        if not np.isfinite(target):
            raise ValueError("Expected finite target pressure in GPa")
        row = dict(target_gpa=float(target), volume_a3=None, suggested_volume_a3=None)
        try:
            volume, bulk, _ = result._invert_pressure_state(
                target, volume_bounds=(volumes[0], volumes[-1]))
        except ValueError as exc:
            row.update(status="unstable_or_unresolved", reason=str(exc))
            if "outside sampled volume range" in str(exc):
                edge, inside = volumes[:2] if target > 0 else volumes[:-3:-1]
                trial = edge + (edge - inside)
                if trial > 0 and result._bulk_modulus(trial) > 0:
                    row.update(status="outside_sampling", suggested_volume_a3=float(trial))
        else:
            row.update(status="bracketed", volume_a3=volume, bulk_gpa=bulk)
            if not np.any(np.isclose(volumes, volume, atol=1e-9, rtol=1e-10)):
                i = np.searchsorted(volumes, volume)
                row["suggested_volume_a3"] = float(np.mean(volumes[i-1:i+1]))
        rows.append(row)
    return rows
