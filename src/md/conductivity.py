"""Paired Einstein conductivity and Haven-ratio diagnostics for a fixed cell."""

import numpy as np

from canvas.md.diffusion import (
    _ALPHA_MAX,
    _ALPHA_MIN,
    _MAX_WINDOW_SHIFT,
    _MIN_BLOCKS,
    _MIN_LAGS,
    _MIN_TIME_RATIO,
    _R2_MIN,
    _msd_growth,
    _neighbor_windows,
    _prefix_line_stats,
)
from canvas.md.transport import _displacement_statistics, _find_diffusive_window


_NE = "sigma_ne_s_m"
_CHARGE = "sigma_charge_s_m"
_HAVEN = "haven_ratio_ne_over_charge"
_FIELDS = (_NE, _CHARGE, _HAVEN)
# Numerical resolvability relative to the charge-weighted self scale.
_RELATIVE_FLOOR = 64 * np.finfo(float).eps


def _paired_fit(time_s, curves, first, stop, factor):
    x = time_s[first:stop]
    y = curves[first:stop]
    slopes, intercepts = np.polyfit(x, y, 1)
    residual = np.sum((y - x[:, None] * slopes - intercepts)**2, axis=0)
    variance = np.sum((y - y.mean(axis=0))**2, axis=0)
    r2 = 1 - np.divide(residual, variance, out=np.zeros(2), where=variance > 0)
    ne, charge = map(float, slopes * factor)
    floor = abs(ne) * _RELATIVE_FLOOR
    ratio = ne / charge if charge > floor and ne > 0 else None
    return (
        {_NE: ne, _CHARGE: charge, _HAVEN: ratio},
        dict(zip(_FIELDS[:2], map(float, r2))),
        {
            key: _msd_growth(time_s, curves[:, index], first, stop - 1)
            for index, key in enumerate(_FIELDS[:2])
        },
    )


def _select_window(time_s, curves, frame_count):
    """Prefer a short shared diffusive window, keeping temporal block support."""
    self_stats = _prefix_line_stats(time_s, curves[:, 0])
    charge_stats = _prefix_line_stats(time_s, curves[:, 1])

    def charge_diffusive(first, stop, _):
        slope, r2 = charge_stats(first, stop)
        exponent = _msd_growth(time_s, curves[:, 1], first, stop - 1)
        return (
            slope > 0 and r2 >= _R2_MIN and exponent is not None
            and _ALPHA_MIN <= exponent <= _ALPHA_MAX
        )

    short = min(len(time_s), max(_MIN_LAGS + 1, frame_count // 8))
    for usable, condition in (
        (short, charge_diffusive), (len(time_s), charge_diffusive), (short, None),
    ):
        first, stop = _find_diffusive_window(
            time_s, curves[:, 0], usable, self_stats,
            min_time_ratio=_MIN_TIME_RATIO, accept_window=condition,
        )
        if first is not None:
            return first, stop, (
                "automatic_shared" if condition is not None else "automatic_self_only"
            )
    return None


def _paired_blocks(coords, charges, time_s, first, stop, factor):
    n = len(coords)
    frames = min(n, max(2 * (stop - 1) + 1, n // 4))
    rows = []
    for start in range(0, n - frames + 1, frames):
        curves = np.column_stack(
            _displacement_statistics(coords[start:start + frames], charges, stop - 1)
        )
        rows.append(_paired_fit(time_s, curves, first, stop, factor)[0])

    stats = {}
    for key in _FIELDS:
        values = [row[key] for row in rows]
        valid = sum(value is not None for value in values)
        deviation = None
        if valid < len(values):
            status = "undefined_in_some_blocks"
        elif valid < _MIN_BLOCKS:
            status = "insufficient_blocks"
        else:
            status = "ok"
            deviation = float(np.std(values, ddof=1))
        stats[key] = {
            "status": status, "valid_blocks": valid, "sample_sd": deviation,
            "standard_error": None if deviation is None else deviation / valid**0.5,
        }
    return {
        "block_frames": frames,
        "block_duration_ps": float((frames - 1) * time_s[1] * 1e12),
        "n_blocks": len(rows), "unused_frames": n % frames,
        "min_origins_per_block": frames - (stop - 1),
        "paired_estimates": rows, "statistics": stats,
    }


def diagnose_conductivity(
    coords, charges, time_s, self_msd, charge_msd, factor, legacy_window, *, automatic,
):
    """Report paired estimates on a common window, preserving apparent slopes.

    The charge denominator must exceed both a floating-point floor and twice
    its descriptive block standard error when available. Disjoint trajectory
    blocks can remain correlated, so the threshold is not a confidence bound.
    """
    curves = np.column_stack((self_msd, charge_msd))
    selected = _select_window(time_s, curves, len(coords)) if automatic else None
    if selected is None:
        first, stop = legacy_window
        mode = "default_fraction_fallback" if automatic else "requested"
    else:
        first, stop, mode = selected
    window = {
        "lag_indices": [first, stop - 1],
        "time_window_ps": [float(time_s[first] * 1e12), float(time_s[stop - 1] * 1e12)],
        "lag_samples": stop - first,
        "min_time_origins": len(coords) - (stop - 1),
    }
    estimates, r2, growth = _paired_fit(time_s, curves, first, stop, factor)
    neighbors = [
        {
            "name": name, "lag_indices": [lo, hi - 1],
            "time_window_ps": [float(time_s[lo] * 1e12), float(time_s[hi - 1] * 1e12)],
            **_paired_fit(time_s, curves, lo, hi, factor)[0],
        }
        for name, lo, hi in _neighbor_windows(first, stop, len(time_s))
    ]
    shifts = {}
    for key, primary in estimates.items():
        values = [trial[key] for trial in neighbors]
        shifts[key] = (
            max(abs(value - primary) for value in values) / abs(primary)
            if primary and values and all(value is not None for value in values)
            else None
        )
    blocks = (
        _paired_blocks(coords, charges, time_s, first, stop, factor)
        if window["lag_samples"] >= _MIN_LAGS else None
    )
    ne, charge = estimates[_NE], estimates[_CHARGE]
    charge_se = None if blocks is None else blocks["statistics"][_CHARGE]["standard_error"]
    denominator_floor = max(
        abs(ne) * _RELATIVE_FLOOR, 0. if charge_se is None else 2 * charge_se,
    )
    reasons = {key: [] for key in _FIELDS}
    for key in (_NE, _CHARGE):
        if window["lag_samples"] < _MIN_LAGS:
            reasons[key].append("too_few_lags_in_fit_window")
        if time_s[stop - 1] < _MIN_TIME_RATIO * time_s[first]:
            reasons[key].append("narrow_lag_span")
        if estimates[key] <= 0:
            reasons[key].append("nonpositive_slope")
        if growth[key] is None or not _ALPHA_MIN <= growth[key] <= _ALPHA_MAX:
            reasons[key].append("msd_growth_inconsistent_with_diffusion")
        if r2[key] < _R2_MIN:
            reasons[key].append("poor_linearity")
        if shifts[key] is None or shifts[key] > _MAX_WINDOW_SHIFT:
            reasons[key].append("window_sensitive")
    if charge <= denominator_floor:
        reasons[_CHARGE].append("charge_slope_not_resolved")
    if reasons[_NE] or reasons[_CHARGE]:
        reasons[_HAVEN].append("conductivity_not_identified")
    if shifts[_HAVEN] is None or shifts[_HAVEN] > _MAX_WINDOW_SHIFT:
        reasons[_HAVEN].append("ratio_window_sensitive_or_undefined")
    if blocks and blocks["statistics"][_HAVEN]["valid_blocks"] < blocks["n_blocks"]:
        reasons[_HAVEN].append("ratio_undefined_in_some_blocks")
    return {
        "status": "not_identified" if reasons[_HAVEN] else "identified",
        "fit_mode": mode, "fit": window, "r_squared": r2,
        "log_msd_exponent": growth, "reasons": reasons,
        "apparent_estimates": estimates,
        "estimates": {
            key: None if reasons[key] else value for key, value in estimates.items()
        },
        "window_sensitivity": {"windows": neighbors, "max_relative_shift": shifts},
        "block_uncertainty": blocks, "charge_denominator_floor_s_m": denominator_floor,
        "haven_ratio_definition": "sigma_NE / sigma_charge",
        "thresholds": {
            "min_lag_samples": _MIN_LAGS, "min_time_ratio": _MIN_TIME_RATIO,
            "min_r_squared": _R2_MIN, "log_exponent_bounds": [_ALPHA_MIN, _ALPHA_MAX],
            "max_relative_window_shift": _MAX_WINDOW_SHIFT,
            "min_blocks_for_uncertainty": _MIN_BLOCKS,
        },
    }



def species_onsager(coords, elements, charges_e, temperature_k, volume_a3, dt_fs,
                     fit_lags, reference):
    """Fit collective displacement cross moments in a specified bulk frame.

    For species displacement sums X_s, L_st = slope <X_s X_t^T> / (2 V k_B T)
    in 1/(J m s). Contract with static charges in C to obtain S/m.
    """
    from scipy.constants import Boltzmann, elementary_charge
    from canvas.core.structure import ATOMIC_MASS_MAP

    species = list(dict.fromkeys(elements))
    if not isinstance(charges_e, dict) or set(charges_e) != set(species):
        raise ValueError("Specify one static charge number per species, including zeros.")
    z = np.asarray([charges_e[s] for s in species], float)
    if (z.shape != (len(species),) or not np.isfinite(z).all() or not z.any()
            or not np.isfinite(temperature_k) or temperature_k <= 0):
        raise ValueError("Need finite scalar charge numbers and positive temperature.")
    x = np.asarray(coords, float)
    if reference == "mass":
        masses = [ATOMIC_MASS_MAP[s] for s in elements]
        x = x - np.average(x, axis=1, weights=masses)[:, None]
    elif reference != "laboratory":
        raise ValueError("reference must be laboratory or mass.")
    labels = np.asarray(elements)
    trajectory = np.stack([x[:, labels == s].sum(axis=1) for s in species], axis=1)
    lags = np.asarray(fit_lags)
    if (lags.ndim != 1 or lags.dtype.kind not in "iu" or len(lags) < 3
            or np.any(np.diff(lags) <= 0) or min(lags) < 1 or max(lags) >= len(x)):
        raise ValueError("Choose at least three increasing positive lags inside the trajectory.")
    t = lags*dt_fs*1e-15
    weights = (t-t.mean())/np.sum((t-t.mean())**2)
    size = len(species)
    matrix = np.zeros((3*size, 3*size))
    independent = np.zeros((3, 3))
    for lag, weight in zip(lags, weights):
        dx = trajectory[lag:] - trajectory[:-lag]
        combined = dx.reshape(len(dx), -1)
        charge = np.einsum("s,tsd->td", z, dx)
        matrix += weight*(combined.T @ combined)/len(dx)
        independent += weight*(charge.T @ charge)/len(dx)
    scale = 1e-20/(2*volume_a3*1e-30*Boltzmann*temperature_k)
    matrix *= scale
    tensor = matrix.reshape(size, 3, size, 3).transpose(0, 2, 1, 3)
    partial = np.einsum("s,t,stij->sij", z, z, tensor)*elementary_charge**2
    total = partial.sum(axis=0)
    direct = independent*scale*elementary_charge**2
    eigenvalues = np.linalg.eigvalsh(matrix)
    dissipative = bool(eigenvalues[0] >= -1e-10*max(abs(eigenvalues)))
    traces = np.trace(partial, axis1=1, axis2=2)
    resolved = dissipative and traces.sum() > 1e-12*np.abs(traces).sum()
    return dict(species=species, reference=reference, charge_model="static_numbers",
                fit_lags=lags, onsager_per_j_m_s=tensor, eigenvalues=eigenvalues,
                positive_semidefinite=dissipative, partial_conductivity_s_m=partial,
                conductivity_s_m=total, direct_charge_conductivity_s_m=direct,
                transference_numbers=traces/traces.sum() if resolved else None,
                status="window_fit_only" if resolved else "unresolved")
