"""Diagnostics for the Einstein self-diffusion fit on a fixed-cell trajectory."""

import numpy as np

from canvas.md.transport import (
    _find_diffusive_window,
    _linear_diffusion_fit,
    compute_msd,
)


_MIN_LAGS = 12
_MIN_BLOCKS = 3
_R2_MIN = .98
_ALPHA_MIN, _ALPHA_MAX = .8, 1.2
_MIN_TIME_RATIO = 1.5
_MAX_WINDOW_SHIFT = .30


def _window_fit(time, msd, first, stop, dim):
    time_fit = time[first:stop]
    value, r2, offset = _linear_diffusion_fit(time_fit, msd[first:stop], dim)
    return {
        "lag_indices": [first, stop - 1],
        "time_window_ps": [float(time_fit[0]), float(time_fit[-1])],
        "lag_samples": stop - first,
        "D_cm2_s": value,
        "R_squared": r2,
        "intercept_a2": offset,
    }


def _block_estimates(coords, dt_ps, axes, first, stop, block_frames):
    """Fit disjoint blocks at matching lags, without assuming independent blocks."""
    n = len(coords)
    frames = min(n, max(2 * (stop - 1) + 1, n // 4))
    frames = frames if block_frames is None else block_frames
    result = {
        "status": "insufficient_blocks", "block_frames": frames,
        "block_duration_ps": (frames - 1) * dt_ps,
        "n_blocks": n // frames, "unused_frames": n % frames,
        "min_origins_per_block": max(0, frames - (stop - 1)),
        "estimates_cm2_s": [], "sample_sd_cm2_s": None,
        "standard_error_cm2_s": None,
    }
    if frames < stop + 2:
        result["status"] = "lag_window_too_long"
        return result
    estimates = result["estimates_cm2_s"]
    atom_indices = np.arange(coords.shape[1])
    for start in range(0, n - frames + 1, frames):
        time, _, parts = compute_msd(
            coords[start:start + frames], atom_indices, dt_ps, return_components=True,
        )
        block = _window_fit(time, parts[:, axes].sum(axis=1), first, stop, len(axes))
        estimates.append(block["D_cm2_s"])
    if len(estimates) >= _MIN_BLOCKS:
        sd = float(np.std(estimates, ddof=1))
        result.update(status="ok", sample_sd_cm2_s=sd,
                      standard_error_cm2_s=float(sd / np.sqrt(len(estimates))))
    return result


def _prefix_line_stats(time, msd):
    """Use constant-time regression statistics during the automatic search."""
    x = time / time[-1]
    y = msd / max(float(np.max(np.abs(msd))), np.finfo(float).tiny)
    moments = np.column_stack((x, y, x * x, x * y, y * y))
    prefix = np.vstack((np.zeros(5), np.cumsum(moments, axis=0)))

    def line_stats(first, stop):
        n = stop - first
        sx, sy, sxx, sxy, syy = prefix[stop] - prefix[first]
        xx, xy, yy = sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n
        return (xy / xx, xy**2 / (xx * yy)) if xx > 0 and yy > 0 else (0., 0.)

    return line_stats


def _neighbor_windows(first, stop, n):
    shift = max(1, (stop - first) // 5)
    candidates = (
        ("trim_early", first + shift, stop),
        ("trim_late", first, stop - shift),
        ("earlier", first - shift, stop - shift),
        ("later", first + shift, stop + shift),
    )
    return [
        (name, lo, hi) for name, lo, hi in candidates
        if lo >= 1 and hi <= n and hi - lo >= 3
    ]


def _msd_growth(time, msd, first, last):
    """Return the end-to-end log-log growth exponent at positive lags."""
    if msd[first] > 0 and msd[last] > 0:
        return float(np.log(msd[last] / msd[first]) / np.log(time[last] / time[first]))
    return None


def diagnose_diffusion(time, msd, coords, axes, fit_range=None, block_frames=None):
    """Report identifiability, window sensitivity and descriptive block uncertainty."""
    n = len(time)
    if fit_range is not None:
        if len(fit_range) != 2 or not 0 <= fit_range[0] < fit_range[1] <= 1:
            raise ValueError("Diffusion fit fractions must satisfy 0 <= start < end <= 1.")
    if block_frames is not None and (
        isinstance(block_frames, bool)
        or not isinstance(block_frames, (int, np.integer))
        or not 1 <= block_frames <= n
    ):
        raise ValueError("block_frames must be a positive integer within the frame count.")
    fit_mode = "automatic" if fit_range is None else "fraction"
    result = {
        "status": "insufficient_data", "reasons": [], "fit_mode": fit_mode,
        "fit": None, "D_cm2_s": None, "apparent_D_cm2_s": None,
        "log_msd_exponent": None, "window_sensitivity": None,
        "block_uncertainty": None, "axes": list(axes),
        "time_ps": time, "msd_a2": msd,
        "thresholds": {
            "min_lag_samples": _MIN_LAGS, "min_time_ratio": _MIN_TIME_RATIO,
            "min_r_squared": _R2_MIN, "log_exponent_bounds": [_ALPHA_MIN, _ALPHA_MAX],
            "max_relative_window_shift": _MAX_WINDOW_SHIFT,
            "min_blocks_for_uncertainty": _MIN_BLOCKS,
        },
    }
    if n <= _MIN_LAGS:
        result["reasons"] = ["too_few_trajectory_frames"]
        return result
    dim = len(axes)
    if fit_range is None:
        line_stats = _prefix_line_stats(time, msd)

        def stable_to_window_shift(first, stop, slope):
            return all(
                abs(line_stats(lo, hi)[0] - slope) <= _MAX_WINDOW_SHIFT * slope
                for _, lo, hi in _neighbor_windows(first, stop, n)
            )

        # Search short lags first so disjoint uncertainty blocks can resolve them.
        # If needed, look farther for a delayed diffusion regime.
        eligible = min(n - 1, max(_MIN_LAGS + 1, n // 2))
        for usable in (min(eligible, max(_MIN_LAGS + 1, n // 8)), eligible):
            first, stop = _find_diffusive_window(
                time, msd, usable, line_stats, min_time_ratio=_MIN_TIME_RATIO,
                accept_window=stable_to_window_shift,
            )
            if first is not None:
                break
        result["search_max_lag_ps"] = float(time[usable - 1])
        if first is None:
            result["status"] = "not_identified"
            result["reasons"] = ["no_stable_einstein_window"]
            return result
    else:
        first = max(1, int(n * fit_range[0]))
        stop = min(n, max(int(n * fit_range[1]), first + 2))

    if stop - first < _MIN_LAGS:
        result["reasons"] = ["too_few_lags_in_fit_window"]
        return result

    fit = _window_fit(time, msd, first, stop, dim)
    fit["min_time_origins"] = n - (stop - 1)
    slope = fit["D_cm2_s"]
    growth = _msd_growth(time, msd, first, stop - 1)
    trials = [
        {"name": name, **_window_fit(time, msd, lo, hi, dim)}
        for name, lo, hi in _neighbor_windows(first, stop, n)
    ]
    deltas = [abs(trial["D_cm2_s"] - slope) for trial in trials]
    max_shift = max(deltas) if deltas else None
    relative = max_shift / abs(slope) if slope and max_shift is not None else None
    failures = []
    if slope <= 0:
        failures.append("nonpositive_slope")
    if time[stop - 1] / time[first] < _MIN_TIME_RATIO:
        failures.append("narrow_lag_span")
    if growth is None or not _ALPHA_MIN <= growth <= _ALPHA_MAX:
        failures.append("msd_growth_inconsistent_with_diffusion")
    if fit["R_squared"] < _R2_MIN:
        failures.append("poor_linearity")
    if relative is None or relative > _MAX_WINDOW_SHIFT:
        failures.append("window_sensitive")
    result.update(
        status="not_identified" if failures else "identified", reasons=failures,
        fit=fit, apparent_D_cm2_s=slope, D_cm2_s=None if failures else slope,
        log_msd_exponent=growth,
        window_sensitivity={
            "windows": trials, "max_absolute_shift_cm2_s": max_shift,
            "max_relative_shift": relative,
        },
        block_uncertainty=_block_estimates(
            coords, float(time[1] - time[0]), axes, first, stop, block_frames,
        ),
    )
    return result



def fit_size_dependence(length_a, diffusion_cm2_s):
    """OLS sensitivity D(L) = D_infinity + c/L for comparable cubic boxes.

    Input lengths in Å and independently resolved positive D in cm²/s.
    The intercept is a model extrapolation. Scatter is conditional on 1/L.
    """
    length, values = map(lambda a: np.asarray(a, float), (length_a, diffusion_cm2_s))
    if (length.ndim != 1 or values.shape != length.shape
            or not np.isfinite([length, values]).all()
            or len(np.unique(length)) < 3 or min(length) <= 0 or min(values) <= 0):
        raise ValueError("Need positive resolved D at three or more distinct sizes.")
    x = 1 / length
    slope, intercept = np.polyfit(x, values, 1)
    residuals = values - (slope * x + intercept)
    variance = residuals @ residuals / (len(x) - 2)
    se = np.sqrt(variance * (1 / len(x) + x.mean()**2 / np.sum((x-x.mean())**2)))
    return dict(intercept_cm2_s=intercept, slope_cm2_angstrom_s=slope,
                residual_cm2_s=residuals, intercept_se_cm2_s=se,
                status="model_extrapolation" if intercept > 0 else "nonpositive_intercept")
