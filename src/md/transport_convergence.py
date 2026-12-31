"""Fixed-window transport scans and pooling of independent MD replicas."""

from hashlib import blake2b

import numpy as np

from canvas.core.execution import ordered_map
from canvas.md.analysis import TrajectoryAnalyzer
from canvas.md.green_kubo import (
    _conductivity_prefactor,
    _current_integral,
    _cutoff_indices,
    _integrate_acf,
)
from canvas.md.transport import _displacement_statistics


_NE = "sigma_ne_s_m"
_EINSTEIN = "einstein_sigma_charge_s_m"
_GK = "green_kubo_sigma_charge_s_m"
_HAVEN = "haven_ratio_ne_over_charge"
_OBSERVABLES = (_NE, _EINSTEIN, _GK, _HAVEN)
_CURVES = ("self_weighted_msd_a2", "charge_msd_e2_a2", "current_acf_e2_a2_ps2")


def _fixed_windows(dt_ps, frames, fit_window_ps, integration_window_ps):
    if fit_window_ps is None or integration_window_ps is None:
        raise ValueError("Both fixed windows must be supplied in ps.")
    time = np.arange(frames) * dt_ps
    fit = _cutoff_indices(time, frames, fit_window_ps)
    gk = _cutoff_indices(time, frames, integration_window_ps)
    if fit[0] == fit[1]:
        raise ValueError("The Einstein window must contain two or more sampled lags.")
    return fit, gk


def _window_report(dt_ps, fit, gk):
    return {
        "fit_lag_indices": list(fit), "integration_lag_indices": list(gk),
        "fit_window_ps": [value * dt_ps for value in fit],
        "integration_window_ps": [value * dt_ps for value in gk],
    }


def _sampled_temperature(result):
    if not result.thermodynamic_data_available:
        return None
    _, indices = result._trajectory_history_indices()
    values = np.asarray(result.temperatures)[indices]
    return values if np.all(np.isfinite(values)) else None


def _mean_temperature(values):
    return None if values is None else float(np.mean(values))


def _length_status(rows):
    """Assess variation over the final three nested prefixes, without a CI."""
    statuses = {}
    for key in _OBSERVABLES:
        values = [row["estimates"][key] for row in rows[-3:]]
        change = None
        if len(values) < 3:
            status = "insufficient_prefixes"
        elif any(
            value is None or not np.isfinite(value) or value <= 0 for value in values
        ):
            status = "unresolved"
        else:
            change = max(abs(value / values[-1] - 1) for value in values[:-1])
            status = "stable_over_tested_lengths" if change <= .10 else "not_stable"
        statuses[key] = {"status": status, "max_relative_change": change}
    return statuses


def scan_transport(
    result, charges_e, temperature_k, *, fit_window_ps, integration_window_ps,
    frame_counts=None, start_frame=1, dim=3, axes=None,
):
    """Compare nested prefixes of one saved trajectory using fixed lag windows.

    Frame selection starts at the one-based start_frame. Cuts use frame_counts
    relative to that start. Each row retains the original single-run diagnostics.
    Nested prefixes share data and supply no across-replica error estimate.
    """
    analyzer = result.analyzer
    if (isinstance(start_frame, bool) or not isinstance(start_frame, (int, np.integer))
            or not 1 <= start_frame < analyzer.n_frames):
        raise ValueError("start_frame must be one-based and precede the final frame.")
    if analyzer.velocities is None:
        raise ValueError("Transport convergence requires saved velocities.")
    start = start_frame - 1
    frames = analyzer.n_frames - start
    dt_ps = analyzer.dt_ps
    fit, gk = _fixed_windows(dt_ps, frames, fit_window_ps, integration_window_ps)
    max_lag = max(fit[1], gk[1])
    if frame_counts is None:
        frame_counts = sorted({max(max_lag + 1, int(frames * frac))
                               for frac in (.5, .75, 1.)})
    frame_counts = list(frame_counts)
    if not frame_counts or any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer))
        or not max_lag < n <= frames for n in frame_counts
    ) or frame_counts != sorted(set(frame_counts)):
        raise ValueError("frame_counts must increase and support both fixed windows.")

    temperatures = _sampled_temperature(result)

    def jobs():
        for count in frame_counts:
            frames_slice = slice(start, start + count)
            segment = TrajectoryAnalyzer(
                analyzer.coords[frames_slice], analyzer.elements, analyzer.cells[start],
                timestep_fs=analyzer.dt_fs, velocities=analyzer.velocities[frames_slice],
                trajectory_cells=analyzer.cells[frames_slice], pbc=analyzer.pbc,
                coordinates_unwrapped=analyzer.coordinates_unwrapped,
            )
            sampled = None if temperatures is None else temperatures[frames_slice]
            yield (segment, start, charges_e, temperature_k, dim, axes, fit, gk,
                   _mean_temperature(sampled))

    rows = list(ordered_map(_prefix_estimates, jobs()))
    return {
        "mode": "nested_prefixes", "start_frame": int(start_frame),
        "temperature_k": float(temperature_k), **_window_report(dt_ps, fit, gk),
        "prefixes": rows, "length_stability": _length_status(rows),
        "relative_length_stability_threshold": .10,
    }


def _prefix_estimates(item):
    """Keep fixed lag windows and complete time origins within each prefix."""
    segment, start, charges_e, temperature_k, dim, axes, fit, gk, mean_temperature = item
    count, dt_ps = segment.n_frames, segment.dt_ps
    max_lag = max(fit[1], gk[1])
    einstein = segment.calculate_ionic_conductivity(
        charges_e, temperature_k, max_lag=max_lag, fit_lags=fit, dim=dim, axes=axes,
    )
    gk_result = segment.calculate_green_kubo_conductivity(
        charges_e, temperature_k, max_lag=max_lag, dim=dim, axes=axes,
        integration_window_ps=tuple(lag * dt_ps for lag in gk),
    )
    diagnostics = einstein["diagnostics"]
    return {
        "frames": int(count), "last_frame": int(start + count),
        "duration_ps": (int(count) - 1) * dt_ps,
        "mean_sampled_temperature_k": mean_temperature,
        "estimates": {
            _NE: einstein[_NE], _EINSTEIN: einstein["sigma_charge_s_m"],
            _HAVEN: einstein[_HAVEN] if np.isfinite(einstein[_HAVEN]) else None,
            _GK: gk_result["apparent_sigma_charge_s_m"],
        },
        "einstein_diagnostics": diagnostics,
        "green_kubo_status": gk_result["status"],
        "green_kubo_reasons": gk_result["reasons"],
        "green_kubo_block_uncertainty": gk_result["block_uncertainty"],
    }


def _replica_curves(item):
    """Compute one full replica before lag-by-lag origin weighting."""
    analyzer, charges, axes, lag, factor = item
    coords = analyzer.coords[:, :, axes]
    self_msd, charge_msd = _displacement_statistics(coords, charges, lag)
    velocities = np.asarray(analyzer.velocities)[:, :, axes]
    current = 1000 * np.einsum("a,tad->td", charges, velocities)
    acf, _ = _current_integral(current, lag, analyzer.dt_ps, factor)
    return np.column_stack((self_msd, charge_msd, acf))


def _pooled_estimates(curves, time, dt_ps, factor, fit, gk):
    fit_slice = slice(fit[0], fit[1] + 1)
    slopes = np.polyfit(time[fit_slice], curves[fit_slice, :2], 1)[0]
    ne, charge = map(float, slopes * (factor / 2))
    cumulative = _integrate_acf(curves[:, 2], dt_ps, factor)
    return {
        _NE: ne, _EINSTEIN: charge,
        _GK: float(cumulative[gk[0]:gk[1] + 1].mean()),
        _HAVEN: ne / charge if charge > 0 else None,
    }, cumulative


def _replica_uncertainty(leave_one_out):
    """Delete one whole replica and repeat the pooled estimator, including ratios."""
    uncertainty = {}
    n = len(leave_one_out)
    for key in _OBSERVABLES:
        values = [row[key] for row in leave_one_out]
        if n < 3:
            status, error = "insufficient_replicas", None
        elif any(value is None for value in values):
            status, error = "undefined_leave_one_out_estimate", None
        else:
            status = "ok"
            error = float(np.sqrt((n - 1) * np.var(values, ddof=0)))
        uncertainty[key] = {"status": status, "standard_error": error}
    return uncertainty


def _reject_copied_segments(replicas):
    """Identify shared transitions without treating a common initial state as a run."""
    transitions = {}
    for replica_id, replica in enumerate(replicas):
        previous = None
        velocities = np.asarray(replica.velocities)
        for frame, (coords, velocity) in enumerate(zip(replica.coords, velocities)):
            # A common dtype and positive zero give equal values equal signatures.
            state = np.stack((coords, velocity)).astype(np.float64, copy=False)
            state[state == 0] = 0.
            signature = blake2b(state.tobytes(), digest_size=16).digest()
            if previous is not None:
                key = previous, signature
                other_id, other_frame = transitions.setdefault(
                    key, (replica_id, frame)
                )
                if other_id != replica_id:
                    other = replicas[other_id]
                    left = slice(other_frame - 1, other_frame + 1)
                    right = slice(frame - 1, frame + 1)
                    if (np.array_equal(other.coords[left], replica.coords[right])
                            and np.array_equal(other.velocities[left], velocities[right])):
                        raise ValueError(
                            "Duplicate or overlapping replicas cannot be pooled: "
                            f"replicas {other_id + 1} and {replica_id + 1} share "
                            f"a transition ending at frames {other_frame + 1} "
                            f"and {frame + 1} (one-based)."
                        )
            previous = signature


def pool_transport(
    trajectories, charges_e, temperature_k, *, fit_window_ps, integration_window_ps,
    dim=3, axes=None,
):
    """Pool independent MDResult trajectories using each lag's origin counts.

    All replicas must represent the same condition, with the same saved
    frame interval, atom order, fixed cell and periodicity. The caller is
    responsible for physical independence and thermodynamic comparability.
    Whole-replica jackknife errors are descriptive, especially for unequal
    lengths. The estimates by themselves do not certify a diffusion plateau.
    """
    results = list(trajectories)
    if len(results) < 2:
        raise ValueError("Pooling requires at least two independent trajectories.")
    if not np.isfinite(temperature_k) or temperature_k <= 0 or dim not in (1, 2, 3):
        raise ValueError("Use a finite positive temperature and dim=1, 2 or 3.")
    replicas = [result.analyzer for result in results]
    base = replicas[0]
    projection = base._diffusion_axes(dim, axes)
    charges = np.asarray(base._ionic_charges(charges_e), dtype=float)
    if (charges.shape != (base.n_atoms,) or not np.all(np.isfinite(charges))
            or not np.any(charges)):
        raise ValueError("charges_e needs finite per-atom values and a nonzero entry.")
    dt_ps = base.dt_ps
    sources = set()
    for i, replica in enumerate(replicas):
        replica._need_unwrapped()
        if replica.velocities is None:
            raise ValueError("Every replica must contain saved velocities.")
        if (replica.elements != base.elements or replica.pbc != base.pbc
                or not np.isclose(replica.dt_ps, dt_ps, rtol=1e-10, atol=1e-12)
                or not np.allclose(replica.cells, base.cells[0], rtol=1e-8, atol=1e-8)):
            raise ValueError(
                "Replicas must share atom order, PBC, frame spacing and fixed cell."
            )
        origins = getattr(results[i], "_trajectory_sources", ())
        if sources.intersection(origins):
            raise ValueError("Independent replicas cannot come from the same trajectory file.")
        sources.update(origins)
        for previous in replicas[:i]:
            if replica is previous or np.shares_memory(replica.velocities, previous.velocities):
                raise ValueError("Duplicate or overlapping replicas cannot be pooled.")
    _reject_copied_segments(replicas)
    frame_counts = np.array([replica.n_frames for replica in replicas])
    fit, gk = _fixed_windows(
        dt_ps, int(frame_counts.min()), fit_window_ps, integration_window_ps,
    )
    lag = max(fit[1], gk[1])
    lags = np.arange(lag + 1)
    time = dt_ps * lags
    weights = frame_counts[:, None] - lags
    volume = float(abs(np.linalg.det(base.cells[0])))
    factor = _conductivity_prefactor(volume, temperature_k, dim)
    jobs = ((replica, charges, projection, lag, factor) for replica in replicas)
    values = np.stack(list(ordered_map(_replica_curves, jobs)))
    weighted = values * weights[:, :, None]
    origin_counts = weights.sum(axis=0)
    numerator = weighted.sum(axis=0)
    curves = numerator / origin_counts[:, None]
    estimates, cumulative = _pooled_estimates(curves, time, dt_ps, factor, fit, gk)
    rows, leave_one_out = [], []
    for i, result in enumerate(results):
        row, _ = _pooled_estimates(values[i], time, dt_ps, factor, fit, gk)
        dropped = (numerator - weighted[i]) / (origin_counts - weights[i])[:, None]
        omitted, _ = _pooled_estimates(dropped, time, dt_ps, factor, fit, gk)
        rows.append({
            "replica": i + 1, "frames": int(frame_counts[i]),
            "mean_sampled_temperature_k": _mean_temperature(_sampled_temperature(result)),
            "estimates": row,
        })
        leave_one_out.append(omitted)
    return {
        "mode": "independent_replicas", "n_replicas": len(replicas),
        "temperature_k": float(temperature_k), "volume_a3": volume,
        **_window_report(dt_ps, fit, gk),
        "time_ps": time, "origin_counts": origin_counts, "replica_origin_counts": weights,
        **dict(zip(_CURVES, curves.T)), "cumulative_sigma_s_m": cumulative,
        "estimates": estimates, "replicas": rows, "leave_one_out": leave_one_out,
        "across_replica_uncertainty": _replica_uncertainty(leave_one_out),
        "uncertainty_method": "delete-one-replica jackknife",
    }
