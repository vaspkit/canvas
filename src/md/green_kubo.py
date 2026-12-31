"""Fixed-cell ionic Green–Kubo conductivity from saved Cartesian velocities."""

from itertools import combinations_with_replacement

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import cumulative_trapezoid

from canvas.md.transport import (
    _autocorrelation_block, _dot_autocorrelation_sum, _independent_columns,
)


_MIN_WINDOW_POINTS = 5
_MIN_BLOCKS = 3
_MAX_PLATEAU_SPREAD = .20
_MAX_TAIL_CORRELATION = .10
_MAX_MEAN_CURRENT_FRACTION = .02


def _conductivity_prefactor(volume_a3, temperature_k, dim):
    return elementary_charge**2 * 1e-8 / (
        dim * volume_a3 * 1e-30 * Boltzmann * temperature_k
    )


def _integrate_acf(acf, dt_ps, factor):
    return cumulative_trapezoid(acf, dx=dt_ps, initial=0.) * factor


def _current_integral(current, lag, dt_ps, factor, *, parallel=False):
    origins = np.arange(len(current), len(current) - lag - 1, -1)
    if parallel:
        # Split Cartesian components only after summing signed ionic currents.
        raw = _independent_columns(_autocorrelation_block, current)
        acf = raw[:lag + 1].sum(axis=1) / origins
    else:
        acf = _dot_autocorrelation_sum(current, lag) / origins
    integral = _integrate_acf(acf, dt_ps, factor)
    return acf, integral


def _decompose_current_by_species(velocities_a_fs, elements, charges_e, total):
    """Partition the signed current correlation and integral by species pair.

    For J_a(t) = sum_{i in a} q_i v_i(t), the diagonal is C_aa(t).
    It splits into the sum of single-ion autocorrelations (self) and all
    ordered correlations of distinct ions of a (distinct). Each off-diagonal
    entry appears once and contains C_ab(t) + C_ba(t), where
    C_ab(t) = <J_a(0) dot J_b(t)>. The finite-sample directions need not be equal.
    """
    acf_key = "current_acf_e2_a2_ps2"
    sigma_key = "cumulative_sigma_s_m"
    axes = total["axes"]
    dt_ps = total["frame_interval_ps"]
    lag = len(total["time_ps"]) - 1
    factor = _conductivity_prefactor(
        total["volume_a3"], total["temperature_k"], len(axes),
    )
    velocities = np.asarray(velocities_a_fs, dtype=float)
    n = len(velocities)
    origins = np.arange(n, n - lag - 1, -1)
    fft_len = 1 << (2 * n - 1).bit_length()
    names = np.asarray(elements)
    charges = np.asarray(charges_e, dtype=float)
    species = sorted(set(elements))
    spectra, self_acfs = {}, {}
    for label in species:
        ids = np.flatnonzero(names == label)
        atom_current = velocities[:, ids[:, None], axes]
        atom_current *= 1000 * charges[ids, None]
        group_current = atom_current.sum(axis=1)
        spectra[label] = np.fft.rfft(group_current, n=fft_len, axis=0)
        self_acfs[label] = _dot_autocorrelation_sum(atom_current, lag) / origins

    def curves(acf):
        return {acf_key: acf, sigma_key: _integrate_acf(acf, dt_ps, factor)}

    pairs = []
    for left, right in combinations_with_replacement(species, 2):
        spectrum = spectra[left].conj() * spectra[right]
        # Taking twice the real part includes both lag directions.
        if left != right:
            spectrum = 2 * spectrum.real
        acf = np.fft.irfft(spectrum, n=fft_len, axis=0)[:lag + 1].sum(axis=1)
        acf = acf / origins
        pair = {"species": [left, right], **curves(acf)}
        if left == right:
            pair["self"] = curves(self_acfs[left])
            pair["distinct"] = curves(acf - self_acfs[left])
        pairs.append(pair)
    reconstructed = {
        key: np.sum([pair[key] for pair in pairs], axis=0)
        for key in (acf_key, sigma_key)
    }
    return {
        "cross_pair_convention": "C_ab + C_ba, including both charge signs",
        "pairs": pairs,
        "reconstructed_total": reconstructed,
        "max_abs_reconstruction_error": {
            key: float(np.max(np.abs(reconstructed[key] - total[key])))
            for key in reconstructed
        },
    }


def _cutoff_indices(time, frame_count, window):
    if window is None:
        # Keep the default cutoffs short enough to leave disjoint blocks.
        last = min(len(time) - 1, max(1, (frame_count - 1) // 8))
        return max(1, (last + 1) // 2), last
    cutoffs = np.asarray(window, dtype=float)
    margin = 1e-10 * time[1]
    if (cutoffs.shape != (2,) or not np.all(np.isfinite(cutoffs))
            or not 0 < cutoffs[0] < cutoffs[1] <= time[-1] + margin):
        raise ValueError("integration_window_ps must lie within the positive lag grid.")
    first = max(1, int(np.searchsorted(time, cutoffs[0] - margin)))
    last = int(np.searchsorted(time, cutoffs[1] + margin, side="right")) - 1
    if last < first:
        raise ValueError("The integration window contains no sampled cutoff.")
    return first, last


def _block_uncertainty(current, first, last, dt_ps, factor, frames):
    n = len(current)
    if frames is None:
        block_count = max(1, min(4, n // (2 * last + 1)))
        frames = n // block_count
    if (isinstance(frames, bool) or not isinstance(frames, (int, np.integer))
            or not 1 <= frames <= n):
        raise ValueError("block_frames must be a positive integer within frame count.")
    frames = int(frames)
    values = []
    status = "lag_window_too_long"
    if frames > last + 1:
        for start in range(0, n - frames + 1, frames):
            _, curve = _current_integral(
                current[start:start + frames], last, dt_ps, factor,
            )
            values.append(float(np.mean(curve[first:last + 1])))
        status = "ok" if len(values) >= _MIN_BLOCKS else "insufficient_blocks"
    sd = float(np.std(values, ddof=1)) if status == "ok" else None
    return {
        "status": status, "block_frames": frames,
        "block_duration_ps": (frames - 1) * dt_ps, "n_blocks": len(values),
        "unused_frames": n % frames, "estimates_s_m": values,
        "sample_sd_s_m": sd,
        "standard_error_s_m": None if sd is None else sd / np.sqrt(len(values)),
    }


def green_kubo_conductivity(
    velocities_a_fs, cells, charges_e, temperature_k, dt_ps, axes,
    max_lag=None, integration_window_ps=None, block_frames=None, volume_a3=None,
):
    """Estimate conductivity in S/m from the collective current, with no taper.

    For formal charges q in e and v in Å/ps, let J = sum(q * v). Integrate
    its uncentered dot autocorrelation from zero to each lag. The prefactor is
    e² * 1e-8 / (d V k_B T), with V in m³ and d the selected Cartesian dimension.
    The reference volume is the full fixed cell unless overridden. Blocks use
    the same cutoff window and their standard error is descriptive.
    """
    velocities = np.asarray(velocities_a_fs, dtype=float)
    n, atoms, _ = velocities.shape
    charges = np.asarray(charges_e, dtype=float)
    if (charges.shape != (atoms,) or not np.all(np.isfinite(charges))
            or not np.any(charges)):
        raise ValueError("charges_e needs finite per-atom values and a nonzero entry.")
    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Green–Kubo conductivity requires finite positive temperature.")
    if not np.allclose(cells, cells[0], rtol=1e-8, atol=1e-8):
        raise ValueError("Green–Kubo conductivity requires a fixed simulation cell.")
    volume = abs(np.linalg.det(cells[0])) if volume_a3 is None else float(volume_a3)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Green–Kubo conductivity requires a finite positive volume.")
    lag = min(n - 1, max(1, n // 2)) if max_lag is None else max_lag
    if (isinstance(lag, bool) or not isinstance(lag, (int, np.integer))
            or not 1 <= lag < n):
        raise ValueError("max_lag must be an integer in 1..number of frames minus one.")

    factor = _conductivity_prefactor(volume, temperature_k, len(axes))
    current = 1000 * np.einsum("a,tad->td", charges, velocities[:, :, axes])
    acf, cumulative = _current_integral(current, lag, dt_ps, factor, parallel=True)
    time = np.arange(lag + 1) * dt_ps
    first, last = _cutoff_indices(time, n, integration_window_ps)
    cutoffs = cumulative[first:last + 1]
    apparent = float(np.mean(cutoffs))
    spread = float(np.ptp(cutoffs) / abs(apparent)) if apparent else None
    tail = float(np.mean(np.abs(acf[first:last + 1])) / acf[0]) if acf[0] else None
    mean_current = current.mean(axis=0)
    mean_fraction = float(mean_current @ mean_current / acf[0]) if acf[0] else None
    blocks = _block_uncertainty(current, first, last, dt_ps, factor, block_frames)
    se = blocks["standard_error_s_m"]

    reasons = []
    if not np.any(current):
        status = "zero_current"
        reasons = ["zero_current_on_saved_frames"]
    else:
        if len(cutoffs) < _MIN_WINDOW_POINTS:
            reasons.append("too_few_plateau_samples")
        if mean_fraction > _MAX_MEAN_CURRENT_FRACTION:
            reasons.append("large_mean_current")
        if tail > _MAX_TAIL_CORRELATION:
            reasons.append("current_autocorrelation_has_not_decayed")
        if spread is None or spread > _MAX_PLATEAU_SPREAD:
            reasons.append("cutoff_sensitive")
        if se is None:
            reasons.append(blocks["status"])
        if apparent <= 0 or (se is not None and apparent <= 2 * se):
            reasons.append("conductivity_unresolved")
        status = "not_identified" if reasons else "identified"
    return {
        "status": status, "reasons": reasons,
        "sigma_charge_s_m": apparent if status == "identified" else None,
        "apparent_sigma_charge_s_m": apparent,
        "time_ps": time, "current_acf_e2_a2_ps2": acf,
        "cumulative_sigma_s_m": cumulative,
        "integration_window": {
            "mode": "automatic" if integration_window_ps is None else "requested",
            "cutoff_window_ps": [float(time[first]), float(time[last])],
            "cutoff_lag_indices": [first, last], "cutoff_samples": len(cutoffs),
            "min_time_origins": n - last,
            "relative_plateau_spread": spread, "mean_abs_tail_acf_over_c0": tail,
        },
        "block_uncertainty": blocks, "mean_current_e_a_ps": mean_current,
        "mean_current_power_over_c0": mean_fraction,
        "temperature_k": float(temperature_k), "volume_a3": float(volume),
        "axes": list(axes), "frame_interval_ps": dt_ps,
        "net_charge_e": float(np.sum(charges)),
        "thresholds": {
            "min_cutoff_samples": _MIN_WINDOW_POINTS, "min_blocks": _MIN_BLOCKS,
            "max_relative_plateau_spread": _MAX_PLATEAU_SPREAD,
            "max_mean_abs_tail_acf_over_c0": _MAX_TAIL_CORRELATION,
            "max_mean_current_power_over_c0": _MAX_MEAN_CURRENT_FRACTION,
            "min_signal_to_block_standard_error": 2.,
        },
    }



def shear_viscosity(pressure_gpa, dt_ps, volume_a3, temperature_k,
                    max_lag=None, integration_window_ps=None, block_frames=None):
    """Green–Kubo viscosity of an isotropic bulk fluid in Pa s.

    Full microscopic pressure includes the kinetic and virial terms.
    Average xy, xz and yz after taking their separate correlations.
    Volume in Å³ times GPa² times ps gives the SI factor 1e-24.
    """
    pressure = np.asarray(pressure_gpa, float)
    if (pressure.ndim != 3 or pressure.shape[1:] != (3, 3) or len(pressure) < 3
            or not np.isfinite(pressure).all()
            or not np.allclose(pressure, pressure.transpose(0, 2, 1),
                               atol=1e-10, rtol=1e-7)):
        raise ValueError("Need complete symmetric microscopic pressure tensors in GPa.")
    if any(not np.isfinite(x) or x <= 0 for x in (temperature_k, dt_ps, volume_a3)):
        raise ValueError("Temperature, volume and sample spacing must be positive.")
    n = len(pressure)
    lag = n // 2 if max_lag is None else max_lag
    if type(lag) is not int or not 1 <= lag < n:
        raise ValueError("Require 1 <= max_lag < number of pressure samples.")
    shear = pressure[:, [0, 0, 1], [1, 2, 2]]
    scale = volume_a3 * 1e-24 / (Boltzmann * temperature_k)
    components = [_current_integral(shear[:, k:k+1], lag, dt_ps, scale)
                  for k in range(3)]
    acf, curves = np.transpose(components, (1, 2, 0))
    time = np.arange(lag+1)*dt_ps
    first, last = _cutoff_indices(time, n, integration_window_ps)
    window = slice(first, last+1)
    values = curves[window].mean(axis=1)
    mean = float(values.mean())
    blocks = _block_uncertainty(shear, first, last, dt_ps, scale/3, block_frames)
    blocks = {key.replace("_s_m", "_pa_s"): value for key, value in blocks.items()}
    se = blocks["standard_error_pa_s"]
    variance = acf[0].sum()
    reasons = []
    if len(values) < _MIN_WINDOW_POINTS:
        reasons.append("too_few_cutoffs")
    if variance <= 0 or np.sum(shear.mean(axis=0)**2) > _MAX_MEAN_CURRENT_FRACTION*variance:
        reasons.append("nonzero_mean_or_absent_shear")
    if np.abs(acf[window]).mean(axis=0).sum() > _MAX_TAIL_CORRELATION*variance:
        reasons.append("persistent_correlation")
    if mean <= 0 or np.ptp(values) > _MAX_PLATEAU_SPREAD*mean:
        reasons.append("cutoff_sensitive")
    if se is None or mean <= 2*se:
        reasons.append("unresolved_block_estimate")
    return dict(time_ps=time, components=["xy", "xz", "yz"], acf_gpa2=acf,
                cumulative_pa_s=curves, cutoff_window_ps=time[[first, last]],
                block_uncertainty=blocks, apparent_pa_s=mean,
                viscosity_pa_s=None if reasons else mean, reasons=reasons,
                status="not_identified" if reasons else "candidate",
                temperature_k=temperature_k, volume_a3=volume_a3)
