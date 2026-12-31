"""Spectral and modal decompositions of a fixed-cell solid heat current."""

import numpy as np
from canvas.constants import AMU_TO_EV_FS2_PER_ANG2
from scipy.constants import Boltzmann, elementary_charge
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.integrate import cumulative_trapezoid


def heat_spectrum(
    velocity_m_s,
    virial_ev,
    interval_fs,
    *,
    drive_per_a=None,
    temperature_k=None,
    volume_a3=None,
):
    """One-sided virial-velocity cospectrum of the interaction current.

    W[t,i,a,b] multiplies v[t,i,b]. Parseval bin sums recover the mean
    interaction current, not its convective part. A specified HNEMD drive
    gives the longitudinal interaction contribution in W/(m K) per THz.
    No window, time-mean subtraction or post-hoc normalization is applied.
    """
    v, w = _signals(velocity_m_s, virial_ev, interval_fs)
    n = len(v)
    freq = rfftfreq(n, interval_fs * 1e-3)
    resolution = freq[1]
    power = (
        np.einsum("fiab,fib->fa", rfft(w, axis=0).conj(), rfft(v, axis=0)).real / n**2
    )
    power[1 : (n + 1) // 2] *= 2
    result = dict(
        frequency_thz=freq,
        bin_width_thz=resolution,
        current_ev_a_ps_per_thz=power / resolution,
        mean_interaction_ev_a_ps=power.sum(0),
    )
    if drive_per_a is not None:
        drive = np.asarray(drive_per_a, float)
        if drive.shape != (3,) or not np.isfinite(drive).all() or not np.any(drive):
            raise ValueError("Use a finite nonzero Cartesian HNEMD field in 1/Å")
        scale = _bulk(temperature_k, volume_a3)
        result["interaction_w_m_k_thz"] = (
            power
            @ drive
            * elementary_charge
            * 1e22
            / (resolution * scale * (drive @ drive))
        )
    elif temperature_k is not None or volume_a3 is not None:
        raise ValueError("Use temperature and volume only with a heat drive")
    return result


def _signals(v, w, dt):
    v, w = np.asarray(v, float), np.asarray(w, float)
    if (
        v.ndim != 3
        or v.shape[-1] != 3
        or len(v) < 3
        or v.shape[1] == 0
        or w.shape != (*v.shape, 3)
        or not np.isfinite(v).all()
        or not np.isfinite(w).all()
        or not 0 < dt < np.inf
    ):
        raise ValueError("Expected finite v[T,N,3], W[T,N,3,3] and positive dt")
    return v * 0.01, w  # m/s to Å/ps


def _bulk(temperature, volume):
    if any(x is None or not 0 < x < np.inf for x in (temperature, volume)):
        raise ValueError("Supply positive bulk temperature in K and volume in Å³")
    return temperature * volume


def modal_heat(
    velocity_m_s,
    virial_ev,
    site_energy_ev,
    masses_amu,
    modes,
    interval_fs,
    temperature_k,
    volume_a3,
    max_lag,
    groups=None,
):
    """Green-Kubo modal analysis for real mass-weighted supercell modes.

    Eigenvectors are columns of Q[3N,3N]. Project sqrt(m)v, not v, and
    correlate each group's current with the *total* current. Group all
    members of a degenerate subspace for basis-independent contributions.
    Uses the zero-mass-flow, single-component 3D solid convention.
    """
    v, w = _signals(velocity_m_s, virial_ev, interval_fs)
    n, atoms, _ = v.shape
    scale = _bulk(temperature_k, volume_a3)
    e, m = np.asarray(site_energy_ev, float), np.asarray(masses_amu, float)
    q = np.asarray(modes)
    if (
        e.shape != (n, atoms)
        or m.shape != (atoms,)
        or not np.isfinite(e).all()
        or not np.isfinite(m).all()
        or min(m) <= 0
        or q.shape != (3 * atoms, 3 * atoms)
        or np.iscomplexobj(q)
        or not np.allclose(q.T @ q, np.eye(len(q)), atol=1e-8, rtol=0)
        or type(max_lag) is not int
        or not 0 < max_lag < n
    ):
        raise ValueError("Invalid site data, mode basis or lag")
    if groups is None:
        groups = [[i] for i in range(len(q))]
    indices = [i for group in groups for i in group]
    if (
        not all(groups)
        or any(type(i) is not int for i in indices)
        or sorted(indices) != list(range(len(q)))
    ):
        raise ValueError("Partition all zero-based mode indices exactly once")
    v = v - np.average(v, axis=1, weights=m)[:, None]
    ke = 0.5 * AMU_TO_EV_FS2_PER_ANG2 * m * (v * v).sum(2) * 1e-6
    operator = w + (e + ke)[:, :, None, None] * np.eye(3)
    total = np.einsum("tiab,tib->ta", operator, v)
    root = np.sqrt(m)[:, None]
    weighted = (v * root).reshape(n, -1)
    size = next_fast_len(2 * n - 1)
    transform = rfft(total, n=size, axis=0)
    origins = n - np.arange(max_lag + 1)
    curves = []
    factor = (100 * elementary_charge) ** 2 / (
        3 * Boltzmann * temperature_k * scale * 1e-30
    )
    for ids in groups:
        columns = q[:, ids]
        part = (weighted @ columns @ columns.T).reshape(v.shape) / root
        j = np.einsum("tiab,tib->ta", operator, part)
        spectrum = (rfft(j, n=size, axis=0).conj() * transform).sum(1)
        c = irfft(spectrum, n=size)[: len(origins)] / origins
        curves.append(
            cumulative_trapezoid(c, dx=interval_fs * 1e-15, initial=0) * factor
        )
    return dict(
        lag_ps=np.arange(len(origins)) * interval_fs * 0.001,
        groups=groups,
        heat_current_ev_a_ps=total,
        group_w_m_k=np.asarray(curves),
        summed_w_m_k=np.sum(curves, axis=0),
    )
