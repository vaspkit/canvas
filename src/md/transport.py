"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.transport
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Mean Squared Displacement (MSD) & Anisotropic Projections:
   - Computes continuous Cartesian displacement tracking with multi-origin sampling.
   - Evaluates total isotropic MSD as well as directional profiles (MSD_x, MSD_y, MSD_z).
2. Einstein Self-Diffusion Coefficient & Linear Goodness-of-Fit (R^2):
   - Extracts self-diffusion coefficients D via linear regression over the Einstein regime.
   - Automatic unit conversion from Angstrom^2/ps to cm^2/s.
3. Self van Hove Correlation Function (G_s(r, t)):
   - Measures particle displacement probability distributions across designated lag times.
   - Distinguishes continuous Brownian diffusion from discrete hopping transitions.
4. Non-Gaussian Parameter (alpha_2(t)):
   - Quantifies dynamic heterogeneity and cage-breaking escape events.
5. Velocity Autocorrelation Function (VACF) & Vibrational Density of States (VDOS):
   - Computes normalized velocity autocorrelation functions.
   - Fourier cosine transformation with Hann windowing to yield phonon VDOS spectra.

Mathematical & Theoretical Foundations:
========================================
1. Mean Squared Displacement & Einstein Relation:
       MSD(t) = (1 / N) * sum_{i=1}^N < ||r_i(t_0 + t) - r_i(t_0)||^2 >
       D = (1 / 6) * lim_{t -> inf} [ d(MSD) / dt ]
       D_alpha = (1 / 2) * lim_{t -> inf} [ d(MSD_alpha) / dt ],  where alpha in {x, y, z}
   Unit Conversion:
       1 Angstrom^2 / ps = 10^-20 m^2 / 10^-12 s = 10^-8 m^2/s = 1e-4 cm^2/s.

2. Self van Hove Correlation Function:
       G_s(r, t) = [ 1 / (4 * pi * r^2 * dr * N) ] * sum_{i=1}^N < delta(r - ||r_i(t_0 + t) - r_i(t_0)||) >
   For ideal homogeneous Gaussian diffusion:
       G_s^{Gauss}(r, t) = [ 3 / (2 * pi * <Delta r^2(t)>) ]^(3/2) * exp( -3 * r^2 / (2 * <Delta r^2(t)>) )

3. Non-Gaussian Dynamical Heterogeneity Parameter:
       alpha_2(t) = [ 3 * <Delta r^4(t)> ] / [ 5 * <Delta r^2(t)>^2 ] - 1
   where alpha_2(t) = 0 denotes pure Gaussian diffusion, and alpha_2(t) > 0 marks dynamic heterogeneity.

4. Velocity Autocorrelation & Phonon VDOS:
       C_vv(t) = [ 1 / (3 * N) ] * sum_{i=1}^N < v_i(t_0) . v_i(t_0 + t) >
       VDOS(omega) = int_0^inf [ C_vv(t) / C_vv(0) ] * W_Hann(t) * cos(omega * t) dt
       W_Hann(t) = 0.5 * [ 1 + cos(pi * t / t_max) ]
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import math

import numpy as np
from scipy.fft import dct
from scipy.constants import Boltzmann as KB, elementary_charge as E

from canvas.core import _native
from canvas.core.execution import _ordered_blocks, current_execution, ordered_map
from canvas.md._geometry import min_image, selection, validate_trajectory


def compute_msd(
    coords: np.ndarray,
    selection_indices: np.ndarray,
    dt_ps: float,
    return_components: bool = False,
    method: str = "fft",
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Computes isotropic and anisotropic Mean Squared Displacement (MSD) vs. time.

    Parameters:
    -----------
    coords : np.ndarray
        Unwrapped continuous coordinates of shape (N_frames, N_atoms, 3).
    selection_indices : np.ndarray
        Zero-based atom indices of the target species.
    dt_ps : float
        Effective timestep between consecutive trajectory frames in picoseconds.
    return_components : bool, default=False
        If True, returns an additional (N_frames, 3) array containing (MSD_x, MSD_y, MSD_z).

    Returns:
    --------
    If return_components is False:
        Tuple[time_ps, msd_total]
    If return_components is True:
        Tuple[time_ps, msd_total, msd_components]  # msd_components[:, 0] is x, etc.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 3 or coords.shape[-1] != 3 or not len(coords) or not len(selection_indices) or not np.all(np.isfinite(coords)) or not np.isfinite(dt_ps) or dt_ps <= 0:
        raise ValueError("MSD requires finite coordinates, a nonempty selection and positive frame spacing.")
    msd_components = _msd_components(coords[:, selection_indices, :], method)
    msd_total = msd_components.sum(axis=1)
    time_ps = np.arange(len(coords), dtype=np.float64) * dt_ps

    if return_components:
        return time_ps, msd_total, msd_components
    return time_ps, msd_total


def _power_spectrum(transformed):
    """Use owned FFT storage for the power spectrum, before inverse FFT."""
    native = _native.select("power", transformed.size >= 524288)
    if native and transformed.dtype == np.complex128 and transformed.flags.writeable:
        flat = transformed.ravel(order="K")
        if np.shares_memory(flat, transformed):
            native(flat.size, flat)
            return transformed
    return transformed * transformed.conj()


def _linear_correlation(samples, axis, fft_len):
    """Zero padding to at least 2N-1 prevents circular time-origin wraparound."""
    spectrum = np.fft.rfft(samples, n=fft_len, axis=axis)
    return np.fft.irfft(_power_spectrum(spectrum), n=fft_len, axis=axis)


def _autocorrelation_block(block):
    """Return unnormalized nonnegative-lag correlations along the full time axis."""
    nfft = 1 << (2 * len(block) - 1).bit_length()
    return _linear_correlation(block, 0, nfft)[:len(block)]


def _independent_columns(function, samples):
    """Split only non-temporal columns. Keep every cross-frame time origin."""
    workers = min(current_execution()["num_workers"], samples.shape[1])
    if workers <= 1:
        return function(samples)
    chunks = np.array_split(samples, workers, axis=1)
    # Direct MSD has O(frames² * columns) work. For a padded FFT bound the
    # number of real samples instead (2**19 doubles = 4 MiB per work array).
    n = len(samples)
    if function is _direct_msd_block:
        small = n * samples.size < 65536
    else:
        nfft = 1 << (2 * n - 1).bit_length()
        small = nfft * (samples.size // n) <= 2**19
    return np.concatenate(_ordered_blocks(function, chunks, small=small), axis=1)


def _direct_msd_block(block):
    """Return lag and atom resolved mean squared displacements in Å²."""
    return _msd_components(block, "direct", per_atom=True)


def _msd_components(sel, method, *, per_atom=False):
    """Compute multi-origin Cartesian MSD, optionally retaining the atom axis."""
    if (method == "direct" and sel.shape[1] > 1
            and current_execution()["num_workers"] > 1):
        parts = _independent_columns(_direct_msd_block, sel)
        return parts if per_atom else parts.mean(axis=1)
    # FFT multi-origin estimator; remove a constant offset to avoid cancellation.
    sel = sel - sel[0:1]
    n = len(sel)
    if method == "direct":
        msd_components = np.zeros(sel.shape if per_atom else (n, 3))
        native = _native.select("msd", n * sel.size >= 65536)
        if (native and sel.ndim == 3 and sel.shape[2] == 3 and sel.shape[1]
                and sel.dtype == np.float64):
            native(n, sel.shape[1], int(per_atom), np.ascontiguousarray(sel),
                   msd_components)
            return msd_components
        average_axes = 0 if per_atom else (0, 1)
        for lag in range(1, n):
            msd_components[lag] = np.mean((sel[lag:] - sel[:-lag])**2,
                                         axis=average_axes)
    elif method == "fft":
        lag = np.arange(n)
        corr = _independent_columns(_autocorrelation_block, sel)
        if per_atom:
            squares = sel**2
            counts = (n - lag)[:, None, None]
        else:
            corr = corr.sum(axis=1)
            squares = np.sum(sel**2, axis=1)
            counts = (n - lag)[:, None] * sel.shape[1]
        cumulative = np.concatenate([np.zeros_like(squares[:1]),
                                     np.cumsum(squares, axis=0)], axis=0)
        numer = cumulative[n] - cumulative[lag] + cumulative[n - lag] - 2 * corr
        msd_components = np.maximum(numer / counts, 0.)
    else:
        raise ValueError("MSD method must be fft or direct.")
    msd_components[0] = 0.
    return msd_components


def fit_diffusion_coefficient(
    time_ps: np.ndarray,
    msd: np.ndarray,
    fit_range: Tuple[float, float] = (0.2, 0.8),
    dim: int = 3,
) -> Tuple[float, float]:
    """
    Extracts diffusion coefficient D (in cm^2/s) using the generalized Einstein relation.
    
    Formula:
        D = [1 / (2 * dim)] * (d MSD / dt)
        (dim=3 for total, dim=1 for single axis x/y/z, dim=2 for in-plane xy)
    """
    time_ps, msd = np.asarray(time_ps), np.asarray(msd)
    if len(time_ps) < 2 or time_ps.shape != msd.shape or not np.all(np.isfinite(time_ps)) or not np.all(np.isfinite(msd)) or np.any(np.diff(time_ps) <= 0):
        raise ValueError("Diffusion fit requires finite data on an increasing time grid.")
    if dim not in (1, 2, 3) or not (0 <= fit_range[0] < fit_range[1] <= 1):
        raise ValueError("Invalid fit range or diffusion dimension.")
    n_pts = len(time_ps)
    i0 = int(n_pts * fit_range[0])
    i1 = max(int(n_pts * fit_range[1]), i0 + 2)

    t_fit = time_ps[i0:i1]
    msd_fit = msd[i0:i1]

    if len(t_fit) < 2:
        raise ValueError("Diffusion fit needs at least two samples.")
    d_cm2_s, r_squared, _ = _linear_diffusion_fit(t_fit, msd_fit, dim)
    return d_cm2_s, r_squared


def _linear_diffusion_fit(t_fit, msd_fit, dim):
    poly, residuals, _, _, _ = np.polyfit(t_fit, msd_fit, 1, full=True)
    slope = poly[0]  # in Angstrom^2 / ps

    # Generalized Einstein factor: 1 / (2 * dim)
    # Unit conversion: 1 Angstrom^2 / ps = 1e-4 cm^2 / s
    d_cm2_s = (slope / (2.0 * dim)) * 1e-4

    # Calculate R^2 goodness of fit
    ss_tot = np.sum((msd_fit - np.mean(msd_fit)) ** 2)
    r_squared = 1.0 - (residuals[0] / ss_tot) if ss_tot > 0 and len(residuals) > 0 else 1.0

    return float(d_cm2_s), float(r_squared), float(poly[1])


def compute_self_van_hove(
    unwrapped_coords: np.ndarray,
    selection_indices: np.ndarray,
    lag_frame: int,
    r_max: float = 6.0,
    n_bins: int = 150,
    normalization: str = "volume",
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes self van Hove correlation function G_s(r, t)."""
    if not len(selection_indices) or not np.isfinite(r_max) or r_max <= 0 or int(n_bins) != n_bins or n_bins <= 0:
        raise ValueError("van Hove selection, radius and bin count must be valid.")
    sel = unwrapped_coords[:, selection_indices, :]
    n_frames, n_atoms, _ = sel.shape

    if int(lag_frame) != lag_frame or lag_frame < 0 or lag_frame >= n_frames:
        raise ValueError(f"lag_frame ({lag_frame}) exceeds trajectory length ({n_frames}).")

    disp = np.zeros_like(sel) if lag_frame == 0 else sel[lag_frame:] - sel[:-lag_frame]
    disp_norms = np.linalg.norm(disp, axis=-1).flatten()

    bin_edges = np.linspace(0.0, r_max, n_bins + 1)
    hist, _ = np.histogram(disp_norms[disp_norms < r_max], bins=bin_edges)

    r_lower = bin_edges[:-1]
    r_upper = bin_edges[1:]
    shell_vols = (4.0 / 3.0) * np.pi * (r_upper**3 - r_lower**3)

    total_samples = len(disp_norms)
    if normalization not in ("volume","radial"):
        raise ValueError("Self van Hove normalization must be volume or radial.")
    gs = hist / (total_samples * (shell_vols if normalization == "volume" else np.diff(bin_edges)))
    r_centers = 0.5 * (r_lower + r_upper)

    return r_centers, gs


def compute_non_gaussian_parameter(
    unwrapped_coords: np.ndarray,
    selection_indices: np.ndarray,
    dt_ps: float,
    stride: int = 1,
    dimension: int = 3,
    max_lag=None,
    return_moments=False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes alpha_2(t) measuring non-Gaussian dynamical heterogeneity."""
    sel = unwrapped_coords[:, selection_indices, :]
    n_frames, n_atoms, _ = sel.shape
    if not len(selection_indices) or int(stride) != stride or stride < 1 or not np.isfinite(dt_ps) or dt_ps <= 0:
        raise ValueError("Non-Gaussian analysis requires valid selection, stride and frame interval.")
    if dimension not in (2,3):
        raise ValueError("Non-Gaussian dimension must be 2 or 3.")
    last = n_frames//2-1 if max_lag is None else max_lag
    if not isinstance(last,int) or last >= n_frames or (last < 0 and max_lag is not None):
        raise ValueError("Invalid maximum lag.")
    times, alpha2_vals, second, fourth = [], [], [], []

    first = 0 if return_moments else 1
    for lag in range(first,last+1,stride):
        disp = sel[lag:,:,:dimension] - sel[:n_frames-lag,:,:dimension]
        dr2 = np.sum(disp**2, axis=-1)
        mean_dr2 = np.mean(dr2)
        mean_dr4 = np.mean(dr2**2)

        if mean_dr2 > 1e-12:
            a2 = dimension*mean_dr4/((dimension+2)*mean_dr2**2)-1.0
        else:
            a2 = 0.0

        times.append(lag * dt_ps)
        alpha2_vals.append(a2)
        second.append(mean_dr2)
        fourth.append(mean_dr4)
    if return_moments:
        return dict(time_ps=np.asarray(times),alpha2=np.asarray(alpha2_vals),
                    moment2_a2=np.asarray(second),moment4_a4=np.asarray(fourth))
    return np.asarray(times), np.asarray(alpha2_vals)


def compute_vacf_vdos(
    velocities: np.ndarray,
    selection_indices: np.ndarray,
    dt_fs: float,
    max_freq_thz: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes Vibrational Density of States (VDOS) via Fourier cosine transform of VACF."""
    velocities = np.asarray(velocities, dtype=float)
    if velocities.ndim != 3 or velocities.shape[-1] != 3 or len(velocities) < 3 or not np.all(np.isfinite(velocities)) or not len(selection_indices):
        raise ValueError("VDOS requires at least three finite velocity frames and a nonempty selection.")
    if not np.isfinite(dt_fs) or dt_fs <= 0 or not np.isfinite(max_freq_thz) or max_freq_thz <= 0:
        raise ValueError("VDOS frame interval and frequency limit must be finite and positive.")
    sel = velocities[:, selection_indices, :]
    # Wiener-Khinchin: the periodogram equals the transform of the biased
    # autocorrelation. Taper velocities (not C(0)) and retain a nonnegative PSD.
    centered = sel - np.mean(sel, axis=0, keepdims=True)
    window = np.hanning(len(sel))[:, None, None]
    spectrum = np.fft.rfft(centered * window, axis=0)
    psd = np.sum(np.abs(spectrum)**2, axis=(1, 2)) / np.sum(window**2)
    freqs_thz = np.fft.rfftfreq(len(sel), d=dt_fs / 1000.)
    if len(psd) > 1:
        psd[1:-1 if len(sel) % 2 == 0 else None] *= 2
    integral = np.trapz(psd, freqs_thz)
    if integral <= 0:
        raise ValueError("VDOS cannot be normalized for a trajectory with no velocity fluctuations.")
    psd /= integral  # Unit-area vibrational spectrum, not a 3N-normalized DOS.
    mask = freqs_thz <= max_freq_thz
    return freqs_thz[mask], psd[mask]


def compute_vacf(velocities, selection_indices, dt_fs):
    """Multi-origin velocity autocorrelation, normalized by its zero-lag value."""
    v = np.asarray(velocities, dtype=float)[:, selection_indices, :]
    if v.ndim != 3 or not len(v) or not len(selection_indices) or not np.all(np.isfinite(v)) or not np.isfinite(dt_fs) or dt_fs <= 0:
        raise ValueError("VACF needs finite velocities, nonempty selection and positive frame spacing.")
    n = len(v)
    corr = _dot_autocorrelation_sum(v, n - 1, parallel=True)
    corr /= np.arange(n,0,-1)*v.shape[1]*3
    if corr[0] <= 0:
        raise ValueError("VACF is undefined for zero velocities.")
    return np.arange(n)*dt_fs/1000., corr/corr[0]


def _origin_sums(item):
    """Sum self and collective charge MSD over owned origins only.

    Each block contains all ions and a right halo of up to max_lag frames.
    Squaring sum_i q_i dr_i *after* summing ions retains signed cross terms.
    Curves have units e² Å² for charges in e and Cartesian coordinates in Å.
    """
    coords, q, owned, max_lag = item
    sums = np.zeros((2, max_lag + 1))
    for lag in range(1, max_lag + 1):
        count = min(owned, len(coords) - lag)
        if count <= 0:
            break
        dr = coords[lag:lag + count] - coords[:count]
        sums[0, lag] = np.sum(np.sum(np.sum(dr**2, axis=-1) * q[None, :]**2, axis=1))
        cd = np.einsum("tad,a->td", dr, q)
        sums[1, lag] = np.sum(np.sum(cd**2, axis=-1))
    return sums


def _displacement_statistics(coords, q, max_lag, *, parallel=False):
    """Normalize once by all N−lag origins after ordered block accumulation."""
    n = len(coords)
    workers = current_execution()["num_workers"] if parallel else 1
    if workers == 1:
        sums = _origin_sums((coords, q, n, max_lag))
    else:
        # Bound overlap and memory even for a long requested lag window.
        width = max(max_lag, (n + workers - 1) // workers, 1)
        jobs = ((coords[start:start + width + max_lag], q, width, max_lag)
                for start in range(0, n, width))
        sums = sum(ordered_map(_origin_sums, jobs))
    self_msd, charge_msd = sums / np.arange(n, n - max_lag - 1, -1)
    return self_msd, charge_msd


_CONDUCTIVITY_FIT_RANGE = (0.3, 0.8)


def compute_ionic_conductivity(
    unwrapped_coords, cells, charges_e, temperature_k, dt_fs,
    fit_range=_CONDUCTIVITY_FIT_RANGE, max_lag=None, dim=3, axes=None,
    fit_lags=None, volume_a3=None,
):
    """Einstein ion conductivity with correlated and Nernst-Einstein estimates.

    Returns sigma_charge, sigma_NE in S/m, H_R=sigma_NE/sigma_charge,
    i.e. inverse of the occasionally used alternative 'Haven factor'.
    Charges are specified for ALL atoms in multiples of elementary charge.
    The collective charge sum retains correlated cross-species motion.
    NOTE: stationary NVT cell assumption; uses initial-cell volume and rejects
    variable-volume input rather than silently fitting an NPT trajectory.
    The diagnostics field reports a shared positive-lag fit for both estimates.
    With the default fractions and no explicit fit_lags, it can select a shorter
    common window. The top-level fields always retain the historical fit.
    To use an exact window for both outputs, pass the inclusive fit_lags pair.
    """
    from canvas.md.conductivity import diagnose_conductivity

    x,h=validate_trajectory(unwrapped_coords,cells)
    q=np.asarray(charges_e,dtype=float)
    if q.shape!=(x.shape[1],) or not np.all(np.isfinite(q)) or not np.any(q):
        raise ValueError('charges_e must provide finite nonzero charges for each atom')
    if temperature_k<=0 or dt_fs<=0 or dim not in (1,2,3):
        raise ValueError('Positive temperature and timestep, dim=1,2,3 required')
    if axes is None:
        if dim != 3: raise ValueError('dim<3 requires explicit Cartesian axes')
        axes=(0,1,2)
    if len(axes)!=dim or len(set(axes))!=dim or any(a not in (0,1,2) for a in axes):
        raise ValueError('axes must be dim distinct Cartesian indices')
    x=x.copy();x[:,:,list(set((0,1,2))-set(axes))]=0.
    # Volume is still full simulation-cell volume; result is 3D-equivalent S/m.
    if not np.allclose(h,h[0],rtol=1e-8,atol=1e-8):
        raise ValueError('Fixed simulation cell is required for Einstein conductivity fitting')
    if not 0<=fit_range[0]<fit_range[1]<=1: raise ValueError('Invalid fit range')
    n=len(x); m=n//2 if max_lag is None else int(max_lag)
    if not 2<=m<n: raise ValueError('max_lag must be 2..nframes-1')
    tt=np.arange(m+1)*dt_fs*1e-15
    selfw, collective = _displacement_statistics(x, q, m, parallel=True)
    i0=max(1,int(m*fit_range[0]));i1=min(m+1,max(i0+2,int(m*fit_range[1])+1))
    if fit_lags is not None:
        i0, last = fit_lags
        if not 1 <= i0 < last <= m:
            raise ValueError("Conductivity fit lags must be 1 <= first < last <= max_lag.")
        i1 = last+1
    volume = abs(np.linalg.det(h[0])) if volume_a3 is None else float(volume_a3)
    if not np.isfinite(volume) or volume <= 0 or not np.isfinite(temperature_k):
        raise ValueError("Temperature and reference volume must be finite and positive.")
    v=volume*1e-30
    factor=(E**2 * 1e-20)/(2*dim*v*KB*temperature_k)
    s_ne=np.polyfit(tt[i0:i1],selfw[i0:i1],1)[0]*factor
    s_ch=np.polyfit(tt[i0:i1],collective[i0:i1],1)[0]*factor
    return {'time_ps':tt*1e12,'self_weighted_msd_a2':selfw,
            'charge_msd_e2_a2':collective,'sigma_ne_s_m':float(s_ne),
            'sigma_charge_s_m':float(s_ch),
            'haven_ratio_ne_over_charge':float(s_ne/s_ch) if s_ch>0 else np.nan,
            'fit_lag_frames':(i0,i1),'charge_convention':'effective ionic charges (e)',
            'diagnostics': diagnose_conductivity(
                x, q, tt, selfw, collective, factor, (i0, i1),
                automatic=fit_lags is None and tuple(fit_range) == _CONDUCTIVITY_FIT_RANGE,
            )}


def compute_arrhenius_analysis(temperature_k,diffusion_cm2_s,weights=None,phases=None):
    """Fit D=D0 exp(-Ea/(kB T)); temperatures K, D cm^2/s, Ea eV."""
    T=np.asarray(temperature_k,float);D=np.asarray(diffusion_cm2_s,float)
    if T.ndim!=1 or T.shape!=D.shape or len(T)<3 or np.any(T<=0) or np.any(D<=0) or not np.all(np.isfinite(T+D)):
        raise ValueError('At least three positive finite diffusion measurements are required')
    if phases is not None:
        labels = np.asarray(phases)
        if (labels.shape != T.shape or labels.dtype.kind not in "US"
                or any(not label.strip() for label in labels)):
            raise ValueError("Provide one nonempty phase name per observation.")
        if weights is not None and np.shape(weights) != T.shape:
            raise ValueError("Weights must match all temperature observations.")
        return {"phase_fits": {
            name: compute_arrhenius_analysis(T[labels == name], D[labels == name],
                None if weights is None else np.asarray(weights)[labels == name])
            for name in dict.fromkeys(labels.tolist())}}
    if len(np.unique(T))<3: raise ValueError('At least three distinct temperatures required')
    x=1/T; y=np.log(D)
    w=np.ones_like(x) if weights is None else np.asarray(weights,float)
    if w.shape!=x.shape or np.any(w<=0) or not np.all(np.isfinite(w)):
        raise ValueError('weights must be positive inverse-variance weights')
    A=np.column_stack((x,np.ones(len(x))))
    mat=A.T@(w[:,None]*A)
    par=np.linalg.solve(mat,A.T@(w*y))
    pred=A@par;res=y-pred;ss=float(np.sum(w*res*res));total=float(np.sum(w*(y-np.average(y,weights=w))**2))
    cov=np.linalg.inv(mat)*ss/(len(x)-2)
    KB_EV=8.617333262145e-5
    return {'activation_energy_ev':float(-par[0]*KB_EV),'prefactor_cm2_s':float(np.exp(par[1])),
            'r_squared':float(1-ss/total) if total>0 else 1.,
            'activation_energy_stderr_ev':float(np.sqrt(max(0.,cov[0,0]))*KB_EV),
            'fit_diffusion_cm2_s':np.exp(pred),'temperature_k':T,'weighted':weights is not None}


def _runs(values):
    start=np.r_[0, np.flatnonzero(values[1:]!=values[:-1])+1]
    end=np.r_[start[1:],len(values)]
    return list(zip(start,end,values[start]))


def _stable_assignments(ids,min_dwell):
    """Dwell filtering: short transient segments attributed to neighboring stable site."""
    a=np.asarray(ids,int).copy()
    if min_dwell<=1:return a
    for _ in range(len(a)):
        changed=False
        for st,end,label in _runs(a):
            if end-st>=min_dwell:continue
            before=a[st-1] if st>0 else -1
            after=a[end] if end<len(a) else -1
            if before>=0 and after>=0 and before==after: new=before
            elif before>=0 and after<0:new=before
            elif after>=0 and before<0:new=after
            else:continue   # competing stable sites: no artificial event
            if new!=label:a[st:end]=new;changed=True
        if not changed:break
    return a


def _hopping_sequence(labels, ions, events, dt_fs, return_window_frames):
    """Record same-sample hop groups and censored site visits by ion.

    A short return is the next resolved hop to the immediately preceding
    site by the requested lag. Exclude right-censored unresolved outcomes.
    """
    groups = {}
    for atom, frame, before, after in sorted(events, key=lambda row: row[1]):
        groups.setdefault(frame, []).append([atom, before, after])
    visits, returns, eligible = [], 0, 0
    for k, atom in enumerate(ions):
        row = labels[:, k]
        for start, end, site in _runs(row):
            if site < 0:
                continue
            left = not start or row[start-1] < 0
            right = end == len(row) or row[end] < 0
            duration = int(end - start - int(right))
            visits.append(dict(atom=int(atom), site=int(site), frame=int(start),
                               left_censored=bool(left), right_censored=bool(right),
                               observed_fs=duration*dt_fs))
            if not left and (not right or duration >= return_window_frames):
                eligible += 1
                if (not right and duration <= return_window_frames
                        and row[end] == row[start-1]):
                    returns += 1
    return dict(
        hop_groups=[dict(frame=frame, time_fs=frame*dt_fs, transitions=items,
                         coincident=len(items) > 1) for frame, items in groups.items()],
        site_visits=visits, return_window_frames=return_window_frames,
        eligible_hops=eligible, short_returns=returns,
        short_return_probability=returns/eligible if eligible else None,
    )


def compute_ion_hopping(coords,cells,ion_indices,site_fractional,max_site_distance=1.5,
                        min_dwell_frames=2,dt_fs=1.,pbc=(True,True,True),dwell_mode="retrospective",
                        return_window_frames=None):
    """Assign each selected ion to nearest static fractional site per frame.

    Sites assumed lattice-fixed; return site labels -1 outside capture radius.
    Dwell filtering reduces single-frame recrossings; no auto site discovery.
    Exposure-normalized transition rate units ps^-1, occupancy sums to one
    only when all ions remain within known sites.
    """
    x,h=validate_trajectory(coords,cells)
    ions=selection(ion_indices,x.shape[1]); sites=np.asarray(site_fractional,float)
    if sites.ndim!=2 or sites.shape[1]!=3 or len(sites)<1 or not np.all(np.isfinite(sites)):
        raise ValueError('site_fractional must be (Nsite>=1,3)')
    if max_site_distance<=0 or min_dwell_frames<1 or dt_fs<=0:
        raise ValueError('Positive capture radius, dwell and timestep required')
    if return_window_frames is None:
        return_window_frames = int(min_dwell_frames)
    if type(return_window_frames) is not int or return_window_frames <= 0:
        raise ValueError("return_window_frames must be a positive integer.")
    nsite=len(sites);labels=np.full((len(x),len(ions)),-1,int)
    for t in range(len(x)):
        cart=sites@h[t];d=min_image(x[t,ions,None,:]-cart[None,:,:],h[t],pbc)
        distances=np.linalg.norm(d,axis=-1); candidate=np.argmin(distances,axis=1)
        labels[t]=np.where(distances[np.arange(len(ions)),candidate]<max_site_distance,candidate,-1)
    if dwell_mode not in ("causal","retrospective"):
        raise ValueError("dwell_mode must be causal or retrospective.")
    for k in range(len(ions)):
        if dwell_mode == "retrospective":
            labels[:,k] = _stable_assignments(labels[:,k],int(min_dwell_frames))
            continue
        stable, candidate, run = labels[0,k],labels[0,k],0
        for t in range(1,len(labels)):
            observed = labels[t,k]
            if observed == stable:
                candidate,run = stable,0
            elif observed == candidate:
                run += 1
            else:
                candidate,run = observed,1
            if run >= min_dwell_frames:
                stable,run = candidate,0
            labels[t,k] = stable
    counts=np.zeros((nsite,nsite),int);events=[]
    for k,atom in enumerate(ions):
        previous=-1
        for start,end,site in _runs(labels[:,k]):
            if site>=0 and previous>=0 and site!=previous:
                counts[previous,site]+=1
                events.append((int(atom),int(start),int(previous),int(site)))
            if site>=0:previous=int(site)
            else:previous=-1
    dwell=np.bincount(labels[labels>=0],minlength=nsite)
    total=len(labels)*len(ions)
    occupancy=dwell/total
    transitions=counts/np.maximum(counts.sum(axis=1,keepdims=True),1)
    exposed = labels[:-1] if dwell_mode=="causal" else labels
    exposure = np.bincount(exposed[exposed>=0],minlength=nsite)
    rates = np.divide(counts,exposure[:,None]*dt_fs/1000.,
                      out=np.zeros_like(counts,float),where=exposure[:,None]>0)
    return {**_hopping_sequence(labels, ions, events, dt_fs, return_window_frames),
            'assignments':labels,'occupancy':occupancy,'events':np.array(events,dtype=int).reshape(-1,4),
            'hop_counts':counts,'transition_probability':transitions,
            'rates_per_ps':rates,'event_time_fs':np.asarray([e[1]*dt_fs for e in events]),
            'unassigned_fraction':float(np.mean(labels<0))}



def _find_diffusive_window(
    time, total, usable, line_stats, min_time_ratio=1., accept_window=None,
):
    """Select a stable window by linear fit and power-law growth."""
    window = max(12,int(np.ceil(.1*usable)))
    step = max(1,usable//150)
    best_score = -np.inf
    first = stop = None
    for start in range(1,usable-window+1,step):
        if time[start] <= 0 or total[start] <= 0:
            continue
        for end in range(start+window,usable+1,step):
            if (total[end-1] <= total[start]
                    or time[end-1] < min_time_ratio * time[start]):
                continue
            alpha = np.log(total[end-1]/total[start])/np.log(time[end-1]/time[start])
            if not .8 <= alpha <= 1.2:
                continue
            slope,r2 = line_stats(start,end)
            if slope<=0 or r2<.98:
                continue
            middle = start+(end-start)//2
            stability = abs(line_stats(start,middle)[0]-line_stats(middle,end)[0])/slope
            score = 3*r2-stability+.5*(end-start)/usable+.1*(start+1)/usable
            if (stability <= .25 and score > best_score
                    and (accept_window is None or accept_window(start, end, slope))):
                best_score,first,stop = score,start,end
    return first, stop


def fit_msd_window(time_fs, msd_components, method="automatic", last_points=None):
    """Fit the trajectory MSD in fs using a stable diffusive interval or final N points."""
    time = np.asarray(time_fs,float)
    components = np.asarray(msd_components,float)
    if (time.ndim != 1 or len(time)<3 or components.shape != (len(time),3)
            or not np.isfinite(time).all() or not np.isfinite(components).all()
            or np.any(np.diff(time)<=0)):
        raise ValueError("MSD fit needs increasing finite times and three Cartesian columns.")
    values = np.column_stack((components,components.sum(axis=1)))
    total = values[:,-1]

    def line_stats(start, stop):
        t, y = time[start:stop],total[start:stop]
        slope, intercept = np.polyfit(t,y,1)
        variance = np.sum((y-y.mean())**2)
        r2 = 1-np.sum((y-slope*t-intercept)**2)/variance if variance>0 else 1.
        return slope,r2

    if method == "manual":
        if not isinstance(last_points,int) or not 2 <= last_points <= len(time):
            raise ValueError("Specify 2..number of saved MSD points for a manual fit.")
        first, stop = len(time)-last_points,len(time)
    elif method == "automatic":
        usable = min(len(time)-1,max(3,int(.8*len(time))))
        first, stop = _find_diffusive_window(time, total, usable, line_stats)
        if first is None:
            raise ValueError("No physically plausible stable diffusive interval found.")
    else:
        raise ValueError("MSD fitting method must be automatic or manual.")
    slopes, intercepts = np.polyfit(time[first:stop],values[first:stop],1)
    return dict(fit_lags=[first,stop-1], fit_times_fs=time[[first,stop-1]], r2=line_stats(first,stop)[1],
                diffusion_cm2_s=slopes*np.array([.05,.05,.05,.1/6]),
                slopes_a2_fs=slopes, intercepts_a2=intercepts)


def diffusion_tensor(coords, timestep_fs, dimension, fit_lags, block_frames):
    """Fit the raw displacement covariance slope in Cartesian XY or XYZ."""
    first,last = fit_lags
    if dimension not in (2,3) or not 1 <= first < last-1 or last >= len(coords):
        raise ValueError("Tensor fitting requires at least three positive lags and 2D or 3D.")
    block_frames = min(len(coords),max(last+1,len(coords)//4)) if block_frames is None else block_frames
    if not last < block_frames <= len(coords):
        raise ValueError("Tensor block length must exceed the final lag.")
    time = np.arange(last+1)*timestep_fs
    def moments(values):
        x = values[:,:,:dimension]
        result = np.zeros((last+1,dimension,dimension))
        for lag in range(1,last+1):
            delta = (x[lag:]-x[:-lag]).reshape(-1,dimension)
            result[lag] = delta.T@delta/len(delta)
        return result
    def fit(values):
        slopes = np.polyfit(time[first:],values[first:].reshape(last-first+1,-1),1)[0]
        return .05*slopes.reshape(dimension,dimension)
    covariance = moments(coords)
    tensor = fit(covariance)
    blocks = np.array([fit(moments(coords[i:i+block_frames]))
                       for i in range(0,len(coords)-block_frames+1,block_frames)])
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    return dict(time_fs=time, covariance_a2=covariance, tensor_cm2_s=tensor,
                mean_diffusion_cm2_s=np.trace(tensor)/dimension,
                eigenvalues_cm2_s=eigenvalues,eigenvectors=eigenvectors,
                block_tensors_cm2_s=blocks, block_sd_cm2_s=blocks.std(axis=0,ddof=1) if len(blocks)>1 else None)


def _summed_correlations(samples):
    """Reduce non-temporal columns in bounded blocks, preserving all origins."""
    n = len(samples)
    fft_len = 1 << (2 * n - 1).bit_length()
    # Limit each padded float64 work array to about 2 MiB or one atom.
    width = max(1, (2**18) // (fft_len * max(1, math.prod(samples.shape[2:]))))
    result = np.zeros(n)
    for start in range(0, samples.shape[1], width):
        block = samples[:, start:start + width]
        # Invert each channel before summing. At the last lag just one
        # origin remains, so spectral reduction can amplify roundoff.
        channels = np.ascontiguousarray(np.moveaxis(block, 0, -1))
        corr = _linear_correlation(channels, -1, fft_len)
        result += corr[..., :n].sum(axis=tuple(range(samples.ndim - 1)))
    return result


def _dot_autocorrelation_sum(samples, lag, *, parallel=False):
    """Sum zero-padded dot correlations over all origins and components."""
    if samples.ndim == 2:
        return _autocorrelation_block(samples)[:lag + 1].sum(axis=1)
    if parallel and current_execution()["num_workers"] > 1:
        # The execution helper partitions atoms and keeps the time axis intact.
        workers = min(current_execution()["num_workers"], samples.shape[1])
        chunks = np.array_split(samples, workers, axis=1)
        fft_len = 1 << (2 * len(samples) - 1).bit_length()
        small = fft_len * (samples.size // len(samples)) <= 2**19
        return sum(_ordered_blocks(_summed_correlations, chunks, small=small))[:lag + 1]
    return _summed_correlations(samples)[:lag + 1]


def velocity_correlation(velocities_a_fs, timestep_fs, max_lag=None):
    """Unbiased all-origin dot VACF and Hann-tapered cosine spectrum.

    Input velocities are Å/fs. VACF is in Å²/ps². The frequency grid is
    the nonnegative cosine grid with spacing 1/(2*max_lag*dt).
    """
    velocities = np.asarray(velocities_a_fs)*1000
    n = len(velocities)
    lag = n-1 if max_lag is None else max_lag
    if not isinstance(lag,int) or not 1 <= lag < n:
        raise ValueError("Velocity correlations require 1 <= max_lag < number of velocity frames.")
    vacuum = _dot_autocorrelation_sum(velocities, lag)
    vacf = vacuum/(np.arange(n,n-lag-1,-1)*velocities.shape[1])
    indices = np.arange(lag+1)
    frequency = np.fft.rfftfreq(2*lag,timestep_fs/1000)
    weights = .5*(1+np.cos(np.pi*indices/lag))
    # DCT-I doubles the interior lag contributions and counts zero lag once.
    spectrum = timestep_fs*dct(weights*vacf,type=1)
    return dict(time_fs=indices*timestep_fs, vacf_a2_ps2=vacf,
                normalized_vacf=vacf/vacf[0] if vacf[0]>0 else np.zeros_like(vacf),
                frequency_thz=frequency, spectrum=spectrum)


def hopping_channels(assignments, site_fractional, cell_a, pbc, dt_fs, lags_fs):
    """Fit single/coincident site-hop moments including terminal residence.

    Input labels (frames, ions) are zero-based. Only complete assignments
    in a fixed cell are comparable. Site-center displacements use the
    unique shortest image. A coincident sample is not proof of interaction.
    """
    from canvas.core.geometry import image_translations
    from canvas.diffusion.transport import decompose_channels

    labels, sites = np.asarray(assignments), np.asarray(site_fractional, float)
    cell = np.asarray(cell_a, float)
    if (labels.ndim != 2 or labels.dtype.kind not in "iu" or not labels.size
            or sites.ndim != 2 or sites.shape[1] != 3 or not np.isfinite(sites).all()
            or labels.min() < 0 or labels.max() >= len(sites)
            or cell.shape != (3, 3) or not np.isfinite(cell).all()
            or np.linalg.matrix_rank(cell) != 3 or np.shape(pbc) != (3,)
            or not 0 < dt_fs < np.inf):
        raise ValueError("Require complete assignments, positive spacing and a fixed cell.")
    events, sequence, vectors = [], [], {}
    for frame, (previous, current) in enumerate(zip(labels, labels[1:]), 1):
        moving = np.flatnonzero(previous != current)
        for k in moving:
            pair = (previous[k], current[k])
            if pair not in vectors:
                dx = min_image((sites[pair[1]]-sites[pair[0]]) @ cell, cell, pbc)
                d = np.linalg.norm(dx)
                # Other shortest images differ by a translation of length <= 2d.
                shifts = image_translations(cell, pbc, 2*d+1e-10)
                ties = np.abs(np.linalg.norm(dx+shifts @ cell, axis=1)-d) <= 1e-10
                if d <= 1e-10 or np.count_nonzero(ties) != 1:
                    raise ValueError("Ambiguous periodic jump. Use labelled KMC images.")
                vectors[pair] = dx
            events.append([frame*dt_fs*1e-15, k+1, current[k]+1, *vectors[pair]])
            sequence.append("single" if len(moving) == 1 else "coincident")
    if not events:
        raise ValueError("No site changes to classify.")
    end = (len(labels)-1)*dt_fs*1e-15
    data = decompose_channels(events, labels.shape[1], np.asarray(lags_fs)*1e-15,
                              sequence, duration_s=end)
    return dict(events=events, event_channels=sequence, observation_s=end, **data)
