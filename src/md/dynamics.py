"""Time-correlation and molecular topology analysis for CANVAS MD.

Coordinates (frames, atoms, 3) in Å; row-vector cells; time spacing fs.
All correlations use every available time origin; reported point estimates
are not uncertainty estimates. Heat transport is in canvas.md.thermal.
"""
from __future__ import annotations
import numpy as np
from scipy.fft import next_fast_len, rfft, irfft
from ._geometry import validate_trajectory, selection, pair_distances, min_image


def _acorr_complex(a):
    """Unbiased autocorrelation of complex series along axis 0, sum trailing axes."""
    v = np.asarray(a, dtype=complex)
    n = len(v)
    f = np.fft.fft(v, n=next_fast_len(2*n-1), axis=0)
    ac = np.fft.ifft(f.conj()*f, axis=0)[:n]
    return ac / np.arange(n, 0, -1).reshape((-1,) + (1,)*(v.ndim-1))


def compute_distinct_van_hove(coords, cells, group_a, group_b, lag_frame, r_max=8., n_bins=160,
                              pbc=(True,True,True)):
    """Distinct van Hove G_d(r,t), per A atom per shell, units Å^-3.

    Normalized so G_d(r,t)->rho_B for homogeneous liquid, excluding identical
    atom self-pairs for overlapping A and B selections. Reference-cell volume
    and selection choices must be specified for comparison with literature.
    """
    x,h=validate_trajectory(coords,cells)
    ia=selection(group_a,x.shape[1]); ib=selection(group_b,x.shape[1])
    if int(lag_frame)!=lag_frame or not 0 <= lag_frame < len(x) or r_max<=0 or n_bins<1:
        raise ValueError('Invalid van Hove lag or radial grid')
    edges=np.linspace(0.,r_max,int(n_bins)+1); hist=np.zeros(n_bins)
    for t in range(len(x)-lag_frame):
        # compare B(t+lag) against A(t), applying minimum image at origin cell
        _,dist=pair_distances_cross(x[t,ia],x[t+lag_frame,ib],h[t],ia,ib,pbc)
        hist+=np.histogram(dist[dist<r_max],edges)[0]
    shell=4*np.pi/3*(edges[1:]**3-edges[:-1]**3)
    return (edges[1:]+edges[:-1])/2,hist/(len(ia)*(len(x)-lag_frame)*shell)


def pair_distances_cross(a,b,cell,ids_a,ids_b,pbc):
    d=min_image(b[None,:,:]-a[:,None,:],cell,pbc)
    r=np.linalg.norm(d,axis=-1)
    r[np.asarray(ids_a)[:,None]==np.asarray(ids_b)[None,:]]=np.inf
    return d,r


def compute_intermediate_scattering(coords, selection_indices, q_vectors, max_lag=None, coherent=False,
                                    pbc=(True,True,True)):
    """Self or coherent intermediate scattering F(q,t) (complex-valued).

    Self mode uses unwrapped trajectories and averages exp(i*q·[r(t+tau)-r(t)]).
    Coherent mode uses rho(q,t)=sum_j exp(i*q·r_j(t)), correlation / N.
    q is a Cartesian reciprocal vector in Å^-1. For coherent periodic simulations,
    choose q compatible with reciprocal lattice vectors to avoid artifacts.
    """
    x=np.asarray(coords,float)
    if x.ndim!=3 or x.shape[-1]!=3 or not np.all(np.isfinite(x)) or len(x)<2:
        raise ValueError('Need finite two-or-more-frame trajectory')
    ids=selection(selection_indices,x.shape[1]); q=np.atleast_2d(np.asarray(q_vectors,float))
    if q.ndim!=2 or q.shape[1]!=3 or len(q)==0 or not np.all(np.isfinite(q)):
        raise ValueError('q_vectors must have shape (Nq,3)')
    n=len(x); max_lag=n-1 if max_lag is None else int(max_lag)
    if not 0 <= max_lag < n: raise ValueError('Invalid max_lag')
    phase=np.exp(1j*np.einsum('tad,qd->tqa',x[:,ids,:],q,optimize=True))
    if coherent:
        rho=phase.sum(axis=2)
        ac=_acorr_complex(rho)[:max_lag+1]/len(ids)
    else:
        ac=_acorr_complex(phase)[:max_lag+1].mean(axis=2)
    return np.arange(max_lag+1),ac


def compute_dynamic_structure_factor(coords, ids, q_vectors, timestep_fs, max_lag=None,
                                     coherent=False, window='hann', spectrum_grid='native'):
    """Finite-time dynamic structure factor by Fourier transform of F(q,t).

    Cyclic THz frequencies; S units are ps. Windowed estimate (not absolute
    spectrometer intensity). Full Hermitian correlation reconstructed from
    nonnegative lags so real S(q,f) can be compared to independently computed PSD.
    """
    if timestep_fs<=0: raise ValueError('timestep_fs must be positive')
    lags,F=compute_intermediate_scattering(coords,ids,q_vectors,max_lag,coherent)
    return _scattering_transform(F, timestep_fs, window, spectrum_grid)


def _scattering_transform(F, timestep_fs, window, spectrum_grid):
    """Transform a precomputed positive-lag correlation without repeating its FFT."""
    n=len(F)
    if n<2: raise ValueError('Need at least two correlation lags')
    taper=np.hanning(2*n-1)[n-1:] if window=='hann' else np.ones(n)
    if window not in ('hann','none'): raise ValueError('window must be hann or none')
    if spectrum_grid == "vaspkit":
        nfft = 1 << (2*(n-1)-1).bit_length()
        frequency = np.fft.rfftfreq(nfft,d=timestep_fs/1000)
        # Place positive and negative lags in their own circular FFT slots.
        padded = np.zeros((nfft,F.shape[1]),complex)
        padded[:n] = F*taper[:,None]
        for lag in range(1,n):
            padded[-lag] += (F[lag]*taper[lag]).conj()
        return frequency,np.fft.fft(padded,axis=0).real[:len(frequency)]*timestep_fs
    if spectrum_grid != "native":
        raise ValueError("spectrum_grid must be native or vaspkit.")
    sym=np.concatenate((F*taper[:,None],(F[1:][::-1]*taper[1:][::-1,None]).conj()),axis=0)
    ps=np.fft.fftshift(np.fft.fft(sym,axis=0).real,axes=0)*timestep_fs/1000.
    f=np.fft.fftshift(np.fft.fftfreq(2*n-1,d=timestep_fs/1000.))
    return f,ps


def compute_four_point_susceptibility(coords, ids, dt_fs, overlap_cutoff, max_lag=None):
    """Q(t)=fraction with displacement below threshold; chi4=N Var_t0[Q]."""
    x=np.asarray(coords,float); selection(ids,x.shape[1])
    if dt_fs<=0 or overlap_cutoff<=0: raise ValueError('Positive spacing and cutoff required')
    y=x[:,ids,:]; n=len(x); m=n//2 if max_lag is None else int(max_lag)
    if not 0<=m<n: raise ValueError('Invalid lag')
    q=np.zeros(m+1); chi=np.zeros(m+1)
    for lag in range(m+1):
        delta=y[lag:]-y[:n-lag] if lag else np.zeros_like(y)
        qt=(np.sum(delta*delta,axis=-1)<overlap_cutoff**2).mean(axis=1)
        q[lag]=qt.mean(); chi[lag]=len(ids)*qt.var()
    return np.arange(m+1)*dt_fs/1000.,q,chi


def compute_residence_correlation(present, max_lag=None, continuous=False):
    """Contact survival probability conditional on contact at time origin."""
    h=np.asarray(present,bool)
    if h.ndim!=2 or not h.shape[0] or h.shape[1]<2: raise ValueError('Contacts must be (pairs,frames)')
    n=h.shape[1]; m=n-1 if max_lag is None else int(max_lag)
    if not 0<=m<n: raise ValueError('Invalid lag')
    corr=np.zeros(m+1); counts=np.zeros(m+1,int)
    alive=h.copy()
    for lag in range(m+1):
        valid=h[:,:n-lag]; counts[lag]=valid.sum()
        if continuous:
            alive=alive[:,:n-lag] & h[:,lag:]
            end=alive
        else:
            end=h[:,lag:]
        if counts[lag]:
            corr[lag]=(valid & end).sum()/counts[lag]
    return corr,counts


def compute_dynamic_coordination(coords,cells,group_a,group_b,cutoff,pbc=(True,True,True)):
    x,h=validate_trajectory(coords,cells)
    ia=selection(group_a,x.shape[1]);ib=selection(group_b,x.shape[1])
    if cutoff<=0: raise ValueError('Positive cutoff required')
    out=np.zeros((len(x),len(ia)),int)
    for t in range(len(x)):
        _,r=pair_distances(x[t],h[t],ia,ib,pbc)
        out[t]=(r<cutoff).sum(axis=1)
    return out


def compute_hydrogen_bond_dynamics(coords,cells,donors,hydrogens,acceptors,
                                   distance_cutoff=3.5, angle_min_deg=150.,
                                   max_lag=None,pbc=(True,True,True),continuous=False):
    """Donor/H atom IDs are paired one-to-one; D-H···A angle at H.

    Reports fixed-triplet contact population and conditional residence correlation.
    Hydrogen bond assignment is geometric and cannot infer covalent connectivity.
    """
    x,h=validate_trajectory(coords,cells)
    d,hy = np.asarray(donors),np.asarray(hydrogens)
    for ids in (d,hy):
        if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=x.shape[1]):
            raise ValueError("Donor and H lists need valid ordered atom IDs.")
    a=selection(acceptors,x.shape[1])
    if len(d)!=len(hy) or not 0<=angle_min_deg<=180 or distance_cutoff<=0:
        raise ValueError('Donors and H must be paired, with valid geometric criteria')
    pres=np.zeros((len(d),len(a),len(x)),bool)
    for t in range(len(x)):
        da=min_image(x[t,a][None,:,:]-x[t,d][:,None,:],h[t],pbc)
        hd=min_image(x[t,d]-x[t,hy],h[t],pbc)
        ha=min_image(x[t,a][None,:,:]-x[t,hy][:,None,:],h[t],pbc)
        denom=np.linalg.norm(hd,axis=1)[:,None]*np.linalg.norm(ha,axis=-1)
        cosine=np.sum(hd[:,None,:]*ha,axis=-1)/np.maximum(denom,1e-30)
        theta=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
        pres[:,:,t]=(np.linalg.norm(da,axis=-1)<distance_cutoff)&(theta>=angle_min_deg)&(denom>0)&(d[:,None]!=a)&(hy[:,None]!=a)&(d[:,None]!=hy[:,None])
    corr,orig=compute_residence_correlation(pres.reshape(-1,len(x)),max_lag,continuous)
    return {'contacts':pres,'population':pres.sum(axis=(0,1)), 'correlation':corr,'origins':orig}



def current_spectrum(coords, velocities, q_vectors, dt_fs, weights, window,
                     *, peak_fraction=None):
    """Return even longitudinal and transverse current periodograms in (Å/ps)² ps."""
    q = np.atleast_2d(np.asarray(q_vectors, float))
    if (q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all()
            or np.any(np.linalg.norm(q, axis=1) == 0)):
        raise ValueError("Choose nonzero Cartesian wavevectors in inverse Å.")
    if velocities is None or len(coords) < 4 or window not in ("hann", "none"):
        raise ValueError("Need saved velocities, four frames and window hann or none.")
    if peak_fraction is not None and (
            isinstance(peak_fraction, bool) or not 0 < peak_fraction <= 1):
        raise ValueError("Require 0 < peak_fraction <= 1.")
    n, atoms = coords.shape[:2]
    w = np.ones(atoms) if weights is None else np.asarray(weights, float)
    if w.shape != (atoms,) or not np.isfinite(w).all() or not w.any():
        raise ValueError("Expected one finite scattering weight per selected atom.")
    taper = np.hanning(n) if window == "hann" else np.ones(n)
    spacing = dt_fs/1000
    freq = np.fft.rfftfreq(n, spacing)
    result = {}
    for mode in ("longitudinal", "transverse"):
        spectra, raw = [], []
        for vector in q:
            axis = vector/np.linalg.norm(vector)
            phase = np.exp(1j*(coords @ vector))
            current = np.einsum("ta,tad,a->td", phase, velocities, w)*1000
            longitudinal = (current @ axis)[:, None]*axis
            projected = longitudinal if mode == "longitudinal" else current-longitudinal
            raw.append(np.mean(np.sum(abs(projected)**2, axis=1))/(w @ w))
            amp = np.fft.fft(projected*taper[:, None], axis=0)
            power = np.sum(abs(amp)**2, axis=1)*spacing/((w @ w)*(taper @ taper))
            positive = power[:len(freq)].copy()
            positive[1:(n+1)//2] += power[-np.arange(1, (n+1)//2)]
            spectra.append(positive)
        curves = np.asarray(spectra)
        result[mode] = dict(spectrum=curves, raw_area=np.asarray(raw),
                            windowed_area=curves.sum(axis=1)*freq[1])
        if peak_fraction is not None:
            # Require an isolated peak with at least this fraction of the
            # total power, including DC in the denominator. Ignore unresolved
            # edge bins within one main-lobe radius of DC or Nyquist.
            radius = 2 if window == "hann" else 1
            peaks = []
            for power in curves:
                points = []
                total = power.sum()
                for k in range(radius, len(power)-radius):
                    band = power[k-radius+1:k+radius]
                    fraction = float(band.sum()/total) if total else 0.
                    if (fraction >= peak_fraction and
                            power[k] > power[k-radius:k].max() and
                            power[k] > power[k+1:k+radius+1].max()):
                        points.append(dict(bin=k, frequency_thz=float(freq[k]),
                                           fraction=fraction))
                peaks.append(points)
            result[mode].update(resolved_peaks=peaks, peak_fraction=peak_fraction)
    return dict(q_inv_a=q, frequency_thz=freq, resolution_thz=freq[1],
                nyquist_thz=.5/spacing, window=window,
                weighting="unit" if weights is None else "provided", **result)


def reconstruct_molecules(coords, cells, pbc, bonds):
    """Traverse explicit zero-based bonds using nearest images in each frame."""
    graph = [[] for _ in range(coords.shape[1])]
    for a, b in bonds:
        if (type(a) is not int or type(b) is not int or a == b
                or min(a, b) < 0 or max(a, b) >= len(graph)):
            raise ValueError("Bonds need distinct zero-based atom indices.")
        graph[a].append(b)
        graph[b].append(a)
    if not any(graph):
        raise ValueError("Supply the molecular bond topology.")
    xyz = coords.copy()
    seen, groups = set(), []
    for root in range(len(graph)):
        if root in seen:
            continue
        seen.add(root)
        group = [root]
        for a in group:
            for b in graph[a]:
                delta = np.array([min_image(x[b]-x[a], h, pbc)
                                  for x, h in zip(coords, cells)])
                candidate = xyz[:, a] + delta
                if b in seen:
                    if not np.allclose(candidate, xyz[:, b], atol=1e-7, rtol=0):
                        raise ValueError("Bond cycle winds around a cell or is ambiguous.")
                else:
                    xyz[:, b] = candidate
                    seen.add(b)
                    group.append(b)
        groups.append(group)
    return dict(coordinates_a=xyz, molecules=groups)


def four_point_structure(coords, cell, pbc, q, edges, lags, cutoff, axes, windows, dt_fs):
    """Connected overlap structure factor and pair-conditioned spatial average.

    Subtract the selection mean across atoms and origins at each lag.
    The q=0 value is then N Var(Q), including the self term.
    """
    m, n, _ = coords.shape
    edges, lags, axes = np.asarray(edges, float), np.asarray(lags), tuple(axes)
    if (not n or not axes or len(set(axes)) != len(axes) or not set(axes) <= {0, 1, 2}
            or q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all()
            or edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or min(edges) < 0 or not np.isfinite(cutoff)
            or cutoff <= 0 or lags.ndim != 1 or not len(lags) or lags.dtype.kind not in "iu"
            or min(lags) < 0 or max(lags) >= m or np.any(lags[1:] <= lags[:-1])):
        raise ValueError("Supply q vectors, radial bins, distinct axes, positive cutoff and sorted lags.")
    waves = q @ cell[np.asarray(pbc, bool)].T/(2*np.pi)
    if not np.allclose(waves, np.rint(waves), rtol=0, atol=1e-9):
        raise ValueError("Use wavevectors commensurate with the periodic cell.")
    pairs = np.triu_indices(n, k=1)
    g4 = np.zeros((len(lags), len(edges)-1))
    counts = np.zeros_like(g4, dtype=int)
    s4 = np.zeros((len(lags), len(q)))
    chi, means = np.zeros(len(lags)), np.zeros(len(lags))
    norms = np.linalg.norm(q, axis=1)
    fits = []
    for i, lag in enumerate(lags):
        origins = coords[:m-lag]
        overlap = np.linalg.norm((coords[lag:]-origins)[:,:,axes], axis=2) < cutoff
        means[i] = overlap.mean()
        chi[i] = n*overlap.mean(1).var()
        for xyz, fluctuation in zip(origins, overlap-means[i]):
            s4[i] += abs(fluctuation @ np.exp(1j*xyz @ q.T))**2
            r = np.linalg.norm(min_image(xyz[pairs[1]]-xyz[pairs[0]], cell, pbc), axis=1)
            weights = fluctuation[pairs[0]]*fluctuation[pairs[1]]
            g4[i] += np.histogram(r, edges, weights=weights)[0]
            counts[i] += np.histogram(r, edges)[0]
        s4[i] /= n*len(origins)
        fits.append([])
        for lo, hi in windows:
            if not 0 <= lo < hi or not np.isfinite(hi):
                raise ValueError("Each low-q window needs finite increasing nonnegative bounds.")
            mask = (norms >= lo) & (norms <= hi) & (norms > 0)
            shells, ids = np.unique(np.round(norms[mask], 12), return_inverse=True)
            spectrum = np.array([s4[i,mask][ids == j].mean() for j in range(len(shells))])
            xi = None
            if len(origins) > 1 and len(shells) >= 3 and np.all(spectrum > 0):
                slope, intercept = np.polyfit(shells**2, 1/spectrum, 1)
                if min(slope, intercept) > 0:
                    xi = float(np.sqrt(slope/intercept))
            fits[-1].append(dict(q_range_inv_a=[lo, hi], shells=len(shells), xi_a=xi))
    g4 = np.divide(g4, counts, where=counts > 0, out=np.full_like(g4, np.nan))
    return dict(origins=m-lags, time_ps=lags*dt_fs/1000., q_inv_a=q, s4=s4,
                chi4=chi, mean_overlap=means, radial_edges_a=edges, pair_counts=counts,
                g4=g4, low_q_fits=fits, sampled_peak_lag=int(lags[chi.argmax()]) if max(chi)>0 else None)
