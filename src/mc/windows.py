"""Wang–Landau windows and thermodynamics on a common discrete energy grid."""

import numpy as np
from scipy.special import logsumexp

from canvas.constants import KB_EV_PER_KELVIN


def stitch(windows, total_states=None):
    """Fit window offsets jointly using shared bins with inverse variance weights.

    Each mapping uses aligned integer bin indices and (log DOS, variance)
    entries. Only include sampled bins. Window replicas must be independent.
    """
    if not windows or any(len(w) < 2 for w in windows):
        raise ValueError("Need at least two sampled bins in each window")
    bins = sorted(set().union(*windows))
    n = len(windows)
    rows, values = [], []
    index = {b: i for i, b in enumerate(bins)}
    for i, window in enumerate(windows):
        for j, (value, variance) in window.items():
            if variance <= 0 or not np.isfinite([value, variance]).all():
                raise ValueError("Need finite log DOS and positive variances")
            row = np.zeros(len(bins)+n-1)
            row[index[j]] = 1
            if i:
                row[len(bins)+i-1] = -1
            rows.append(row/np.sqrt(variance))
            values.append(value/np.sqrt(variance))
    mat = np.asarray(rows)
    fit, _, rank, _ = np.linalg.lstsq(mat, values, rcond=None)
    if rank != mat.shape[1]:
        raise ValueError("Disconnected window overlaps")
    g = fit[:len(bins)].copy()
    if total_states is not None:
        if not np.isfinite(total_states) or total_states <= 0:
            raise ValueError("Invalid total state count")
        g += np.log(total_states)-logsumexp(g)
    return dict(bins=bins, log_dos=g, absolute=total_states is not None,
                offsets=np.r_[0., fit[len(bins):]], residual=mat@fit-values,
                fit_covariance=np.linalg.inv(mat.T@mat))


def thermal(energies, log_dos, temperatures, *, absolute=False):
    """Heat capacity from the centered energy moment, in eV/K."""
    e, g, t = map(lambda x: np.asarray(x, float), (energies, log_dos, temperatures))
    if (e.ndim != 1 or not e.size or g.shape != e.shape or t.ndim != 1
            or not np.isfinite(np.r_[e, g, t]).all() or np.any(t <= 0)):
        raise ValueError("Require finite DOS and positive temperatures")
    kt = KB_EV_PER_KELVIN*t
    z = g-(e-e.min())/kt[:, None]
    norm = logsumexp(z, axis=1)
    prob = np.exp(z-norm[:, None])
    u = prob@e
    cv = (prob*(e-u[:, None])**2).sum(1)/(kt*t)
    f = e.min()-kt*norm
    return dict(energy_ev=u, cv_ev_k=cv, free_energy_ev=f if absolute else None,
                entropy_ev_k=(u-f)/t if absolute else None)


def sample_windows(starts, potential, settings, supports, *, resume=False):
    """Sample contiguous, aligned windows with declared accessible bins.

    Each starting configuration must be inside its own window. Return raw
    windows for independent repeats before estimating variances for stitch().
    """
    from dataclasses import replace

    from .checkpoint import Journal
    from .schema import resolve_mc_params
    from .wang_landau import WangLandauEngine

    p = resolve_mc_params(settings)
    lo, hi = p.wl_energy_bounds
    width = (hi-lo)/p.wl_bins
    if not starts or len(starts) != len(supports) or p.random_seed is None:
        raise ValueError("Provide one starting cell per window and a master seed")
    output = []
    for i, (s, support) in enumerate(zip(starts, supports)):
        bins = np.asarray(support)
        if (bins.ndim != 1 or bins.size < 2 or not np.issubdtype(bins.dtype, np.integer)
                or np.any(np.diff(bins) != 1) or bins[0] < 0 or bins[-1] >= p.wl_bins):
            raise ValueError("Expected contiguous accessible global bin IDs")
        a, b = lo+bins[0]*width, lo+(bins[-1]+1)*width
        params = replace(p, output_prefix=f"{p.output_prefix}_window_{i}",
                         random_seed=p.random_seed+i)
        solver = WangLandauEngine(s, potential, params=dict(
            energy_min=a, energy_max=b, bin_width=width, seed=params.random_seed,
            flatness_criterion=p.wl_flatness, f_final=p.wl_f_final,
            max_steps=p.total_steps, log_interval=p.print_interval,
        ))
        if not a <= solver.current_energy < b:
            raise ValueError("Initial energy outside strict WL window")
        solver.num_bins = len(bins)
        solver.bin_centers = lo+(bins+.5)*width
        solver.log_dos = np.zeros(len(bins))
        solver.histogram = np.zeros(len(bins))
        solver._strict_window = True
        solver._journal = Journal([s], potential, params, resume,
                                  ["wl-window-v1", bins.tolist()])
        output.append(solver.run())
    return output


def combine_repeats(runs, supports, energies, temperatures, total_states=None):
    """Estimate window offsets from independently repeated complete WL runs.

    Each run contains one converged result per window. Remove each arbitrary
    log-DOS constant before estimating the variance of its replicate mean.
    Jackknife entire repeats to keep within-window correlations in Cv.
    """
    if len(runs) < 4 or not supports or any(len(r) != len(supports) for r in runs):
        raise ValueError("Need four complete independent window sets")
    if any(not w.converged for r in runs for w in r):
        raise ValueError("Unconverged Wang-Landau run")
    tables = []
    for j, support in enumerate(supports):
        y = np.asarray([r[j].log_dos for r in runs], float)
        if y.shape != (len(runs), len(support)):
            raise ValueError("Inconsistent log DOS bin counts")
        tables.append(y-y.mean(axis=1, keepdims=True))

    def solve(ids):
        windows = []
        for bins, table in zip(supports, tables):
            sample = table[ids]
            means = sample.mean(axis=0)
            var = sample.var(axis=0, ddof=1)/len(ids)
            windows.append(dict(zip(bins, zip(means, var))))
        fit = stitch(windows, total_states=total_states)
        temp = thermal(np.asarray(energies)[fit["bins"]], fit["log_dos"],
                       temperatures, absolute=fit["absolute"])
        return fit, temp

    indices = np.arange(len(runs))
    fit, temp = solve(indices)
    omitted = [solve(indices[indices != k])[1]["cv_ev_k"] for k in indices]
    return dict(fit=fit, thermal=temp,
                cv_se_ev_k=np.std(omitted, axis=0)*np.sqrt(len(indices)-1))
