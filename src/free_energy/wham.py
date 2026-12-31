"""Binned WHAM with center-evaluated bias and actual bin volumes."""

import numpy as np
from scipy.special import logsumexp

from canvas.md.collective import displacement

from .surface import axes_for, grid_result


def wham(p, kt):
    """Recover probability masses on a connected, one- or two-dimensional grid."""
    periodic = p["periodic_axes"] or [False]
    if len(periodic) not in (1, 2) or not all(type(v) is bool for v in periodic):
        raise ValueError("Supply one or two boolean periodic_axes")
    axes = axes_for(p["bin_edges"], periodic)
    centers = [(a[:-1]+a[1:])/2 for a in axes]
    grid = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)
    volume = np.prod(np.meshgrid(*map(np.diff, axes), indexing="ij"), axis=0)
    measure = p.get("wham_measure", "coordinate")
    if measure != "coordinate":
        # Divide probability masses by exact shell volumes or solid angles.
        # Constant factors cancel when shifting the sampled minimum to zero.
        if len(axes) != 1 or periodic[0] or axes[0][0] < 0:
            raise ValueError("Require a nonnegative, nonperiodic scalar coordinate")
        if measure == "angle":
            if axes[0][-1] > np.pi:
                raise ValueError("Polar angles must be in [0, pi] radians")
            volume = 2*np.sin(centers[0])*np.sin(np.diff(axes[0])/2)
        else:
            dim = 2 if measure == "radial_2d" else 3
            volume = np.diff(axes[0]**dim)/dim
    counts, biases = [], []
    for w in p["windows"]:
        spring = np.atleast_1d(np.asarray(w["stiffness"], float))
        center = np.atleast_1d(np.asarray(w["center"], float))
        samples = np.array(w["samples"], float)
        if samples.ndim == 1 and len(axes) == 1:
            samples = samples[:, None]
        if (samples.ndim != 2 or samples.shape[1] != len(axes) or not len(samples)
                or spring.shape != (len(axes),) or spring.shape != center.shape
                or not np.isfinite(spring).all() or np.any(spring <= 0)
                or not np.isfinite(samples).all() or not np.isfinite(center).all()):
            raise ValueError("Invalid WHAM samples, centers or spring constants")
        for j, wrap in enumerate(periodic):
            if wrap:
                left = axes[j][0]
                samples[:, j] = (samples[:, j]-left) % (2*np.pi) + left
        hist = np.histogramdd(samples, bins=axes)[0]
        if hist.sum() != len(samples):
            raise ValueError("Outside WHAM grid")
        counts.append(hist.ravel())
        dr = displacement(grid, center, periodic)
        biases.append((.5 * dr**2 @ spring / kt).ravel())
    hist = np.array(counts)
    overlap = (hist > 0).astype(int) @ (hist > 0).astype(int).T
    from scipy.sparse.csgraph import connected_components

    if connected_components(overlap, directed=False)[0] != 1:
        raise ValueError("WHAM windows lack shared occupied bins")
    # log P_j = log sum_i H_ij - log sum_i N_i exp(f_i - U_ij/kT).
    n = hist.sum(axis=1)
    support = hist.sum(axis=0) > 0
    logh = np.log(hist.sum(axis=0)[support])
    u = np.array(biases)[:, support]
    f = np.zeros(len(hist))
    for iteration in range(1, 10001):
        logp = logh - logsumexp((np.log(n)+f)[:, None]-u, axis=0)
        logp -= logsumexp(logp)
        updated = -logsumexp(logp-u, axis=1)
        if np.max(abs(updated-f)) < 1e-11:
            break
        f = updated
    else:
        raise RuntimeError("WHAM fixed point did not converge")
    pmf = np.full(volume.size, np.inf)
    pmf[support] = -kt*(logp-np.log(volume.ravel()[support]))
    result = grid_result(pmf.reshape(volume.shape), axes, periodic)
    result.update(iterations=iteration, shared_bins=overlap.tolist(),
                  window_counts=hist.astype(int).tolist(),
                  measure=measure, residual=float(np.max(abs(updated-f))),
                  state_offsets_ev=(kt*updated).tolist())
    return result


def bootstrap_profile(p, kt, data):
    """Compare each draw to the same reference bin, in eV.

    Incomplete coverage invalidates the affected bin's interval. A disconnected
    draw invalidates the entire uncertainty estimate, never silently discarded.
    """
    from .uncertainty import _draws

    pmf = np.asarray(data["pmf_ev"], float)
    ref = np.unravel_index(np.nanargmin(pmf), pmf.shape)
    windows = p["windows"]
    samples = [np.asarray(w["samples"]) for w in windows]
    curves = []
    for draw in _draws(samples, p):
        chosen = [dict(w, samples=x) for w, x in zip(windows, draw)]
        profile = np.asarray(wham(dict(p, windows=chosen), kt)["pmf_ev"], float)
        if not np.isfinite(profile[ref]):
            raise ValueError("WHAM bootstrap lost the reference bin")
        curves.append(profile-profile[ref])
    err = np.std(curves, axis=0, ddof=1)
    ci = np.quantile(curves, [.025, .975], axis=0)
    return dict(reference_bin=np.asarray(ref).tolist(),
                block_size=p["block_size"], bootstrap_replicates=len(curves),
                support_count=np.isfinite(curves).sum(axis=0).tolist(),
                standard_error_ev=np.where(np.isfinite(err), err, None).tolist(),
                interval_95_ev=np.where(np.isfinite(ci), ci, None).tolist())
