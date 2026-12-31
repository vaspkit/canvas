"""Discrete lower convex envelope for sampled binary free energies."""

import numpy as np


def tie_lines(composition, free_energy):
    """Return brackets, not interpolated phase boundaries, for a sampled grid."""
    x, f = np.asarray(composition, float), np.asarray(free_energy, float)
    if (x.ndim != 1 or len(x) < 3 or x.shape != f.shape or not np.isfinite([x, f]).all()
            or np.any(np.diff(x) <= 0) or x[0] != 0 or x[-1] != 1):
        raise ValueError("Require increasing full 0..1 grid and finite energies")
    hull = []
    for k in range(len(x)):
        while len(hull) >= 2:
            i, j = hull[-2:]
            if (f[j]-f[i])*(x[k]-x[j]) <= (f[k]-f[j])*(x[j]-x[i]):
                break
            hull.pop()
        hull.append(k)
    return [(x[i], x[j], (f[j]-f[i])/(x[j]-x[i]))
            for i, j in zip(hull, hull[1:]) if j > i+1]


def phase_intervals(composition, replica_curves, *, seed, replicates=1000):
    """Bootstrap whole free-energy curves on one composition grid.

    Each row is an independent curve in eV/site with the same reference.
    Never match tie lines across draws with different phase counts.
    """
    f = np.asarray(replica_curves, float)
    if (f.ndim != 2 or len(f) < 4 or not np.isfinite(f).all()
            or type(replicates) is not int or replicates < 2 or seed is None):
        raise ValueError("Require four independent curves, seed and bootstrap count")
    base = tie_lines(composition, f.mean(0))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        choice = rng.integers(len(f), size=len(f))
        lines = tie_lines(composition, f[choice].mean(0))
        if len(lines) == len(base) and all(
                max(a[0], b[0]) < min(a[1], b[1]) for a, b in zip(base, lines)):
            draws.append(lines)
    matched = len(draws)
    stable = matched == replicates
    return dict(lines=base, matched=matched, replicates=replicates,
                status="resolved" if stable else "unstable_topology",
                interval_95=(np.quantile(draws, [.025, .975], axis=0)
                             if stable and base else None))
