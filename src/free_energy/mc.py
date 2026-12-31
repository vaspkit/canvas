"""Integrate reversible equilibrium data and reweight a common sample space."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import logsumexp


def integrate_path(grid, derivative, reference):
    """F(x)=F(x0)+integral <dU/dx> dx; use -<N> for grand potential vs mu."""
    x, y = np.asarray(grid, float), np.asarray(derivative, float)
    if (x.ndim != 1 or x.size < 2 or x.shape != y.shape
            or not np.isfinite([x, y]).all() or not np.all(np.diff(x) > 0)
            or reference is None or not np.isfinite(reference)):
        raise ValueError("Need ordered path, finite derivatives and reference")
    return reference+cumulative_trapezoid(y, x, initial=0.)


def reweight(source, target, values):
    """Reduced potentials in kT units. ESS measures weight degeneracy only."""
    a, b, x = map(np.asarray, (source, target, values))
    if (not a.size or a.ndim != 1 or b.shape != a.shape or len(x) != len(a)
            or not np.isfinite([a, b]).all() or not np.isfinite(x).all()):
        raise ValueError("Use the same finite configurations at both states")
    log_sum = logsumexp(a-b)
    weights = np.exp(a-b-log_sum)
    return dict(mean=weights@x, weights=weights, effective_count=1/(weights@weights),
                delta_f=np.log(len(a))-log_sum)


def multistate(reduced, counts, *, tolerance=1.e-12, max_iterations=10000):
    """Solve MBAR for K sampled states and N pooled samples, u.shape=(K,N).

    f is dimensionless, with f[0]=0. Reject disconnected sampling even
    when the iteration is stationary at an arbitrary relative offset.
    """
    u = np.asarray(reduced, float)
    n = np.asarray(counts)
    if (n.ndim != 1 or not n.size or not np.issubdtype(n.dtype, np.integer)
            or np.any(n <= 0) or u.shape != (n.size, n.sum())
            or not np.isfinite(u).all() or not 0 < tolerance < 1):
        raise ValueError("Require finite reduced potentials and positive state counts")
    f = np.zeros(len(n))
    for _ in range(max_iterations):
        denom = logsumexp((np.log(n)+f)[:, None]-u, axis=0)
        updated = -logsumexp(-u-denom, axis=1)
        updated -= updated[0]
        residual = np.max(abs(updated-f))
        f = updated
        if residual <= tolerance:
            break
    else:
        raise RuntimeError("MBAR did not converge")
    denom = logsumexp((np.log(n)+f)[:, None]-u, axis=0)
    weights = np.exp(f[:, None]-u-denom)
    overlap = (weights@weights.T)*n
    reachable = np.eye(len(n), dtype=bool) | (overlap > tolerance)
    for j in range(len(n)):
        reachable |= reachable[:, j, None] & reachable[None, j, :]
    if not reachable.all():
        raise ValueError("Disconnected sampling, no relative free energies")
    return dict(f=f, overlap=overlap, weights=weights,
                effective_count=1/np.sum(weights**2, axis=1), residual=residual)


def path_uncertainty(grid, chains, reference, *, block_size, replicates, seed):
    """Propagate sampling errors over independent windows at a fixed reference.

    Each time series estimates dF/dx in eV per grid unit. Circular block
    bootstrap preserves local autocorrelation. The same window contributes
    to both adjacent trapezoids. No quadrature or reference error is included.
    """
    from .uncertainty import _draws, validate_blocks

    controls = dict(sampling_seed=seed, bootstrap_replicates=replicates,
                    block_size=block_size)
    validate_blocks(controls)
    series = [np.asarray(c, float) for c in chains]
    if (replicates < 2 or any(c.ndim != 1 or not c.size for c in series)):
        raise ValueError("Require independent window series and at least two draws")

    def estimate(draw):
        return integrate_path(grid, [c.mean() for c in draw], reference)

    curve = estimate(series)
    draws = np.asarray([estimate(draw) for draw in _draws(series, controls)])
    return dict(free_energy_ev=curve, standard_error_ev=draws.std(0, ddof=1),
                interval_95_ev=np.quantile(draws, [.025, .975], axis=0),
                covariance_ev2=np.cov(draws.T))
