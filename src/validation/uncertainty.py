"""First-order error propagation for one scalar with documented covariance."""

from statistics import NormalDist

import numpy as np


def propagate(
    estimate, gradient, covariance, *, unit, samples, source, confidence=0.95
):
    """Propagate estimator covariance, never dividing by sample count again."""
    if (
        source not in {"fit", "statistical", "sensitivity", "model_spread"}
        or not isinstance(unit, str)
        or not unit.strip()
        or type(samples) is not int
        or samples < 1
        or not 0 < confidence < 1
        or not np.isfinite(float(estimate))
    ):
        raise ValueError(
            "Specify source, finite estimate, unit, sample count and level."
        )
    result = dict(
        estimate=float(estimate),
        unit=unit,
        samples=samples,
        source=source,
        interval=None,
        status="NOT_CHECKED",
    )
    if source in {"model_spread", "sensitivity"} or covariance is None or samples < 2:
        return dict(result, reason="No identified sampling or fit covariance.")
    grad, cov = np.asarray(gradient, float), np.asarray(covariance, float)
    if (
        grad.ndim != 1
        or not grad.size
        or cov.shape != (grad.size, grad.size)
        or not np.isfinite(grad).all()
        or not np.isfinite(cov).all()
        or not np.array_equal(cov, cov.T)
    ):
        raise ValueError("Expected finite gradient and symmetric estimator covariance.")
    if np.linalg.eigvalsh(cov).min() < 0:
        raise ValueError("Covariance must be positive semidefinite.")
    sigma = float(np.sqrt(grad @ cov @ grad))
    radius = NormalDist().inv_cdf(0.5 + confidence / 2) * sigma
    if not np.isfinite(radius):
        raise ValueError("Nonfinite propagated uncertainty.")
    return dict(
        result,
        status="ESTIMATED",
        standard_error=sigma,
        confidence=confidence,
        interval=[float(estimate) - radius, float(estimate) + radius],
        assumption="Local linearization and normal estimator errors. "
        "Covariance must include correlations.",
    )
