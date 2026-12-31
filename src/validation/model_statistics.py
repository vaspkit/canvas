"""Property-level committee spread and independent grouped holdout checks."""

import numpy as np
from scipy.stats import binomtest


def property_spread(
    values, member_ids, unit, *, sampling_se=None, size_shift=None, numerical_error=None
):
    """Reduce complete member predictions. Preserve axes and error sources.

    Values have shape (models, ...), e.g. a matched frequency branch,
    ordered stiffness tensor, path barrier or fixed-window conductivity.
    Use the population spread, not the standard error of correlated models.
    """
    x = np.asarray(values, float)
    if (
        x.ndim < 1
        or len(x) < 2
        or not x.size
        or not np.isfinite(x).all()
        or len(member_ids) != len(x)
        or len(set(member_ids)) != len(x)
        or not all(isinstance(s, str) and s for s in member_ids)
        or not isinstance(unit, str)
        or not unit.strip()
    ):
        raise ValueError("Supply aligned finite predictions from distinct models")
    result = dict(
        mean=x.mean(0),
        model_std=x.std(0),
        unit=unit,
        member_ids=member_ids,
        minimum=x.min(0),
        maximum=x.max(0),
    )
    for name, data in (
        ("sampling_se", sampling_se),
        ("size_shift", size_shift),
        ("numerical_error", numerical_error),
    ):
        if data is not None:
            a = np.asarray(data, float)
            if (
                a.shape != x.shape[1:]
                or not np.isfinite(a).all()
                or (name != "size_shift" and np.any(a < 0))
            ):
                raise ValueError(f"Invalid {name} or shape")
        result[name] = data
    return result


def holdout_risk(
    records, training_sources, error_limit, spread_limit, unit, interval_factor=2.0
):
    """Score one independent observation per source, with fixed cutoffs.

    Group by material and phase. The source must identify an independent
    trajectory or structure family, never an individual correlated frame.
    Intervals use a predeclared multiple of population standard deviation.
    Their empirical coverage is measured, never assumed to be Gaussian.
    """
    if (
        not records
        or not isinstance(unit, str)
        or not unit.strip()
        or not all(0 < v < np.inf for v in (error_limit, spread_limit, interval_factor))
    ):
        raise ValueError("Supply records, units and finite positive thresholds")
    seen = set(training_sources)
    groups = {}
    members = None
    for row in records:
        source = row["source"]
        key = row["material"], row["phase"]
        if (
            not all(isinstance(v, str) and v for v in (*key, source))
            or source in seen
            or row["unit"] != unit
        ):
            raise ValueError("Repeated source, training overlap or unmatched units")
        seen.add(source)
        pred = row["predictions"]
        if members is None:
            members = sorted(pred)
        if sorted(pred) != members or len(members) < 2:
            raise ValueError("Use a fixed committee of two or more models")
        delta = np.asarray([pred[m] for m in members], float) - row["reference"]
        if delta.ndim != 1 or not np.isfinite(delta).all():
            raise ValueError("Expected a single finite scalar per member")
        groups.setdefault(key, []).append((source, delta))
    results = []
    for (material, phase), entries in groups.items():
        sources, delta = zip(*entries)
        error, spread = np.mean(delta, axis=1), np.std(delta, axis=1)
        bad, alarm = abs(error) > error_limit, spread >= spread_limit
        covered = abs(error) <= interval_factor * spread
        ci = binomtest(int(covered.sum()), len(entries)).proportion_ci()
        results.append(
            dict(
                material=material,
                phase=phase,
                sources=list(sources),
                count=len(entries),
                mean_bias=error.mean(),
                errors=error,
                spread=spread,
                coverage=covered.mean(),
                coverage_95=[ci.low, ci.high],
                false_positive=int((alarm & ~bad).sum()),
                false_negative=int((bad & ~alarm).sum()),
                false_negative_rate=(~alarm[bad]).mean() if bad.any() else None,
                false_positive_rate=alarm[~bad].mean() if (~bad).any() else None,
                shared_bias_count=int(
                    np.sum(
                        (np.min(delta, axis=1) > error_limit)
                        | (np.max(delta, axis=1) < -error_limit)
                    )
                ),
            )
        )
    return dict(
        groups=results,
        unit=unit,
        member_ids=members,
        interval_factor=interval_factor,
        error_limit=error_limit,
        spread_limit=spread_limit,
    )
