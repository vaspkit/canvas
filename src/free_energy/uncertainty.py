"""Ordered-series diagnostics and independent block resampling by ensemble."""

import numpy as np

from canvas.free_energy.engine import _array, _sample_info, estimate


def block_statistics(series, length):
    """Estimate the standard error from complete, nonoverlapping blocks."""
    x = _array(series)
    count = len(x) // length
    means = x[: count * length].reshape(count, length).mean(axis=1)
    return dict(
        **_sample_info(x),
        mean=float(x.mean()),
        blocks=count,
        block_means=means.tolist(),
        discarded_tail=len(x) % length,
        standard_error=float(means.std(ddof=1) / np.sqrt(count))
        if count >= 2
        else None,
    )


def _draws(blocks, p):
    """Resample contiguous circular blocks, preserving paired columns within a state."""
    length = p["block_size"]
    repeats = p["bootstrap_replicates"]
    if min(map(len, blocks)) < 2 * length:
        raise ValueError("Bootstrap requires at least two blocks in every state.")
    rng = np.random.default_rng(p["sampling_seed"])
    for _ in range(repeats):
        draw = []
        for x in blocks:
            n = len(x)
            starts = rng.integers(n, size=(n + length - 1) // length)
            ids = (starts[:, None] + np.arange(length)) % n
            draw.append(x[ids.ravel()[:n]])
        yield draw


def resample(blocks, p, statistic):
    """Summarize scalar estimates for each block draw."""
    length = p["block_size"]
    repeats = p["bootstrap_replicates"]
    values = [statistic(draw) for draw in _draws(blocks, p)]
    return dict(
        block_size=length,
        bootstrap_replicates=repeats,
        standard_error_ev=float(np.std(values, ddof=1)),
        interval_95_ev=np.quantile(values, [0.025, 0.975]).tolist(),
    )


def uncertainty(p):
    """Analyze independent signed free-energy increments along a closed path."""
    series = [_array(x) for x in p["cycle_series_ev"]]
    out = dict(
        edges=[block_statistics(x, p["block_size"]) for x in series],
        closure_ev=float(sum(x.mean() for x in series)),
    )
    if p["bootstrap_replicates"]:
        out.update(resample(series, p, lambda xs: sum(x.mean() for x in xs)))
    return out


def validate_blocks(p):
    """Require reproducible integer controls."""
    for key, minimum in (
        ("sampling_seed", 0),
        ("block_size", 1),
        ("bootstrap_replicates", 0),
    ):
        if type(p[key]) is not int or p[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    if p["bootstrap_replicates"] == 1:
        raise ValueError("Use zero or at least two bootstrap replicates.")


def estimator_uncertainty(p):
    """Recompute the nonlinear estimator on each resampled dataset."""
    method = p["estimator"]
    if method == "mbar":
        series = np.split(
            _array(p["energies_ev"], 2).T,
            np.cumsum(p["sample_counts"], dtype=int)[:-1],
            axis=0,
        )
    elif method in ("ti", "frenkel_ladd"):
        series = [_array(x) for x in p["derivatives_ev"]]
    else:
        series = [_array(p["forward_ev"])]
        if method == "bar":
            series.append(_array(p["reverse_ev"]))

    def evaluate(draw):
        params = dict(p, bootstrap_replicates=0)
        if method == "mbar":
            params["energies_ev"] = np.concatenate(draw).T.tolist()
        elif method in ("ti", "frenkel_ladd"):
            params["derivatives_ev"] = [x.tolist() for x in draw]
        else:
            params["forward_ev"] = draw[0].tolist()
            if method == "bar":
                params["reverse_ev"] = draw[1].tolist()
        return estimate(params)["delta_f_ev"]

    result = resample(series, p, evaluate)
    result["block_statistics"] = [
        block_statistics(
            x if x.ndim == 1 else x[:, (i + 1) % x.shape[1]] - x[:, i], p["block_size"]
        )
        for i, x in enumerate(series)
    ]
    return result
