"""Conditional calibration of scalar committee predictions on independent sources."""

from collections import defaultdict
from math import ceil, sqrt

import numpy as np

from canvas.io.json_files import digest_file, read_json


def _upper(hits, n):
    """Upper endpoint of the two-sided 95% Wilson interval on source failures."""
    z = 1.959963984540054
    rate = hits / n
    return (
        rate + z * z / (2 * n) + z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    ) / (1 + z * z / n)


def _score(calibration, test, coverage, minimum, limit):
    # Exchangeability is assumed between independent sources, never between
    # time steps. A source fails if any of its frames exceeds the interval.
    def maxima(rows):
        result = defaultdict(float)
        for row in rows:
            result[row["source"]] = max(result[row["source"]], row["score"])
        return result

    scores = sorted(maxima(calibration).values())
    trials = maxima(test)
    rank = ceil(coverage * (len(scores) + 1))
    report = dict(
        calibration_sources=len(scores),
        test_sources=len(trials),
        test_frames=len(test),
        quantile_rank=rank,
    )
    if not scores:
        return dict(report, status="OUT_OF_DOMAIN")
    if rank > len(scores) or len(scores) < minimum or not trials:
        return dict(report, status="INSUFFICIENT_EVIDENCE")
    threshold = scores[rank - 1]
    hits = sum(v > threshold for v in trials.values())
    bound = _upper(hits, len(trials))
    status = (
        "FAIL"
        if hits / len(trials) > limit and len(trials) >= minimum
        else (
            "INSUFFICIENT_EVIDENCE"
            if len(trials) < minimum or bound > limit
            else "PASS"
        )
    )
    return dict(
        report,
        status=status,
        multiplier=threshold,
        missed_sources=hits,
        upper_miss_rate=bound,
        source_coverage=1 - hits / len(trials),
    )


def run_drift(cell, potential, settings, folder):
    """Replay held-out predictions. All scalar values share the declared unit."""
    if settings.keys() - {
        "observations_file",
        "floor",
        "coverage",
        "minimum_sources",
        "max_miss_rate",
        "temperature_edges_k",
        "pressure_edges_gpa",
    }:
        raise ValueError("Unexpected conditional calibration setting")
    floor = settings.get("floor")
    coverage = settings.get("coverage", 0.9)
    minimum = settings.get("minimum_sources", 10)
    limit = settings.get("max_miss_rate", 0.2)

    def finite(x):
        return type(x) in (float, int) and np.isfinite(x)

    if (
        not all(map(finite, [floor, coverage, limit]))
        or floor <= 0
        or not 0 < coverage < 1
        or not 0 < limit < 1
        or type(minimum) != int
        or minimum < 1
    ):
        raise ValueError("Specify positive spread floor, sources and valid fractions")
    bins = []
    for key in ("temperature_edges_k", "pressure_edges_gpa"):
        edges = settings.get(key, [])
        if (
            not isinstance(edges, list)
            or not all(map(finite, edges))
            or edges != sorted(set(edges))
        ):
            raise ValueError("Bin edges must increase strictly")
        bins.append(edges)
    if not settings.get("observations_file"):
        raise ValueError("Supply observations_file")
    path = settings["observations_file"]
    data = read_json(path)
    if not all(
        isinstance(data.get(k), str) and data[k].strip() for k in ("unit", "observable")
    ):
        raise ValueError("Name one observable and unit per drift analysis")
    groups = defaultdict(list)
    roles = {}
    rows = []
    count = None
    for row in data["rows"]:
        fields = ("source", "material", "phase", "site")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in fields):
            raise ValueError("Specify source, material, phase and site")
        split = row["split"]
        if (
            split not in ("calibration", "test")
            or roles.setdefault(row["source"], split) != split
        ):
            raise ValueError("Keep each source in a single split")
        t, p = row["temperature_k"], row["pressure_gpa"]
        y = row["reference"]
        members = row["predictions"]
        if (
            not isinstance(members, list)
            or len(members) < 2
            or not all(map(finite, [t, p, y, *members]))
            or t < 0
            or count not in (None, len(members))
        ):
            raise ValueError("Invalid scalar predictions or conditions")
        count = len(members)
        error = float(np.mean(members)) - y
        sigma = float(np.std(members))
        # Dimensionless nonconformity. The explicit floor has observable units.
        score = abs(error) / max(sigma, floor)
        if not np.isfinite(score):
            raise ValueError("Nonfinite normalized residual")
        key = (
            row["material"],
            row["phase"],
            row["site"],
            int(np.searchsorted(bins[0], t, side="right")),
            int(np.searchsorted(bins[1], p, side="right")),
        )
        item = dict(
            source=row["source"],
            material=row["material"],
            split=split,
            error=error,
            spread=sigma,
            score=score,
            common_bias=bool(min(members) > y + floor or max(members) < y - floor),
        )
        groups[key].append(item)
        rows.append(item)
    if "test" not in roles.values():
        raise ValueError("Require a held-out evaluation")

    def assess(train, test):
        return _score(train, test, coverage, minimum, limit)

    calibration = [r for r in rows if r["split"] == "calibration"]
    tests = [r for r in rows if r["split"] == "test"]
    details = []
    for key, items in sorted(groups.items()):
        subset = [r for r in items if r["split"] == "test"]
        if not subset:
            continue
        result = assess([r for r in items if r["split"] == "calibration"], subset)
        details.append(
            dict(
                condition=list(key),
                signed_bias=float(np.mean([r["error"] for r in subset])),
                common_bias_frames=sum(r["common_bias"] for r in subset),
                **result
            )
        )
    transfer = {}
    for material in sorted({r["material"] for r in tests}):
        # Exclude entire sources containing the held-out material, even if mixed.
        held = {r["source"] for r in calibration if r["material"] == material}
        transfer[material] = assess(
            [r for r in calibration if r["source"] not in held],
            [r for r in tests if r["material"] == material],
        )
    worst = next(
        v
        for v in ("FAIL", "OUT_OF_DOMAIN", "INSUFFICIENT_EVIDENCE", "PASS")
        if any(r["status"] == v for r in details)
    )
    return dict(
        status=worst,
        unit=data["unit"],
        observable=data["observable"],
        sha256=digest_file(path),
        conditions=details,
        leave_material_out=transfer,
        rows=rows,
        settings={k: v for k, v in settings.items() if k != "observations_file"},
        overall=assess(calibration, tests),
    )
