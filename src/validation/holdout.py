"""Evaluate site alarms on independent sources without refitting on test labels."""

from collections import defaultdict

import numpy as np

from canvas.active_learning.calibration import _bin_summary
from canvas.md.neighborlist import neighbor_list


def validate(audit, config):
    """Keep repeated snapshots from one run in a single partition."""
    if not isinstance(audit, dict) or audit.keys() - {
        "training_sources",
        "bank_sources",
        "max_miss",
        "max_false_alarm",
        "minimum_sources",
        "coordination_cutoff",
        "distance_limit",
    }:
        raise ValueError("Invalid source audit")
    for name in ("training_sources", "bank_sources"):
        values = audit.get(name)
        if not isinstance(values, list) or not all(
            isinstance(src, str) and src.strip() for src in values
        ):
            raise ValueError("Declare training and descriptor bank sources")
    excluded = set(audit["training_sources"] + audit["bank_sources"])
    if not audit["bank_sources"] or not audit["training_sources"]:
        raise ValueError("Provide source identities for the training and bank sets")
    if not config.get("test_groups") or excluded.intersection(
        config["calibration_groups"] + config["test_groups"]
    ):
        raise ValueError("Need disjoint labelled calibration and test sources")
    for key in ("max_miss", "max_false_alarm"):
        if type(audit.get(key)) not in (int, float) or not 0 <= audit[key] <= 1:
            raise ValueError("Provide alarm rate targets in [0,1]")
    for key in ("distance_limit", "coordination_cutoff"):
        if type(audit.get(key)) not in (int, float) or not 0 < audit[key] < np.inf:
            raise ValueError("Require positive distance and coordination cutoffs")
    n = audit.get("minimum_sources")
    if type(n) != int or n < 1:
        raise ValueError("Require a positive minimum_sources")


def _rates(rows, audit, limit, field):
    """Count each source once per event. An unrelated alarm cannot mask a miss."""
    out = {}
    passed = True
    for key, unsafe in (("miss", True), ("false_alarm", False)):
        eligible = set()
        failures = set()
        for row in rows:
            if bool(row["error"] >= limit) == unsafe:
                eligible.add(row["source"])
                if bool(row[field]) != unsafe:
                    failures.add(row["source"])
        result = _bin_summary(len(eligible), len(failures), audit["minimum_sources"])
        result["target"] = audit["max_" + key]
        result["accepted"] = bool(
            result["sufficient"] and result["wilson_95"][1] <= result["target"]
        )
        passed &= result["accepted"]
        out[key] = result
    return dict(**out, accepted=passed)


def evaluate(audit, labels, held, fit, limit, ridge):
    """Compare raw, distance-only and combined alarms in the same site population.

    Distance is dimensionless in the fitted descriptor metric. Conditions
    encode strata such as phase, temperature and pressure chosen before fitting.
    Fit only on calibration sites. Unseen conditions cannot pass the gate.
    """
    from .confidence import _distances

    cn = []
    for label, _, _ in labels:
        cell = label.structure
        indices = neighbor_list("i", cell, audit["coordination_cutoff"])
        cn.extend(np.bincount(np.asarray(indices, int).ravel(), minlength=len(cell)))
    partitions = defaultdict(list)
    for row, coordination in zip(held, cn, strict=True):
        row.update(coordination=int(coordination), raw=bool(row["force_std"] >= limit))
        partitions[(row["element"], row["condition"])].append(row)
    strata = defaultdict(list)
    for (element, condition), rows in partitions.items():
        ref = [
            r["features"]
            for r in fit
            if r["element"] == element and r["condition"] == condition
        ]
        distances = (
            _distances(
                np.array(ref), np.array([r["features"] for r in rows]), 1, ridge
            )["mahalanobis"]
            if ref
            else [None] * len(rows)
        )
        for row, distance in zip(rows, distances):
            outside = distance is None or distance >= audit["distance_limit"]
            row.update(
                holdout_distance=distance,
                outside=bool(outside),
                combined=bool(outside or row.get("force_risk") != "below_limit"),
            )
            strata[(element, condition, row["coordination"])].append(row)

    def score(rows):
        result = {
            key: _rates(rows, audit, limit, key)
            for key in ("raw", "outside", "combined")
        }
        result["unresolved"] = sum("error_bound" not in r for r in rows)
        result["common_mode_misses"] = sum(bool(r["common_mode_miss"]) for r in rows)
        result["accepted"] = bool(
            rows and not result["unresolved"] and result["combined"]["accepted"]
        )
        return result

    groups = [
        dict(element=e, condition=c, coordination=n, **score(rows))
        for (e, c, n), rows in strata.items()
    ]
    overall = score(held)
    return dict(
        settings=audit,
        groups=groups,
        overall=overall,
        accepted=overall["accepted"] and all(g["accepted"] for g in groups),
        scope="95% Wilson upper bounds, independent source assumption",
    )
