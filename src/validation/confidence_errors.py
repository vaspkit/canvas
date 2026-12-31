"""Conditional, source-grouped calibration for per-atom committee forces."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from canvas.active_learning.labeling import read_reference
from canvas.active_learning.reliability import calibrate_groups, positive, test_summary
from canvas.io.json_files import digest_file
from canvas.potentials.ensemble import EnsemblePotential, force_disagreement

from .domain import _key


def _labels(config, part, blocked, destination):
    path = config.get(part + "_file")
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError(f"Missing {part}_file")
    if destination.resolve() == Path(path).resolve():
        raise ValueError("Confidence output would overwrite labels")
    frames = read_reference(path, allow_missing_energy=True)
    sources = config.get(part + "_groups")
    conditions = config.get(part + "_conditions", ["all"] * len(frames))
    for values in (sources, conditions):
        if (
            not isinstance(values, list)
            or len(values) != len(frames)
            or not all(isinstance(x, str) and x.strip() for x in values)
        ):
            raise ValueError(f"Specify a source and condition for each {part} frame")
    for row in frames:
        key = _key(row.structure)
        if key in blocked:
            raise ValueError(f"Overlapping geometry in {part} set")
        blocked.add(key)
    return list(zip(frames, sources, conditions))


def _committee(ensemble, cell):
    return np.stack(
        [
            model.compute(cell.copy(), compute_forces=True, compute_stress=False)[1]
            for model in ensemble.members
        ]
    )


def _errors(ensemble, labels, limit):
    """Errors in eV/Å and residual Gram matrix across M members.

    A common-mode miss has subthreshold population spread and every
    member's error projects by at least the limit in the same direction
    (the committee mean residual). Count ordinary misses separately.
    """
    rows = []
    gram = np.zeros((len(ensemble.members),) * 2)
    for frame, (label, source, condition) in enumerate(labels):
        values = _committee(ensemble, label.structure)
        sd = force_disagreement(values)
        residual = values - label.forces
        matrix = residual.reshape(len(values), -1)
        gram += matrix @ matrix.T
        mean = residual.mean(0)
        errors = np.linalg.norm(mean, axis=1)
        alignment = np.einsum("mic,ic->mi", residual, mean).min(0)
        for i, element in enumerate(label.structure.elements):
            miss = sd[i] < limit <= errors[i]
            rows.append(
                dict(
                    frame=frame,
                    source=source,
                    condition=condition,
                    index=i,
                    element=element,
                    error=errors[i],
                    force_std=sd[i],
                    raw_miss=miss,
                    common_mode_miss=miss and alignment[i] >= limit * errors[i],
                )
            )
    # Effective residual rank = (sum lambda)^2 / sum lambda^2. Perfectly
    # collinear errors span rank one. Zero residuals carry no rank evidence.
    norm = np.sqrt(np.diag(gram))
    products = np.outer(norm, norm)
    cosine = np.divide(gram, products, out=np.zeros_like(gram), where=products > 0)
    return rows, dict(
        effective_rank=np.trace(gram) ** 2 / np.sum(gram**2) if np.any(norm) else None,
        cosine=[
            [x if p else None for x, p in zip(row, scale)]
            for row, scale in zip(cosine, products)
        ],
    )


def _arguments(rows):
    return (
        [dict(force=r["error"]) for r in rows],
        [dict(force=r["force_std"]) for r in rows],
        [r["source"] for r in rows],
    )


def _condition(cal, test, query, limit, coverage, k):
    """Estimate error from k nearest labelled sites in the same condition.

    The kNN estimate is exploratory. For exchangeable independent groups
    the simultaneous force bound uses the fixed raw spread as predictor,
    never the fitted kNN errors on the same calibration set.
    """
    if not cal:
        for row in query:
            row["force_risk"] = "unseen_condition"
        return dict(status="unseen_condition")
    result = calibrate_groups(*_arguments(cal), {"force": limit}, coverage)
    tree = cKDTree(np.array([r["features"] for r in cal]))
    errors = np.array([r["error"] for r in cal])
    effective = min(k, len(cal))
    for row in [*query, *test]:
        _, indexes = tree.query(row["features"], k=effective)
        row["error_estimate"] = np.mean(errors[indexes])
        row["force_risk"] = result["status"]
        if "correction" in result:
            bound = row["force_std"] + result["correction"] * limit
            row.update(
                error_bound=bound,
                force_risk="alert" if bound >= limit else "below_limit",
            )
    if test:
        result["test_estimate_mae"] = np.mean(
            [abs(r["error"] - r["error_estimate"]) for r in test]
        )
        if "correction" in result:
            # An unsafe correction implies an always-on alarm. Preserve
            # that status while reporting actual coverage on held-out data.
            cfg = dict(
                result,
                thresholds={
                    "risk_force_ev_a": max(0, (1 - result["correction"]) * limit)
                },
            )
            err, sd, ids = _arguments(test)
            result["test"] = test_summary(cfg, ids, err, sd)
            interval = result["test"]["coverage"]["wilson_95"]
            result["coverage_drift"] = (
                "below_target"
                if interval[1] < coverage
                else "inconclusive" if interval[0] < coverage else "supported"
            )
    return result


def assess_errors(cell, ensemble, config, atoms, blocked, destination, extractor, k, ridge=1e-6):
    """Evaluate calibration/test independently, partitioned by condition and species."""
    keys = {"coverage", "force_limit", "query_condition", "audit"}
    for part in ("calibration", "test"):
        keys.update(part + suffix for suffix in ("_file", "_groups", "_conditions"))
    if config.keys() - keys:
        raise ValueError("Unknown force confidence setting")
    if not isinstance(ensemble, EnsemblePotential):
        raise ValueError("Force confidence requires a model committee")
    limit = config.get("force_limit")
    coverage = config.get("coverage", 0.95)
    if not positive(limit) or not positive(coverage) or coverage >= 1:
        raise ValueError("Specify positive force_limit and 0 < coverage < 1")
    query = config.get("query_condition", "all")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Invalid query condition")
    blocked.add(_key(cell))
    cal = _labels(config, "calibration", blocked, destination)
    test = []
    if any(key.startswith("test_") for key in config):
        test = _labels(config, "test", blocked, destination)
        if set(config["calibration_groups"]) & set(config["test_groups"]):
            raise ValueError("Overlapping calibration and test sources")
    if "audit" in config:
        from . import holdout
        holdout.validate(config["audit"], config)
    fit, diversity = _errors(ensemble, cal, limit)
    held, independent = _errors(ensemble, test, limit)
    for atom, sd in zip(
        atoms, force_disagreement(_committee(ensemble, cell)), strict=True
    ):
        atom.update(force_std=sd, condition=query)
    vectors = extractor([r.structure for r, _, _ in [*cal, *test]] + [cell])
    partitions = defaultdict(lambda: [[], [], []])
    for part, rows in enumerate((fit, held, atoms)):
        for row in rows:
            partitions[(row["condition"], row["element"])][part].append(row)
    all_rows = fit + held + atoms
    for row, features in zip(all_rows, vectors, strict=True):
        row["features"] = features
    groups = []
    for (condition, element), data in partitions.items():
        values = _condition(*data, limit, coverage, k)
        groups.append(dict(condition=condition, element=element, **values))
    extra = {}
    if "audit" in config:
        extra["audit"] = holdout.evaluate(
            config["audit"], test, held, fit, limit, ridge
        )
    for row in all_rows:
        del row["features"]
    return dict(
        unit="eV/Angstrom",
        limit=limit,
        coverage=coverage,
        labels_sha256=digest_file(config["calibration_file"]),
        test_sha256=digest_file(config["test_file"]) if test else None,
        members=ensemble.member_identities,
        groups=groups,
        calibration_atoms=fit,
        **extra,
        test_atoms=held,
        residual_diversity=diversity,
        test_diversity=independent if test else None,
    )
