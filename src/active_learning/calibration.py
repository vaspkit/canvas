"""Measure the empirical relation between committee spread and force error."""

from bisect import bisect_right
import math
from pathlib import Path

from canvas.io.checkpoint import atomic_dump_json
from canvas.workflow.artifacts import digest_file

from .committee import read_accepted_committee
from .feedback import _check_thresholds, _force_scores
from .labeling import _geometry_key, read_reference, verify_dataset


def _bin_summary(count, failures, minimum):
    """Report a two-sided 95% Wilson binomial interval for independent frames."""
    if not count:
        return {"count": 0, "exceedances": 0, "rate": None, "wilson_95": None, "sufficient": False}
    rate = failures / count
    z = 1.959963984540054
    denom = 1 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denom
    half = z * math.sqrt((rate * (1 - rate) + z**2 / (4 * count)) / count) / denom
    return {"count": count, "exceedances": failures, "rate": rate,
            "wilson_95": [max(0.0, center - half), min(1.0, center + half)],
            "sufficient": count >= minimum}


def _recommend_lower_threshold(bin_edges, counts, failures, minimum, max_risk):
    """Test nested low-disagreement groups with simultaneous 95% upper bounds."""
    from scipy.stats import beta

    # Fixed edges are tested on the same data. Bonferroni does not require the
    # groups to be independent. Each binomial bound assumes independent frames.
    tail = 0.05 / len(bin_edges)
    candidates = []
    count = exceedances = 0
    for edge, increment, hits in zip(bin_edges, counts, failures):
        count += increment
        exceedances += hits
        upper = None
        if count:
            upper = (1.0 if exceedances == count else
                     float(beta.isf(tail, exceedances + 1, count - exceedances)))
        candidates.append({
            "lower_threshold_ev_per_angstrom": edge,
            "count": count,
            "exceedances": exceedances,
            "upper_risk_bound": upper,
            "eligible": count >= minimum and upper is not None and upper <= max_risk,
        })
    chosen = next((row for row in reversed(candidates) if row["eligible"]), None)
    reason = "supported" if chosen else (
        "risk_bound_exceeds_target" if count >= minimum else "insufficient_samples"
    )
    return {
        "max_low_disagreement_risk": max_risk,
        "confidence": 0.95,
        "method": "one_sided_clopper_pearson_bonferroni",
        "lower_threshold_ev_per_angstrom": chosen["lower_threshold_ev_per_angstrom"] if chosen else None,
        "status": reason,
        "candidates": candidates,
    }


def property_calibration(models, refs, metadata, limits, minimum, scores):
    """Report low-spread misses by domain in physical, property-specific units."""
    from collections import Counter, defaultdict

    import numpy as np

    units = {"forces": "eV/Angstrom", "energy_difference": "eV/atom",
             "stress": "eV/Angstrom^3"}
    groups = defaultdict(list)
    pairs = defaultdict(list)

    def add(prop, domain, indices, spread, error):
        if not np.isfinite([spread, error]).all():
            raise ValueError(f"Invalid {prop} calibration statistics")
        low, high = limits[prop]
        groups[prop, domain].append(dict(frames=indices, spread=float(spread),
                                         error=float(error), low=bool(spread < low),
                                         high=bool(error >= high)))

    for index, (ref, info, force) in enumerate(zip(refs, metadata, scores)):
        domain = info.get("domain", "unknown")
        if domain not in ("in_domain", "out_of_domain", "unknown"):
            raise ValueError("Use in_domain, out_of_domain or unknown")
        add("forces", domain, [index], force["disagreement_ev_per_angstrom"],
            force["force_rmse_ev_per_angstrom"])
        stress = "stress" in limits and ref.stress is not None
        pair = info.get("energy_pair") if "energy_difference" in limits else None
        if pair is not None and ref.energy is None:
            raise ValueError("An energy pair requires both reference energies")
        if not stress and pair is None:
            continue
        predictions = [model.compute(ref.structure.copy(), compute_forces=False,
                                     compute_stress=stress) for model in models]
        if stress:
            tensor = np.asarray([row[2] for row in predictions], dtype=float)
            if tensor.shape != (len(models), 3, 3) or not np.isfinite(tensor).all():
                raise ValueError("Expected finite stress tensors for calibration")
            add("stress", domain, [index], np.sqrt(np.mean(tensor.var(axis=0))),
                np.sqrt(np.mean((tensor.mean(axis=0) - ref.stress)**2)))
        if pair is not None:
            pairs[str(pair)].append((index, domain, ref, np.array([p[0] for p in predictions])))

    for label, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError(f"energy_pair {label} needs exactly two frames")
        (i, domain, a, first), (j, other, b, second) = pair
        if (domain != other or Counter(a.structure.elements) != Counter(b.structure.elements)
                or tuple(a.structure.pbc) != tuple(b.structure.pbc)):
            raise ValueError(f"Incompatible energy_pair {label}")
        values = (second - first) / len(a.structure)
        target = (b.energy - a.energy) / len(a.structure)
        add("energy_difference", domain, [i, j], values.std(), abs(values.mean()-target))
    result = {}
    for prop, threshold in limits.items():
        rows = {}
        for domain in ("in_domain", "out_of_domain", "unknown"):
            items = groups[prop, domain]
            misses = [r["frames"] for r in items if r["low"] and r["high"]]
            rows[domain] = {
                "observations": items, "count": len(items), "missed_frames": misses,
                "miss_fraction_of_high_errors": _bin_summary(
                    sum(r["high"] for r in items), len(misses), minimum),
                "risk_among_low_spread": _bin_summary(
                    sum(r["low"] for r in items), len(misses), minimum),
            }
        result[prop] = dict(unit=units[prop], thresholds=threshold, domains=rows)
    return result


def check_property_limits(limits):
    """Validate [low spread, high error] thresholds in property units."""
    if not isinstance(limits, dict) or limits.keys() - {"energy_difference", "stress"}:
        raise ValueError("property_limits accepts energy_difference and stress")
    for bounds in limits.values():
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or any(
            type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in bounds
        )):
            raise ValueError("Use positive [low spread, high error] thresholds")


def calibrate_disagreement(committee_path, reference_path, output_file, *, bin_edges,
                           force_error_threshold, min_count, device="cpu", dtype="float64",
                           max_low_disagreement_risk=None, property_limits=None):
    """Evaluate independent labeled frames and summarize empirical exceedance rates.

    Edges are positive in eV/Angstrom. Intervals are left-closed and right-open.
    Duplicate geometries and overlaps with the committee dataset are rejected.
    Set max_low_disagreement_risk to request a suggested lower threshold;
    the suggestion never modifies the selection configuration.
    """
    from .engine import _load_model

    if not isinstance(bin_edges, (list, tuple)) or not bin_edges:
        raise ValueError("Provide at least one disagreement bin edge")
    for edge in bin_edges:
        _check_thresholds(edge, force_error_threshold)
    if any(a >= b for a, b in zip(bin_edges, bin_edges[1:])):
        raise ValueError("Disagreement bin edges must increase strictly")
    if type(min_count) is not int or min_count <= 0:
        raise ValueError("min_count must be a positive integer")
    risk = max_low_disagreement_risk
    if risk is not None and (
        type(risk) not in (int, float) or not math.isfinite(risk) or not 0 < risk < 1
    ):
        raise ValueError("max_low_disagreement_risk must be strictly between 0 and 1")
    if property_limits is not None:
        check_property_limits(property_limits)
    output = Path(output_file).resolve()
    if output.exists():
        raise FileExistsError(f"Calibration output already exists: {output}")
    reference_path = Path(reference_path).resolve()
    reference_hash = digest_file(reference_path)
    refs = read_reference(reference_path)
    if digest_file(reference_path) != reference_hash:
        raise ValueError("Calibration references changed while being read")
    keys = {_geometry_key(ref.structure) for ref in refs}
    if len(keys) != len(refs):
        raise ValueError("Calibration requires distinct geometries")
    committee = read_accepted_committee(committee_path)
    dataset_path = Path(committee["dataset_manifest"]).resolve()
    if dataset_path.name != "dataset.json":
        raise ValueError("Committee must reference a dataset.json manifest")
    manifest = verify_dataset(dataset_path.parent)
    dataset_hash = digest_file(dataset_path)
    if committee.get("dataset_sha256", dataset_hash) != dataset_hash:
        raise ValueError("Committee dataset manifest checksum mismatch")
    for name, expected in manifest["files"].items():
        path = dataset_path.parent / f"{name}.extxyz"
        overlap = any(_geometry_key(row.structure) in keys for row in read_reference(path))
        if digest_file(path) != expected:
            raise ValueError(f"Committee dataset changed while reading {name}")
        if overlap:
            raise ValueError(f"Calibration references overlap committee {name} data")
    options = dict(dataset_type=committee["dataset_type"], device=device, dtype=dtype)
    models = [_load_model(row["model_path"], **options) for row in committee["models"]]
    counts = [0] * (len(bin_edges) + 1)
    failures = counts.copy()
    frames = []
    for index, ref in enumerate(refs):
        disagreement, error = _force_scores(models, ref)
        slot = bisect_right(bin_edges, disagreement)
        counts[slot] += 1
        failures[slot] += error >= force_error_threshold
        frames.append({"frame_index": index, "disagreement_ev_per_angstrom": disagreement,
                       "force_rmse_ev_per_angstrom": error})
    bins = [dict(_bin_summary(count, hits, min_count), lower=lower, upper=upper)
            for lower, upper, count, hits in
            zip([0.0, *bin_edges], [*bin_edges, None], counts, failures)]
    report = {
        "schema_version": 1, "kind": "independent_force_calibration",
        "reference_sha256": reference_hash, "committee_dataset_sha256": dataset_hash,
        "model_sha256": {row["model_path"]: row["sha256"] for row in committee["models"]},
        "inference": options, "force_error_threshold_ev_per_angstrom": force_error_threshold,
        "min_count": min_count, "bins": bins, "frames": frames,
    }
    if property_limits:
        from canvas.io.extxyz import read_frames

        metadata = [f["info"] for f in read_frames(reference_path)]
        if digest_file(reference_path) != reference_hash:
            raise ValueError("Calibration metadata changed during evaluation")
        report["properties"] = property_calibration(
            models, refs, metadata,
            dict(property_limits, forces=[bin_edges[0], force_error_threshold]),
            min_count, frames,
        )
    if risk is not None:
        report["threshold_recommendation"] = _recommend_lower_threshold(
            bin_edges, counts, failures, min_count, risk
        )
    atomic_dump_json(report, output)
    return output
