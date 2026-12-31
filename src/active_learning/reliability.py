"""Independent-source calibration and validation-only committee gates."""

from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.io.checkpoint import atomic_dump_json
from canvas.potentials.ensemble import EnsemblePotential
from canvas.workflow.artifacts import digest_file

from .labeling import _write_reference, read_reference, verify_dataset

UNITS = {"energy": "eV/atom", "force": "eV/Angstrom", "stress": "eV/Angstrom^3"}
CONTROLS = {
    "energy": "risk_energy_ev_atom",
    "force": "risk_force_ev_a",
    "stress": "risk_stress_ev_a3",
}


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def split_sources(reference, output, settings, *, check=False):
    """Partition source groups, preserving original frame order within each split."""
    from canvas.validation.domain import _key as _geometry_key

    labels = settings.get("sources")
    targets = settings.get("groups")
    seed = settings.get("seed", 42)
    stress = settings.get("require_stress", False)
    protocol = settings.get("reference_method")
    if (
        set(settings)
        - {"sources", "groups", "seed", "require_stress", "reference_method"}
        or not isinstance(labels, list)
        or not all(isinstance(v, str) and v.strip() for v in labels)
        or type(stress) is not bool
        or type(seed) is not int
        or seed < 0
        or not isinstance(protocol, dict)
        or not protocol
        or not isinstance(targets, dict)
        or not {"validation", "test"} <= targets.keys()
        or targets.keys() - {"validation", "test", "calibration"}
        or any(type(n) is not int or n < 1 for n in targets.values())
    ):
        raise ValueError(
            "Give sources, reference_method and positive held-out group counts"
        )
    refs = read_reference(reference, require_stress=stress)
    if len(refs) != len(labels) or len(set(labels)) <= sum(targets.values()):
        raise ValueError(
            "Each frame needs a source and training needs a separate source"
        )
    if any(
        (r.stress is not None) != stress or r.polarization is not None for r in refs
    ):
        raise ValueError(
            "Use uniform E/F or E/F/stress labels and declare require_stress"
        )
    ids = list(np.random.default_rng(seed).permutation(sorted(set(labels))).tolist())
    groups = {}
    for name in ("test", "validation", "calibration"):
        n = targets.get(name, 0)
        if n:
            groups[name], ids = ids[:n], ids[n:]
    groups["train"] = ids
    owner = {s: name for name, rows in groups.items() for s in rows}
    keys = {}
    splits = defaultdict(list)
    for source, ref in zip(labels, refs):
        key = _geometry_key(ref.structure)
        if keys.setdefault(key, owner[source]) != owner[source]:
            raise ValueError("Identical geometry crosses source splits")
        splits[owner[source]].append(ref)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if check:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        dest = Path(work) / "split"
        dest.mkdir()
        files = {}
        for name, frames in splits.items():
            file = dest / f"{name}.extxyz"
            _write_reference(file, frames)
            files[name] = digest_file(file)
        units = dict(energy="eV", forces=UNITS["force"])
        if stress:
            units["stress"] = UNITS["stress"]
        atomic_dump_json(
            dict(
                schema_version=1,
                reference_method=protocol,
                units=units,
                require_stress=stress,
                files=files,
                source_groups=groups,
                seed=seed,
                source_sha256={"reference": digest_file(reference)},
                frame_sources={
                    name: [s for s in labels if owner[s] == name] for name in groups
                },
            ),
            dest / "dataset.json",
        )
        dest.rename(output)
    return output / "dataset.json"


def joint_domain(rows, query, widths):
    """A joint neighborhood requires one row passing every coordinate bound."""
    if (
        not isinstance(query, dict)
        or not query
        or not isinstance(widths, dict)
        or not isinstance(rows, list)
        or not rows
        or set(query) != set(widths)
        or not all(positive(v) for v in widths.values())
    ):
        raise ValueError("Specify joint query and positive widths in the same units")

    def number(v):
        return type(v) in (int, float) and isfinite(v)

    if not all(number(v) for v in query.values()):
        raise ValueError("Invalid domain query")
    distances = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Invalid domain record")
        if all(number(row.get(k)) for k in query):
            distances.append(
                (max(abs(row[k] - query[k]) / widths[k] for k in query), index)
            )
    if not distances:
        return {"status": "unverified"}
    value, index = min(distances)
    return dict(
        status="in_range" if value <= 1 else "outside", distance=value, index=index
    )


def calibrate_groups(errors, spreads, sources, limits, coverage):
    """One-sided split conformal score for simultaneous E/F/S errors.

    For each independent source take max over frames and observables of
    (error - spread) / limit. The finite-sample upper order statistic q
    bounds error by spread + q*limit for a new exchangeable group. Negative
    corrections are conservatively set to zero. No extrapolated quantile.
    """
    if (
        not positive(coverage)
        or coverage >= 1
        or not isinstance(limits, dict)
        or not limits
        or limits.keys() - UNITS.keys()
        or not all(map(positive, limits.values()))
        or not sources
        or not all(isinstance(s, str) and s.strip() for s in sources)
    ):
        raise ValueError("Invalid coverage, sources or physical limits")
    scores = {}
    blind = []
    for i, (err, sd, source) in enumerate(zip(errors, spreads, sources, strict=True)):
        for k, limit in limits.items():
            if not all(isfinite(v) and v >= 0 for v in (err[k], sd[k])):
                raise ValueError("Invalid error or spread")
            scores[source] = max(scores.get(source, 0.0), (err[k] - sd[k]) / limit)
            if sd[k] < limit <= err[k]:
                blind.append(dict(frame=i, property=k, source=source))
    n = len(scores)
    rank = ceil((n + 1) * coverage)
    result = dict(
        groups=n,
        rank=rank,
        coverage=coverage,
        common_bias_flags=blind,
        scores=scores,
        limits=limits,
        errors=errors,
        spreads=spreads,
    )
    if rank > n:
        return dict(result, status="insufficient_samples")
    q = sorted(scores.values())[rank - 1]
    if q >= 1:
        return dict(result, status="unsafe", correction=q)
    return dict(
        result,
        status="calibrated",
        correction=q,
        thresholds={CONTROLS[k]: (1 - q) * v for k, v in limits.items()},
    )


def evaluate_calibration(committee, reference, settings, output, *, check=False):
    """Use labeled calibration geometries only, keeping frozen tests out."""
    from canvas.validation.domain import _key as _geometry_key

    from .committee import read_accepted_committee
    from .engine import _load_model

    report = read_accepted_committee(committee)
    dataset = Path(report["dataset_manifest"])
    manifest = verify_dataset(dataset.parent)
    if report.get("dataset_sha256", digest_file(dataset)) != digest_file(dataset):
        raise ValueError("Committee dataset changed")
    if set(settings) - {
        "limits",
        "sources",
        "coverage",
        "domain",
        "target",
        "evaluate_test",
    }:
        raise ValueError("Unknown calibration option")
    if type(settings.get("evaluate_test", False)) is not bool:
        raise ValueError("evaluate_test must be boolean")
    target = settings.get("target", "mean")
    if target not in ("mean", "driver"):
        raise ValueError("Calibration target must be mean or driver")
    limits = settings.get("limits", {})
    coverage = settings.get("coverage", 0.95)
    sources = settings.get("sources")
    stress = "stress" in limits
    refs = read_reference(reference, require_stress=stress)
    if sources is None and manifest["files"].get("calibration") == digest_file(
        reference
    ):
        sources = manifest["frame_sources"]["calibration"]
    if not isinstance(sources, list) or len(sources) != len(refs):
        raise ValueError("One independent source ID per calibration frame is required")
    zeros = [dict.fromkeys(limits, 0.0)] * len(refs)
    calibrate_groups(zeros, zeros, sources, limits, coverage)
    held = set()
    for name in ("train", "validation", "test"):
        held.update(
            _geometry_key(r.structure)
            for r in read_reference(dataset.parent / f"{name}.extxyz")
        )
        if set(sources).intersection(manifest.get("source_groups", {}).get(name, [])):
            raise ValueError("Calibration sources overlap frozen splits")
    seen = {}
    for source, r in zip(sources, refs):
        key = _geometry_key(r.structure)
        if key in held or seen.setdefault(key, source) != source:
            raise ValueError("Calibration geometry overlaps another source or split")
        if stress and not any(r.structure.pbc):
            raise ValueError("Stress calibration requires periodic labels")
    domain = None
    if "domain" in settings:
        spec = settings["domain"]
        if set(spec) != {"rows", "query", "widths"} or len(spec["rows"]) != len(refs):
            raise ValueError("domain needs one condition record per calibration frame")
        domain = joint_domain(**spec)
    if check:
        return
    models = EnsemblePotential(
        [
            _load_model(
                m["model_path"],
                device="cpu",
                dtype="float64",
                dataset_type=report["dataset_type"],
            )
            for m in report["models"]
        ]
    )
    errors, spreads = _residuals(models, refs, stress, target)
    result = calibrate_groups(errors, spreads, sources, limits, coverage)
    result.update(
        schema_version=1,
        kind="group_calibration",
        target=target,
        domain=domain,
        committee_sha256=digest_file(committee),
        sources=sources,
        reference_sha256=digest_file(reference),
        units=UNITS,
    )
    if domain and domain["status"] != "in_range":
        result.update(status="unverified_domain")
        result.pop("thresholds", None)
    if settings.get("evaluate_test") and result["status"] == "calibrated":
        # Frozen tests never enter the quantile or alter thresholds.
        test = read_reference(dataset.parent / "test.extxyz", require_stress=stress)
        groups = manifest.get("frame_sources", {}).get("test") or ["test"] * len(test)
        if set(groups).intersection(sources):
            raise ValueError("Overlapping test and calibration groups")
        result["test"] = test_summary(
            result, groups, *_residuals(models, test, stress, target)
        )
        result["test"]["sha256"] = manifest["files"]["test"]
    from canvas.workflow.artifacts import digest

    result["checksum"] = digest(result)
    atomic_dump_json(result, Path(output))
    return result


def _residuals(models, refs, stress, target):
    errors, spreads = [], []
    for row in refs:
        (e, f, s), spread = models.predict(row.structure, compute_stress=stress)
        if target == "driver":
            e, f, s = models.members[0].compute(
                row.structure.copy(), compute_forces=True, compute_stress=stress
            )
        err = dict(
            energy=abs(e - row.energy) / len(row.structure),
            force=float(np.linalg.norm(f - row.forces, axis=1).max()),
        )
        sd = dict(
            energy=spread["energy_std_eV_atom"], force=max(spread["force_std_eV_A"])
        )
        if stress:
            if s is None:
                raise ValueError("Missing stress prediction")
            err["stress"] = float(np.sqrt(np.mean((s - row.stress) ** 2)))
            sd["stress"] = float(
                np.sqrt(np.mean(np.square(spread["stress_std_eV_A3"])))
            )
        errors.append(err)
        spreads.append(sd)
    return errors, spreads


def test_summary(calibration, groups, errors, spreads):
    """Group-wise simultaneous coverage and alert confusion matrix.

    One group is covered when all observed errors are at most spread +
    correction * limit. Count missed failures at the same frame and
    observable, even if another frame in this group triggered an alert.
    """
    from .calibration import _bin_summary

    records = {}
    for group, err, sd in zip(groups, errors, spreads, strict=True):
        row = records.setdefault(
            group,
            dict(
                covered=True,
                miss=False,
                false_alarm=False,
                has_failure=False,
                has_safe=False,
            ),
        )
        for key, limit in calibration["limits"].items():
            if not all(isfinite(x) and x >= 0 for x in (err[key], sd[key])):
                raise ValueError("Invalid test error or spread")
            failure = err[key] >= limit
            alarm = sd[key] >= calibration["thresholds"][CONTROLS[key]]
            row["covered"] &= err[key] <= sd[key] + calibration["correction"] * limit
            row["has_failure"] |= failure
            row["has_safe"] |= not failure
            row["miss"] |= failure and not alarm
            row["false_alarm"] |= alarm and not failure

    def rate(event, eligible=None):
        selected = [row for row in records.values() if not eligible or row[eligible]]
        # Wilson bounds describe independent source events only.
        summary = _bin_summary(len(selected), sum(row[event] for row in selected), 1)
        return {k: summary[k] for k in ("count", "rate", "wilson_95")}

    return dict(
        groups=records,
        coverage=rate("covered"),
        miss=rate("miss", "has_failure"),
        false_alarm=rate("false_alarm", "has_safe"),
        errors=errors,
        spreads=spreads,
    )


def quality_limits(spec, refs, stress, residuals=None):
    """Gate p95, p99 and maxima, group RMSE and fixed energy contrasts.

    Each energy residual is per atom. Multiplying by the number of atoms
    restores total eV for a composition-matched barrier or reaction energy.
    """
    from collections import Counter

    if (
        not isinstance(spec, dict)
        or not spec
        or spec.keys() - {"tails", "families", "contrasts"}
    ):
        raise ValueError("Expected tails, families or contrasts in reliability")
    results = []

    def gate(name, limit, fn):
        if not positive(limit):
            raise ValueError("Reliability limits must be finite and positive")
        if residuals is not None:
            values = [float(fn(row)) for row in residuals]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite reliability metric")
            results.append(
                dict(
                    metric=name,
                    limit=limit,
                    values=values,
                    passed=all(v <= limit for v in values),
                )
            )

    metrics = {"energy", "force"} | ({"stress"} if stress else set())
    for key, controls in spec.get("tails", {}).items():
        if (
            key not in metrics
            or not controls
            or controls.keys() - {"p95", "p99", "max"}
        ):
            raise ValueError("Unsupported validation tail")
        for stat, limit in controls.items():
            q = {"p95": 95, "p99": 99, "max": 100}[stat]
            gate(
                key + "_" + stat,
                limit,
                lambda rows: np.percentile(
                    np.abs(np.concatenate([v[key] for v in rows])), q
                ),
            )

    def indices(row, n=None):
        idx = row["frames"]
        if (
            not isinstance(idx, list)
            or not idx
            or len(set(idx)) != len(idx)
            or (n and len(idx) != n)
            or any(type(i) is not int or not 0 <= i < len(refs) for i in idx)
        ):
            raise ValueError("Use distinct validation frame indices")
        return idx

    for name, row in spec.get("families", {}).items():
        if (
            set(row) != {"frames", "limits"}
            or not row["limits"]
            or row["limits"].keys() - metrics
        ):
            raise ValueError("Invalid family controls")
        ids = indices(row)
        for key, limit in row["limits"].items():
            gate(
                name + "_" + key,
                limit,
                lambda rows: np.sqrt(
                    np.mean(np.square(np.concatenate([rows[i][key] for i in ids])))
                ),
            )
    for name, row in spec.get("contrasts", {}).items():
        if set(row) != {"frames", "limit_ev"}:
            raise ValueError("Use frames and limit_ev for a validation energy contrast")
        i, j = indices(row, 2)
        a, b = refs[i].structure, refs[j].structure
        if Counter(a.elements) != Counter(b.elements) or tuple(a.pbc) != tuple(b.pbc):
            raise ValueError("Energy contrasts require matching composition and PBC")
        gate(
            name + "_ev",
            row["limit_ev"],
            lambda rows: len(a) * abs(rows[j]["energy"][0] - rows[i]["energy"][0]),
        )
    if not any(spec.values()):
        raise ValueError("Provide at least one reliability check")
    return results
