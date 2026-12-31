"""Content-addressed, non-destructive review of grouped training labels."""

from collections import Counter, defaultdict

import numpy as np

from canvas.active_learning.labeling import _geometry_key
from canvas.io.json_files import atomic_write, read_json

from .registry import _digest


def _assignment(entries, fractions, seed):
    """Assign intact sources greedily within strata, with reproducible ties."""
    if (
        type(seed) is not int
        or seed < 0
        or not isinstance(fractions, dict)
        or not {"train", "validation", "test"} <= fractions.keys()
        or fractions.keys() - {"train", "validation", "test", "calibration"}
        or any(type(v) not in (float, int) or not 0 < v < 1 for v in fractions.values())
        or not np.isclose(sum(fractions.values()), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError(
            "Use positive split fractions summing to one and a nonnegative seed"
        )
    grouped = defaultdict(Counter)
    totals = Counter()
    for entry in entries:
        grouped[entry["source"]][entry["stratum"]] += 1
        totals[entry["stratum"]] += 1
    if len(grouped) < len(fractions):
        raise ValueError("Need at least one independent source per split")
    rng = np.random.default_rng(seed)
    order = sorted(
        sorted(grouped), key=lambda s: (-sum(grouped[s].values()), rng.random())
    )
    counts = {name: Counter() for name in sorted(fractions)}
    assignments = {}
    for pos, source in enumerate(order):
        empty = [s for s, v in counts.items() if not v]
        choices = empty if len(empty) == len(order) - pos else counts

        # Increment in squared stratum imbalance, scaled by stratum size.
        def penalty(split):
            return sum(
                n
                * (2 * (counts[split][k] - totals[k] * fractions[split]) + n)
                / totals[k]
                for k, n in grouped[source].items()
            )

        winner = min(choices, key=penalty)
        counts[winner].update(grouped[source])
        assignments[source] = winner
    return assignments, {k: dict(v) for k, v in counts.items()}


def review_version(refs, report, options, folder):
    """Write an immutable proposal only. Splits are never applied to training."""
    if not isinstance(options, dict) or options.keys() - {
        "metadata",
        "fractions",
        "seed",
        "reference_method",
        "parent_file",
        "removal_reason",
        "max_fraction",
        "force_mad",
    }:
        raise ValueError("Unknown dataset version setting")
    if (
        "reference_method" in options
        and options["reference_method"] != report["protocol"]
    ):
        raise ValueError("Reference protocol differs from the approved label protocol")
    metadata = options.get("metadata")
    if not isinstance(metadata, list) or len(metadata) != len(refs):
        raise ValueError("Specify version.metadata once per input frame")
    entries = []
    for ref, meta in zip(refs, metadata):
        if (
            not isinstance(meta, dict)
            or not {"source", "material", "phase"} <= meta.keys()
            or (
                meta.keys()
                - {
                    "source",
                    "material",
                    "phase",
                    "defect",
                    "temperature_k",
                    "pressure_gpa",
                }
            )
        ):
            raise ValueError("Require source, material and phase per frame")
        for k, v in meta.items():
            if k in ("temperature_k", "pressure_gpa"):
                if (
                    type(v) not in (float, int)
                    or not np.isfinite(v)
                    or k == "temperature_k"
                    and v < 0
                ):
                    raise ValueError("Invalid temperature or pressure")
            elif not isinstance(v, str) or not v.strip():
                raise ValueError("Use nonempty source and stratum labels")
        key = _geometry_key(ref.structure)
        label = _digest(
            [
                float(ref.energy),
                ref.forces.tolist(),
                None if ref.stress is None else ref.stress.tolist(),
            ]
        )
        entries.append(
            dict(
                geometry=key,
                label=label,
                source=meta["source"],
                stratum=_digest({k: v for k, v in meta.items() if k != "source"}),
                metadata=meta,
                energy_ev_atom=float(ref.energy) / len(ref.structure),
                peak_force_ev_a=float(np.linalg.norm(ref.forces, axis=1).max()),
            )
        )
    seed = options.get("seed", 42)
    split = options.get("fractions", dict(train=0.8, validation=0.1, test=0.1))
    assignment, counts = _assignment(entries, split, seed)
    issues = []
    for item in report["issues"]:
        if "previous" in item:
            a, b = (entries[item[k]] for k in ("frame", "previous"))
            if assignment[a["source"]] != assignment[b["source"]]:
                issues.append(
                    dict(
                        reason="cross_split_geometry",
                        frame=item["frame"],
                        previous=item["previous"],
                    )
                )
            if item["kind"] == "label_conflict":
                issues.append(
                    dict(
                        reason="paired_offset",
                        frame=item["frame"],
                        previous=item["previous"],
                        delta_ev_atom=a["energy_ev_atom"] - b["energy_ev_atom"],
                    )
                )
    cap = options.get("max_fraction", 1.0)
    scale = options.get("force_mad", 6.0)
    if (
        any(type(x) not in (int, float) or not 0 < x < np.inf for x in (cap, scale))
        or cap > 1
    ):
        raise ValueError("Invalid stratum cap or MAD multiplier")
    strata = {}
    groups = defaultdict(list)
    for i, row in enumerate(entries):
        groups[row["stratum"]].append(i)
    for key, ids in groups.items():
        peak = np.array([entries[i]["peak_force_ev_a"] for i in ids])
        median = float(np.median(peak))
        mad = float(np.median(abs(peak - median)))
        # Gaussian consistency factor for the median absolute deviation.
        outliers = (
            [i for i, x in zip(ids, peak) if x > median + 1.4826 * scale * mad]
            if mad and len(ids) >= 5
            else None
        )
        strata[key] = dict(
            count=len(ids),
            fraction=len(ids) / len(refs),
            median_peak_ev_a=median,
            mad_ev_a=mad,
            force_outliers=outliers,
            balance_weight=len(refs) / (len(groups) * len(ids)),
        )
        if len(ids) / len(refs) > cap or outliers:
            issues.append(dict(reason="stratum_review", stratum=key))
    parent = None
    old = []
    if "parent_file" in options:
        previous = read_json(options["parent_file"])
        parent = previous.pop("version_id", None)
        if (
            not parent
            or parent != _digest(previous)
            or previous["protocol"] != report["protocol"]
        ):
            raise ValueError("Damaged dataset version or changed label protocol")
        old = previous["entries"]
        for source, role in previous["assignment"].items():
            if source in assignment and assignment[source] != role:
                issues.append(dict(reason="source_role_changed", source=source))
        roles = {
            entry["geometry"]: previous["assignment"][entry["source"]] for entry in old
        }
        for row in entries:
            if (
                row["geometry"] in roles
                and roles[row["geometry"]] != assignment[row["source"]]
            ):
                issues.append(
                    dict(reason="geometry_role_changed", geometry=row["geometry"])
                )

    def keys(rows):
        return Counter(_digest([r["geometry"], r["label"], r["source"]]) for r in rows)

    current, before = keys(entries), keys(old)
    removed = sorted((before - current).elements())
    reason = options.get("removal_reason")
    if removed and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("Supply removal_reason for removed or relabeled records")
    version = dict(
        parent=parent,
        protocol=report["protocol"],
        dataset=report["dataset_id"],
        entries=entries,
        strata=strata,
        assignment=assignment,
        split_counts=counts,
        seed=seed,
        fractions=split,
        added=sorted((current - before).elements()),
        removed=removed,
        removal_reason=reason,
        issues=issues,
        force_mad=scale,
        max_fraction=cap,
        status="review" if issues or report["status"] == "review" else "checked",
    )
    version["version_id"] = _digest(version)
    name = "dataset-" + version["version_id"] + ".json"
    path = folder / name
    if path.exists():
        if read_json(path) != version:
            raise ValueError("Existing dataset manifest was modified")
    else:
        atomic_write(path, version)
    return dict(file=name, **version)
