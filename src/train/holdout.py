"""Opt-in, bounded structural and source leakage checks for small holdouts."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from canvas.core.structure import structure_from_frame
from canvas.geometry.geometry.structure_matching import match_structures
from canvas.io.extxyz import read_frames

GROUP_KEYS = {"parent": "parent_id", "strain_path": "strain_path_id",
              "trajectory": "trajectory_id", "family": "material_family"}


def leakage_report(partitions):
    """Return cross-partition conflicts, unresolved matches and missing metadata.

    Input labels denote partitions. Frame indices start at one. The comparison
    is quadratic in the worst case. Use this on a curated holdout.
    """
    from .dataset import file_hash

    conflicts, unresolved, missing = [], [], []
    sources = defaultdict(dict)
    previous = []
    hashes = {}
    for name, path in partitions.items():
        if not path:
            continue
        hashes[name] = file_hash(Path(path)).hex()
        current = []
        for index, frame in enumerate(read_frames(path), 1):
            cell = structure_from_frame(frame)
            location = [name, index]
            for field in GROUP_KEYS.values():
                value = frame["info"].get(field)
                if value is None or not str(value).strip():
                    missing.append(dict(frame=location, field=field))
                    continue
                group = sources[(field, str(value))]
                for split, first in group.items():
                    if name != split and name not in group:
                        conflicts.append(dict(first=first, second=location,
                                              field=field, value=str(value)))
                group.setdefault(name, location)
            axes = "".join(k for k, flag in zip("xyz", cell.pbc) if flag) or "none"
            ref = cell._as_reference()
            for first, old_axes, old in previous:
                if axes != old_axes:
                    continue
                if axes == "xyz" and not np.isclose(
                    cell.volume / len(cell),
                    abs(np.linalg.det(old.lattice_vectors)) / old.num_atoms,
                    rtol=1e-5, atol=1e-8,
                ):
                    continue
                result = match_structures(old, ref, 1e-6, 1e-5, periodic=axes)
                if result["matched"]:
                    conflicts.append(dict(first=first, second=location, field="geometry"))
                elif result.get("status") == "inconclusive":
                    unresolved.append(dict(first=first, second=location,
                                           reason=result.get("reason")))
            current.append((location, axes, ref))
        if not current:
            raise ValueError(f"Empty partition {name}")
        previous.extend(current)
        if hashes[name] != file_hash(Path(path)).hex():
            raise ValueError(f"Partition changed during leakage audit: {name}")
    if len(hashes) < 2:
        raise ValueError("Provide two or more nonempty partitions")
    return dict(files=hashes, conflicts=conflicts, inconclusive=unresolved,
                missing_source_fields=missing)


def holdout_errors(rows):
    """Compare candidate and frozen baseline against independent response labels.

    Each row supplies one head, domain, property, unit, reference, baseline and
    prediction. Use signed phase-energy differences to check ordering.
    """
    groups = defaultdict(list)
    for row in rows:
        if row["domain"] not in {"unseen", "replay"}:
            raise ValueError("Expected unseen or replay domain")
        key = tuple(row[k] for k in ("head", "domain", "property", "unit"))
        if any(not isinstance(x, str) or not x.strip() for x in key):
            raise ValueError("Provide a head, domain, property and physical unit")
        values = np.asarray([row[k] for k in ("reference", "baseline", "prediction")],
                            dtype=float)
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Expected finite, shape-matched holdout observations")
        groups[key].append(values.reshape(3, -1))
    if not groups:
        raise ValueError("Empty holdout")
    result = []
    for (head, domain, prop, unit), samples in groups.items():
        ref, base, pred = np.concatenate(samples, axis=1)
        before, after = (float(np.sqrt(np.mean((x - ref)**2))) for x in (base, pred))
        report = dict(head=head, domain=domain, property=prop, unit=unit,
                      observations=len(samples), components=len(ref),
                      baseline_rmse=before, rmse=after, rmse_change=after-before)
        if prop == "phase_energy_difference":
            report["ordering_errors"] = int(np.sum(np.sign(ref) != np.sign(pred)))
            report["baseline_ordering_errors"] = int(np.sum(np.sign(ref) != np.sign(base)))
        result.append(report)
    return result
