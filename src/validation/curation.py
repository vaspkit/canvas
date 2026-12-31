"""Periodic label transfer and immutable, trainable subsets of reviewed archives."""

from collections import Counter, defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from canvas.active_learning.labeling import _write_reference
from canvas.core.builder import StructureBuilder
from canvas.crystor.fingerprint import _MappingBudget, _lattice_mappings
from canvas.io.json_files import atomic_write, digest_file, read_json

from .registry import _digest


def periodic_maps(source, target, limit):
    """Yield parent indices, Cartesian row rotation, permutation and residual (Å)."""
    from .data_audit import _align

    flags = np.asarray(source.pbc, dtype=bool)
    axes = np.flatnonzero(flags)
    index, remainder = divmod(len(target), len(source))
    if remainder or not index or not np.array_equal(flags, target.pbc):
        return
    if index == 1:
        for result in _align(source, target, limit):
            yield np.arange(len(source)), *result
    if not len(axes):
        return
    budget = _MappingBudget(2_000_000)
    for block in _lattice_mappings(
        target.lattice[axes], source.lattice[axes], index, 1e-9, budget
    ):
        matrix = np.eye(3, dtype=int)
        matrix[np.ix_(axes, axes)] = block
        if np.array_equal(matrix, np.eye(3)):
            continue
        budget.spend(int(np.prod(np.abs(matrix).sum(axis=0) + 3)))
        if index == 1:
            ids = np.arange(len(source))
            elements = source.elements
            coords = source.frac_coords @ np.linalg.inv(matrix)
        else:
            expanded, ids, _ = StructureBuilder.make_supercell(source, matrix)
            elements = expanded.elements
            coords = expanded.frac_coords.copy()
            coords[:, ~flags] = source.frac_coords[ids][:, ~flags]
        mapped = SimpleNamespace(
            lattice=matrix @ source.lattice,
            frac_coords=coords,
            elements=elements,
            pbc=source.pbc,
        )
        for result in _align(mapped, target, limit):
            yield ids, *result


def curate(refs, report, folder, options):
    """Exclude both sides of conflicts. Never promote a held-out label to train."""
    if not isinstance(options, dict) or options.keys() - {"restore_id", "protocol"}:
        raise ValueError("Expected curate.protocol or curate.restore_id")
    version = report["version"]
    if options.get("protocol", report["protocol"]) != report["protocol"]:
        raise ValueError("Unapproved labeling protocol")
    exclusion = defaultdict(set)
    pairs = []
    for item in report["issues"]:
        if item["kind"] == "duplicate":
            pairs.append((item["previous"], item["frame"]))
        elif item["kind"] != "near_duplicate":
            for key in ("previous", "frame"):
                if key in item:
                    exclusion[item[key]].add(item["kind"])
    for item in version["issues"]:
        if item["reason"] == "cross_split_geometry":
            for key in ("previous", "frame"):
                exclusion[item[key]].add("cross_split")
        if item["reason"] == "geometry_role_changed":
            for i, row in enumerate(version["entries"]):
                if row["geometry"] == item["geometry"]:
                    exclusion[i].add("role_changed")
    for group in version["strata"].values():
        for i in group["force_outliers"] or []:
            exclusion[i].add("force_outlier")
    removed = set()
    for a, b in pairs:
        if a not in exclusion and a not in removed and b not in exclusion:
            removed.add(b)
    selected = defaultdict(list)
    for i, row in enumerate(version["entries"]):
        if i not in removed and i not in exclusion:
            selected[version["assignment"][row["source"]]].append(i)
    data = dict(
        version=version["version_id"],
        selected=dict(selected),
        excluded={str(i): sorted(v) for i, v in exclusion.items()},
        duplicate_indices=sorted(removed),
    )
    identity = _digest(data)
    if options.get("restore_id", identity) != identity:
        raise ValueError(
            "Dataset rollback requires identical source and split decisions"
        )
    directory = folder / ("curated-" + identity)
    manifest = directory / "manifest.json"
    if directory.is_symlink() or manifest.is_symlink():
        raise ValueError("Refuse linked curation outputs")
    if manifest.exists():
        previous = read_json(manifest)
        expected_names = {role + ".extxyz" for role in selected} | {"weights.json"}
        checksum = previous.pop("checksum", None)
        if checksum != _digest(previous):
            raise ValueError("Corrupt curation manifest")
        previous["checksum"] = checksum
        if (
            previous.get("selection") != data
            or set(previous["hashes"]) != expected_names
            or any(
                digest_file(directory / name) != sha
                for name, sha in previous["hashes"].items()
            )
        ):
            raise ValueError("Curated dataset changed")
        return previous
    directory.mkdir()
    weights, distributions, hashes = {}, {}, {}
    for role, ids in selected.items():
        # Equal aggregate loss per represented stratum. Never fit weights on test labels.
        groups = Counter(version["entries"][i]["stratum"] for i in ids)
        labels = []
        for i in ids:
            key = version["entries"][i]["stratum"]
            cell = refs[i].structure.copy()
            cell.info["config_type"] = key
            if role == "train":
                weights[key] = len(ids) / (len(groups) * groups[key])
            labels.append(replace(refs[i], structure=cell))
        path = directory / (role + ".extxyz")
        _write_reference(path, labels)
        hashes[path.name] = digest_file(path)
        distributions[role] = {
            metric: np.percentile(
                [version["entries"][i][metric] for i in ids], [0, 25, 50, 75, 100]
            ).tolist()
            for metric in ("energy_ev_atom", "peak_force_ev_a")
        }
    atomic_write(directory / "weights.json", dict(config_weights=weights))
    hashes["weights.json"] = digest_file(directory / "weights.json")
    result = dict(
        curated_id=identity,
        selection=data,
        hashes=hashes,
        quartiles=distributions,
        directory=directory.name,
        ready=all(selected.get(s) for s in ("train", "validation", "test"))
        and not any(i["reason"] == "stratum_review" for i in version["issues"]),
    )
    result["checksum"] = _digest(result)
    atomic_write(manifest, result)
    return result
