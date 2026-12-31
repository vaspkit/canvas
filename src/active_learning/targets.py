"""Generate property stencils and recycle independent, traceable references."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.io.json_files import read_json
from canvas.validation.domain import _key
from canvas.workflow.artifacts import digest_file

from .labeling import (
    _geometry_key,
    _reference_frame,
    _write_reference,
    structure_from_frame,
)
from .target_stencils import prepare, reduce_labels


class _Pool:
    """Deduplicate ordered sites up to periodic wraps. Never permute force rows."""

    def __init__(self, holdouts):
        self.frames = []
        self.keys = {}
        self.excluded = set()
        for path in holdouts:
            protected = {
                _key(structure_from_frame(frame)) for frame in read_frames(path)
            }
            if not protected:
                raise ValueError("Protected target split cannot be empty")
            self.excluded.update(protected)

    def __call__(self, cell):
        if _key(cell) in self.excluded:
            raise ValueError("Target structure overlaps a protected split")
        key = _geometry_key(cell)
        if key not in self.keys:
            # Never copy stale host forces or energies to a new candidate.
            clean = Structure._from_native(
                cell.lattice,
                elements=cell.elements,
                frac_coords=cell.frac_coords,
                pbc=cell.pbc,
                selective_mask=cell.selective_mask.copy(),
            )
            if "id" in cell.site_properties:
                clean.add_site_property("id", cell.site_properties["id"])
            self.keys[key] = len(self.frames)
            self.frames.append(clean)
        return self.keys[key]


def _archives(specs, pool):
    """Require a label-file hash, method identity and one receipt per frame."""
    method, refs, sources = None, {}, []
    for spec in specs:
        if not isinstance(spec, dict) or set(spec) != {"labels", "provenance"}:
            raise ValueError("Each archive requires labels and provenance")
        path = spec["labels"]
        data = read_json(spec["provenance"])
        if not isinstance(data, dict) or data.get("labels_sha256") != digest_file(path):
            raise ValueError("Archive checksum mismatch")
        identity = data.get("reference_method")
        if (
            not isinstance(identity, dict)
            or not identity
            or (method is not None and method != identity)
        ):
            raise ValueError("Missing or inconsistent reference method")
        method = identity
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        if not isinstance(data.get("units"), dict):
            raise ValueError("Declare training label units")
        with_stress = "stress" in data["units"]
        if with_stress:
            units["stress"] = "eV/Angstrom^3"
            if data.get("stress_convention") != "tensile_positive_cauchy":
                raise ValueError("Expected tensile positive Cauchy stress")
        if units != data.get("units") or (
            data.get("require_stress") and not with_stress
        ):
            raise ValueError("Unexpected reference units")
        receipts = data.get("calculations")
        if not isinstance(receipts, dict) or not receipts:
            raise ValueError("Missing calculation receipts")
        used = set()
        for frame in read_frames(path):
            ref = _reference_frame(frame, require_stress=with_stress)
            if ref.stress is not None and not with_stress:
                raise ValueError("Missing stress units")
            key = _geometry_key(ref.structure)
            token = key if key in receipts else frame["info"].get("candidate_id")
            if not isinstance(token, str) or not token.strip():
                raise ValueError("Missing calculation ID")
            receipt = receipts.get(token)
            if (
                (token.startswith("target-") and token != f"target-{key}")
                or token in used
                or not isinstance(receipt, dict)
                or receipt.get("electronic_converged") is not True
                or receipt.get("geometry_sha256", key) != key
                or not isinstance(receipt.get("evidence"), str)
                or not receipt["evidence"].strip()
            ):
                raise ValueError("Missing or inconsistent convergence evidence")
            if "available" in receipt and receipt["available"] != ref.available:
                raise ValueError("Reference property availability mismatch")
            order = receipt.get("solver_to_candidate")
            if order is not None and (
                not isinstance(order, list)
                or any(type(i) is not int for i in order)
                or sorted(order) != list(range(len(ref.structure)))
            ):
                raise ValueError("Invalid solver-to-candidate mapping")
            used.add(token)
            if key not in pool.keys:
                continue
            i = pool.keys[key]
            if i in refs:
                old = refs[i]
                if (
                    old.energy != ref.energy
                    or not np.array_equal(old.forces, ref.forces)
                    or (
                        old.stress is not None
                        and ref.stress is not None
                        and not np.array_equal(old.stress, ref.stress)
                    )
                ):
                    raise ValueError("Conflicting labels for one geometry")
                if ref.stress is None:
                    continue
            ref.structure = pool.frames[i].copy()
            refs[i] = ref
        if used != set(receipts):
            raise ValueError("Unused calculation receipts")
        sources.append(
            dict(
                labels_sha256=data["labels_sha256"],
                provenance_sha256=digest_file(spec["provenance"]),
            )
        )
    return method, refs, sources


def _write_batches(directory, pool, missing, stress):
    """Separate incompatible POTCAR species orders and boundary conditions."""
    batches = {}
    for i in missing:
        cell = pool.frames[i]
        group = (tuple(cell.species), tuple(cell.pbc))
        batches.setdefault(group, []).append(i)
    records = []
    for group, indices in batches.items():
        name = f"batch_{len(records):03d}"
        path = directory / name / "candidates.extxyz"
        rows = []
        with ExtXYZWriter(path) as writer:
            for i in indices:
                cell = pool.frames[i]
                key = _geometry_key(cell)
                uid = f"target-{key}"
                writer.write_frame(cell, extra_properties=dict(candidate_id=uid))
                rows.append(dict(candidate_id=uid, frame=i))
        meta = dict(
            schema_version=1,
            candidates_sha256=digest_file(path),
            selected=rows,
            require_stress=bool(stress.intersection(indices)),
        )
        atomic_dump_json(meta, path.with_name("selection.json"))
        records.append(
            dict(
                directory=name,
                species=list(group[0]),
                pbc=list(group[1]),
                require_stress=meta["require_stress"],
                indices=indices,
            )
        )
    return records


def run_targets(cell, potential, settings, folder):
    """Prepare label batches, or reduce complete archives to training files.

    The potential is deliberately unused. A prediction cannot serve as an
    independent training label. Frame zero always denotes the input structure.
    """
    if not isinstance(settings, dict) or set(settings) - {
        "properties",
        "archives",
        "holdouts",
    }:
        raise ValueError("Unknown target generation setting")
    if not all(isinstance(settings.get(k, []), list) for k in ("archives", "holdouts")):
        raise ValueError("archives and holdouts must be lists")
    pool = _Pool(settings.get("holdouts", []))
    pool(cell)
    props = settings.get("properties")
    groups, jobs = prepare(pool.frames[0], props, pool)
    method, refs, sources = _archives(settings.get("archives", []), pool)
    stress = set(groups.get("elastic", []))
    if props.get("tensile", {}).get("fit"):
        stress.update(groups["tensile"])
    missing = [
        i
        for i in range(len(pool.frames))
        if i not in refs or (i in stress and refs[i].stress is None)
    ]
    output = Path(folder) / "targets"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Choose a fresh output directory for training targets")
    report = dict(
        status="waiting_for_labels" if missing else "ready",
        n_frames=len(pool.frames),
        n_missing=len(missing),
        n_reused=len(pool.frames) - len(missing),
        n_targets=0,
        groups=groups,
        geometry_sha256=list(pool.keys),
        properties=props,
        reference_method=method,
        archives=sources,
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "targets"
        staged.mkdir()
        if missing:
            report["batches"] = _write_batches(staged, pool, missing, stress)
        else:
            labels = [refs[i] for i in range(len(pool.frames))]
            records = [reduce_labels(job, labels) for job in jobs]
            train = staged / "train.extxyz"
            _write_reference(train, labels)
            report.update(
                n_targets=len(records),
                train_file=train.name,
                train_sha256=digest_file(train),
                all_stresses=all(r.stress is not None for r in labels),
            )
            if records:
                targets = staged / "property_targets.json"
                atomic_dump_json(records, targets)
                report.update(
                    property_targets_file=targets.name,
                    targets_sha256=digest_file(targets),
                )
        atomic_dump_json(report, staged / "manifest.json")
        staged.rename(output)
    return report
