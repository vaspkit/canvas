"""Independent ExtXYZ single-point frames with a verified restart prefix."""

from pathlib import Path

import numpy as np

from canvas.core.structure import structure_from_frame
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.extxyz import read_frames
from canvas.io.json_files import atomic_write, digest_file, read_json
from canvas.potentials import check_potential
from canvas.workflow.artifacts import digest


def single_point(structure, potential):
    """Use Cartesian forces in eV/angstrom and tensile stress in eV/angstrom³.

    The configurational virial W = -V sigma is returned in eV for periodic
    frames. A missing stress is distinct from a zero stress.
    """
    energy, forces, stress = potential.compute(structure)
    return {
        "energy": float(energy),
        "forces": forces.copy(),
        "stress": None if stress is None else stress.copy(),
        "virial": None if stress is None or not any(structure.pbc)
        else -structure.volume * stress,
    }


def _evaluate(frame, index, potential):
    structure = structure_from_frame(frame, index)
    props = frame["properties"]
    names = [k for k in ("id", "atom_id", "workflow_atom_id") if k in props]
    if names:
        values = props[names[0]]
        if (values.ndim != 1 or len(set(values)) != structure.num_atoms
                or any(not np.array_equal(values, props[k]) for k in names[1:])):
            raise ValueError("Ambiguous atom identity")
    check_potential(potential, structure, forces=True)
    fields = single_point(structure, potential)
    if np.shape(fields["forces"]) != (structure.num_atoms, 3):
        raise ValueError("Invalid per-atom force shape")
    stress = fields["stress"]
    if stress is not None and np.shape(stress) != (3, 3):
        raise ValueError("Invalid Cartesian stress tensor")
    if any(not np.isfinite(v).all() for v in fields.values() if v is not None):
        raise ValueError("Nonfinite single-point output")
    return {k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in fields.items()}


def evaluate_frames(filename, potential, *, output_prefix, resume=False,
                    dataset_type=None):
    """Evaluate one frame at a time. Resume successes, retry failed frames.

    Each atomic frame file is also its checkpoint. A power loss before the
    final index write cannot shift the surviving frame numbers. Malformed
    streams stop immediately, without guessing the next frame boundary.
    """
    source = Path(filename).resolve(strict=True)
    base = Path(str(output_prefix) + "_frames")
    summary = Path(str(output_prefix) + "_frames.json")
    if summary.resolve() == source or base.resolve() == source:
        raise ValueError("Output would overwrite the input trajectory")
    if not resume and (summary.exists() or base.exists()):
        raise FileExistsError("Frame records exist. Use --resume or a new prefix.")
    base.mkdir(exist_ok=True, parents=True)
    manifest = base / "identity.json"
    source_hash = digest_file(source)
    identity = calculation_identity([], potential, {
        "source_sha256": source_hash, "dataset_type": dataset_type,
    }, "single_point")
    if manifest.is_file():
        validate_checkpoint_identity(read_json(manifest), identity)
    elif any(base.iterdir()) or summary.exists():
        raise ValueError("Frame checkpoint is missing its identity")
    else:
        atomic_write(manifest, {"calculation_identity": identity})
    results = []
    reused = 0
    for index, frame in enumerate(read_frames(source)):
        dest = base / f"{index:08d}.json"
        if dest.resolve() == source:
            raise ValueError("Frame record aliases input")
        key = digest(frame)
        if dest.is_file():
            record = read_json(dest)
            validate_checkpoint_identity(record, identity)
            checksum = record.pop("row_sha256", None)
            if (checksum != digest(record) or record.get("index") != index
                    or record.get("geometry_sha256") != key):
                raise ValueError(f"Corrupt frame checkpoint at index {index}")
            if record["status"] == "success":
                results.append({**record, "row_sha256": checksum})
                reused += 1
                continue
        ids = next((frame["properties"][k].tolist()
                    for k in ("id", "atom_id", "workflow_atom_id")
                    if k in frame["properties"]), None)
        record = dict(calculation_identity=identity, index=index, atom_ids=ids,
                      geometry_sha256=key, elements=frame["elements"],
                      lattice_a=frame["lattice"].tolist(), pbc=list(frame["pbc"]),
                      positions_a=frame["positions"].tolist())
        try:
            fields = _evaluate(frame, index, potential)
        except (ValueError, TypeError, KeyError, RuntimeError, FloatingPointError) as err:
            record.update(status="failed", reason=f"{type(err).__name__}: {err}")
        else:
            record.update(status="success", **fields)
        record["row_sha256"] = digest(record)
        atomic_write(dest, record)
        results.append(record)
    if not results:
        raise ValueError("No ExtXYZ frames")
    if digest_file(source) != source_hash:
        raise ValueError("Trajectory changed during calculation")
    failed = [row["index"] for row in results if row["status"] == "failed"]
    report = dict(status="partial" if failed else "success", frames=results,
                  frame_count=len(results), failed_indices=failed, reused_frames=reused,
                  calculation_identity=identity, dataset_type=dataset_type,
                  units=dict(energy="eV", forces="eV/angstrom",
                             stress="eV/angstrom^3", virial="eV"))
    atomic_write(summary, report)
    return report
