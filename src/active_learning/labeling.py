"""Verify external single-point labels and commit an immutable dataset version."""

from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json


@dataclass
class ReferenceFrame:
    structure: Structure
    energy: float | None
    forces: np.ndarray
    stress: object = None
    calculation_record: dict | None = None
    polarization: np.ndarray | None = None

    @property
    def available(self):
        """Properties present in the training frame, including physical zeros."""
        return dict(energy=self.energy is not None, forces=True,
                    stress=self.stress is not None,
                    polarization=self.polarization is not None)


def structure_from_frame(frame):
    lattice = frame["lattice"]
    if not np.isfinite(lattice).all() or abs(np.linalg.det(lattice)) < 1e-12:
        raise ValueError("Reference geometry requires a finite nonsingular cell")
    return Structure._from_native(lattice, coords=frame["positions"],
                     coords_are_cartesian=True, elements=frame["elements"],
                     pbc=frame["pbc"],
                     selective_mask=frame["properties"].get("selective_mask"))


def _reference_frame(frame, *, external=False, require_stress=False, forces_only=False):
    structure = structure_from_frame(frame)
    info, props = frame["info"], frame["properties"]
    energy = info.get("REF_energy" if external else "energy")
    forces = props.get("REF_forces" if external else "forces")
    if not external:
        energy = info.get("REF_energy", energy)
        forces = props.get("REF_forces", forces)
    if forces_only:
        if energy is not None:
            raise ValueError("Force-only batch contains an energy without units")
    else:
        try:
            energy = float(energy)
        except (TypeError, ValueError) as error:
            raise ValueError("Reference frame requires a numeric energy") from error
    forces = np.asarray(forces, dtype=float)
    if ((energy is not None and not np.isfinite(energy)) or forces.shape != (structure.num_atoms, 3)
            or not np.isfinite(forces).all()):
        raise ValueError("Reference energy and forces must be finite with shape (N, 3) for forces")
    stress = info.get("REF_stress")
    if stress is None and not external:
        stress = info.get("stress")
    virial = None if external or stress is not None else info.get("virial", info.get("virials"))
    if stress is not None or virial is not None:
        values = virial if stress is None else stress
        values = np.asarray(values.split() if isinstance(values, str) else values, float)
        if values.size != 9:
            raise ValueError("Reference stress or virial must have nine row-major components")
        stress = values.reshape(3, 3)
        if virial is not None:
            stress = -stress / structure.volume
        if not np.isfinite(stress).all() or not np.allclose(stress, stress.T, rtol=0, atol=1e-8):
            raise ValueError("Reference stress must be finite and symmetric")
    if require_stress and stress is None:
        raise ValueError("Reference frame is missing required stress")
    polar = info.get("REF_polarization")
    if polar is not None:
        values = polar.split() if isinstance(polar, str) else polar
        polar = np.asarray(values, float)
        if polar.shape != (3,) or not np.isfinite(polar).all():
            raise ValueError("Require a finite Cartesian polarization vector")
    for key in ("energy_pair", "domain", "config_type"):
        if key in info:
            structure.info[key] = info[key]
    return ReferenceFrame(structure, energy, forces, stress, polarization=polar)


def read_reference(path, *, require_stress=False, allow_missing_energy=False):
    """Read immutable snapshots, allowing force-only rows for auditing on request."""
    frames = [
        _reference_frame(
            frame, require_stress=require_stress,
            forces_only=allow_missing_energy and not (
                {"energy", "REF_energy"} & frame["info"].keys()
            ),
        )
        for frame in read_frames(path)
    ]
    if not frames:
        raise ValueError(f"Reference dataset is empty: {path}")
    return frames


def _geometry_key(structure):
    # Match the lattice precision used by the native ExtXYZ writer. This is an
    # ordered-geometry check. Independent source groups remain caller-defined.
    cell = np.round(structure.lattice, 8) + 0.0
    fractional = structure.frac_coords.copy()
    periodic = np.asarray(structure.pbc, dtype=bool)
    fractional[:, periodic] = np.round(fractional[:, periodic] % 1.0, 10) % 1.0
    positions = np.round(fractional @ structure.lattice, 8) + 0.0
    return digest([structure.elements, list(structure.pbc), cell, positions])


def _same_geometry(first, second):
    return (first.elements == second.elements and first.pbc == second.pbc
            and np.allclose(first.lattice, second.lattice, rtol=0, atol=1e-7)
            and np.allclose(first.cartesian_coords, second.cartesian_coords, rtol=0, atol=1e-7))


def _write_reference(path, frames):
    with ExtXYZWriter(path) as writer:
        for frame in frames:
            structure = frame.structure.copy()
            structure.add_site_property("REF_forces", frame.forces)
            metadata = ({} if frame.energy is None else
                        {"REF_energy": format(frame.energy, ".17g")})
            if frame.stress is not None:
                metadata["REF_stress"] = " ".join(format(x, ".17g") for x in frame.stress.ravel())
            if frame.polarization is not None:
                metadata["REF_polarization"] = " ".join(
                    format(x, ".17g") for x in frame.polarization
                )
            writer.write_frame(structure, extra_properties=metadata)


def verify_dataset(directory):
    """Return the dataset manifest after verifying its three immutable snapshots."""
    directory = Path(directory).resolve()
    manifest = read_json(directory / "dataset.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dataset manifest version")
    for name in ("train", "validation", "test", "calibration"):
        if name == "calibration" and name not in manifest["files"]:
            continue
        if digest_file(directory / f"{name}.extxyz") != manifest["files"][name]:
            raise ValueError(f"Dataset checksum mismatch: {name}.extxyz")
    return manifest


def import_labels(selection_dir, labels, provenance, train, validation, test, output_dir):
    """Validate a complete external label batch and create a dataset snapshot.

    Energies are total eV, forces are eV/Angstrom, and optional stresses are
    tensile-positive Cauchy tensors in eV/Angstrom cubed. All references must
    share the declared method. Returns the path to the committed manifest.
    """
    selection_dir, output = Path(selection_dir).resolve(), Path(output_dir).resolve()
    report_path = selection_dir / "selection.json"
    candidates = selection_dir / "candidates.extxyz"
    selection = read_json(report_path)
    if selection.get("schema_version") != 1 or digest_file(candidates) != selection["candidates_sha256"]:
        raise ValueError("Selection manifest and candidate file do not match")
    source_paths = dict(selection=report_path, candidates=candidates, labels=labels,
                        provenance=provenance, train=train, validation=validation, test=test)
    hashes = {name: digest_file(path) for name, path in source_paths.items()}
    parent = Path(train).resolve().parent
    managed = Path(train).name == "train.extxyz" and (parent / "dataset.json").is_file()
    if managed:
        parent_manifest = verify_dataset(parent)
        if "calibration" in parent_manifest["files"]:
            hashes["calibration"] = parent_manifest["files"]["calibration"]
    if output.exists():
        previous = verify_dataset(output)
        if previous["source_sha256"] != hashes:
            raise ValueError("Dataset output already exists with different inputs")
        return output / "dataset.json"
    declared = read_json(provenance)
    if "labels_sha256" in declared and declared["labels_sha256"] != hashes["labels"]:
        raise ValueError("Label file checksum does not match its provenance")
    method = declared.get("reference_method")
    if not isinstance(method, dict) or not method:
        raise ValueError("A reference_method object is required")
    require_stress = declared.get("require_stress", False)
    if type(require_stress) is not bool:
        raise ValueError("require_stress must be boolean")
    forces_only = declared.get("units") == {"forces": "eV/Angstrom"}
    units = {"forces": "eV/Angstrom"}
    if not forces_only:
        units["energy"] = "eV"
    if require_stress or "stress" in declared.get("units", {}):
        units["stress"] = "eV/Angstrom^3"
        if declared.get("stress_convention") != "tensile_positive_cauchy":
            raise ValueError("Declare tensile_positive_cauchy stress convention")
    if "polarization" in declared.get("units", {}):
        units["polarization"] = "e/Angstrom^2"
    if declared.get("units") != units:
        raise ValueError(f"Reference units must be {units}")
    requested = {}
    for frame in read_frames(candidates):
        key = frame["info"].get("candidate_id")
        if not isinstance(key, str) or key in requested:
            raise ValueError("Candidate file contains a missing or duplicate ID")
        requested[key] = structure_from_frame(frame)
    if not requested or list(requested) != [item["candidate_id"] for item in selection["selected"]]:
        raise ValueError("Candidate IDs do not match a nonempty selection")
    calculations = declared.get("calculations")
    if not isinstance(calculations, dict) or set(calculations) != set(requested):
        raise ValueError("Provenance must cover exactly the requested candidate IDs")
    accepted = {}
    for frame in read_frames(labels):
        key = frame["info"].get("candidate_id")
        if key not in requested or key in accepted:
            raise ValueError(f"Unexpected or repeated candidate ID: {key!r}")
        calc = calculations[key]
        evidence = calc.get("evidence") if isinstance(calc, dict) else None
        if (not isinstance(evidence, str) or not evidence.strip()
                or calc.get("electronic_converged") is not True):
            raise ValueError(f"Missing electronic convergence evidence for {key}")
        reference = _reference_frame(
            frame, external=True, require_stress=require_stress, forces_only=forces_only
        )
        if "available" in calc and calc["available"] != reference.available:
            raise ValueError(f"Property availability mismatch for {key}")
        size = reference.structure.num_atoms
        order = calc.setdefault("solver_to_candidate", list(range(size)))
        if (not isinstance(order, list) or any(type(i) is not int for i in order)
                or sorted(order) != list(range(size))):
            raise ValueError(f"Invalid solver_to_candidate permutation for {key}")
        details = calc.get("calculation_record")
        if details is not None:
            if (not isinstance(details, dict)
                    or details.get("solver_to_candidate", order) != order
                    or details.get("electronic_converged", True) is not True):
                raise ValueError(f"Conflicting calculation evidence for {key}")
            for role, value in details.get("input_sha256", {}).items():
                expected = method.get("input_sha256", {}).get(role.lower())
                if expected is not None and value != expected:
                    raise ValueError(f"Inconsistent {role} settings for {key}")
        calc["available"] = reference.available
        calc.setdefault("electric_branch", None)
        if reference.polarization is not None:
            if "polarization" not in units or not all(reference.structure.pbc):
                raise ValueError("Declare bulk polarization in e/Angstrom^2")
            if calc["electric_branch"] is None:
                raise ValueError("Declare the polarization branch")
        calc["geometry_sha256"] = _geometry_key(requested[key])
        if reference.stress is not None and "stress" not in units:
            raise ValueError(f"Missing stress convention and units for {key}")
        if not _same_geometry(requested[key], reference.structure):
            raise ValueError(f"Label geometry does not match candidate {key}")
        tags = reference.structure.info
        reference.structure = requested[key].copy()
        for field in ("domain", "energy_pair"):
            if field in tags:
                reference.structure.info[field] = tags[field]
        reference.structure.info["candidate_id"] = key
        accepted[key] = reference
    if set(accepted) != set(requested):
        raise ValueError("Label batch is incomplete")
    # Require the same declared reference method when extending a managed snapshot.
    if managed:
        if parent_manifest["require_stress"] and not require_stress:
            raise ValueError("A managed stress dataset requires stress labels")
        if (parent_manifest["reference_method"] != method
                or any(hashes[name] != parent_manifest["files"][name]
                       for name in ("validation", "test"))):
            raise ValueError("Reference method and held-out snapshots must match the parent dataset")
    sets = {
        name: read_reference(
            source_paths[name], require_stress=require_stress,
            allow_missing_energy=managed and name == "train"
            and parent_manifest.get("training_requires_energy_labels", False),
        )
        for name in ("train", "validation", "test")
    }
    keys = {name: {_geometry_key(frame.structure) for frame in frames}
            for name, frames in sets.items()}
    new_keys = {_geometry_key(frame.structure) for frame in accepted.values()}
    if len(new_keys) != len(accepted) or new_keys & keys["train"]:
        raise ValueError("Selected labels repeat a geometry already present in the training data or batch")
    lineage = {}
    if managed and "source_groups" in parent_manifest:
        lineage = {k: parent_manifest[k] for k in ("source_groups", "frame_sources")}
        # Keep new acquisitions together. A round is not evidence of an
        # independent trajectory or a new held-out source.
        group = "acquired-" + hashes["selection"]
        lineage["source_groups"]["train"].append(group)
        lineage["frame_sources"]["train"].extend([group] * len(requested))
    if managed and "calibration" in parent_manifest["files"]:
        source_paths["calibration"] = parent / "calibration.extxyz"
        sets["calibration"] = read_reference(
            source_paths["calibration"], require_stress=require_stress
        )
        protected = {_geometry_key(ref.structure) for ref in sets["calibration"]}
        if protected.intersection(new_keys.union(*keys.values())):
            raise ValueError("Calibration geometry overlaps another split")
    keys["train"].update(new_keys)
    if (keys["train"] & (keys["validation"] | keys["test"])
            or keys["validation"] & keys["test"]):
        raise ValueError("Reference geometry occurs in multiple data splits")
    sets["train"].extend(accepted[key] for key in requested)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".labels-", dir=output.parent) as work:
        staged = Path(work) / "dataset"
        staged.mkdir()
        files = {}
        for name, frames in sets.items():
            target = staged / f"{name}.extxyz"
            # Managed campaigns lock both held-out byte streams by SHA-256.
            # ExtXYZ reserialization can change coordinates by rounding.
            frozen = managed and name != "train"
            if frozen:
                copyfile(source_paths[name], target)
            else:
                _write_reference(target, frames)
            files[name] = digest_file(target)
            if frozen and files[name] != hashes[name]:
                raise ValueError("Held-out snapshot changed during label import")
        atomic_dump_json({
            "schema_version": 1, "reference_method": method, "units": units,
            "require_stress": require_stress, "source_sha256": hashes,
            "files": files, **lineage,
            "frame_counts": {name: len(frames) for name, frames in sets.items()},
            "label_provenance": calculations,
            "training_requires_energy_labels": any(
                frame.energy is None for frame in sets["train"]
            ),
            "parent_dataset_sha256": (
                digest_file(parent / "dataset.json") if managed else None
            ),
        }, staged / "dataset.json")
        staged.rename(output)
    return output / "dataset.json"
