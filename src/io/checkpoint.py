"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Universal atomic checkpoint persistence and state deserialization engine.
Provides safe atomic filesystem writes (tmp -> replace) and polymorphic state extraction.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union
import warnings

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials._compat import checkpoint_class, checkpoint_digest


def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively converts NumPy scalars, arrays, and CANVAS core data classes
    into native JSON-serializable Python data structures.

    Args:
        obj (Any): Input object (NumPy array, scalar, Structure, dict, or list).

    Returns:
        Any: Standard JSON-compliant Python data types (float, int, list, dict, bool).
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, Path):
        return str(obj)
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, Structure):
        return {
            "lattice": obj.lattice.tolist(),
            "frac_coords": obj.frac_coords.tolist(),
            "elements": list(obj.elements),
            "atom_counts": (
                list(obj.atom_counts) if obj.atom_counts is not None else None
            ),
            "selective_mask": (
                obj.selective_mask.tolist() if obj.selective_mask is not None else None
            ),
            "comment": str(obj.comment),
            "pbc_dimension": int(obj.pbc_dimension),
            "pbc": [bool(axis) for axis in obj.pbc],
            "site_properties": sanitize_for_json(obj.site_properties),
            "info": sanitize_for_json(obj.info),
            **({"io_metadata": sanitize_for_json(obj.io_metadata)}
               if hasattr(obj, "io_metadata") else {}),
            "velocities": sanitize_for_json(getattr(obj, "velocities", None)),
        }
    elif isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    return obj


def reconstruct_structure(struct_dict: Dict[str, Any]) -> Structure:
    """
    Rebuilds an independent Structure instance from a serialized checkpoint dictionary.

    Args:
        struct_dict (Dict[str, Any]): Dictionary containing structural attributes.

    Returns:
        Structure: Initialized crystalline Structure object.
    """
    lattice = np.array(struct_dict["lattice"], dtype=np.float64)
    frac_coords = np.array(struct_dict["frac_coords"], dtype=np.float64)
    elements = list(struct_dict["elements"])
    atom_counts = struct_dict.get("atom_counts")
    selective_mask = struct_dict.get("selective_mask")
    if selective_mask is not None:
        selective_mask = np.array(selective_mask, dtype=bool)

    comment = str(struct_dict.get("comment", "CANVAS Checkpoint Structure"))
    pbc_dimension = int(struct_dict.get("pbc_dimension", 3))

    result = Structure._from_native(
        lattice=lattice,
        frac_coords=frac_coords,
        elements=elements,
        atom_counts=atom_counts,
        selective_mask=selective_mask,
        comment=comment,
        pbc_dimension=pbc_dimension,
        **({"pbc": struct_dict["pbc"]} if "pbc" in struct_dict else {}),
        site_properties=struct_dict.get("site_properties"),
        info=struct_dict.get("info", {}),
    )
    if "io_metadata" in struct_dict:
        result.io_metadata = struct_dict["io_metadata"]
    if struct_dict.get("velocities") is not None:
        result.velocities = np.asarray(struct_dict["velocities"], dtype=float)
    return result


def resolve_checkpoint_read_path(
    filepath: Union[str, Path] = "checkpoint.json",
    *,
    legacy_names: Sequence[str] = ("CHECKPOINT.json",),
) -> Path:
    """Resolve a default checkpoint for reading without renaming old files.

    New writes always use the caller's destination. Only the default basename
    allows legacy lookup; explicitly chosen custom basenames remain exact.
    Inspect directory entries by name so legacy spelling is also detected on
    case-insensitive filesystems. The lowercase file takes precedence even if
    a legacy checkpoint is newer or the lowercase file cannot be parsed.
    """
    target = Path(filepath).expanduser()
    if target.name != "checkpoint.json" or not target.parent.is_dir():
        return target
    entries = {
        entry.name: entry for entry in target.parent.iterdir() if entry.is_file()
    }
    legacy = [entries[name] for name in legacy_names if name in entries]
    if target.name in entries:
        if legacy:
            warnings.warn(
                f"Multiple checkpoint names found; using '{target}' and "
                "ignoring legacy checkpoint files.",
                UserWarning,
                stacklevel=2,
            )
        return target
    if legacy:
        selected = legacy[0]
        warnings.warn(
            f"Resuming legacy checkpoint '{selected}'; new checkpoints "
            f"will be written to '{target}'.",
            UserWarning,
            stacklevel=2,
        )
        return selected
    return target


def replace_checkpoint_file(
    temporary: Union[str, Path], target: Union[str, Path]
) -> None:
    """Atomically replace data and preserve requested filename capitalization.

    Some case-insensitive filesystems retain the existing directory entry's
    spelling after replacement. A same-file rename corrects that spelling
    without deleting checkpoint data or touching a distinct legacy file on
    case-sensitive filesystems.
    """
    target = Path(target)
    os.replace(temporary, target)
    entries = list(target.parent.iterdir())
    if any(entry.name == target.name for entry in entries):
        return
    for entry in entries:
        if entry.name.casefold() == target.name.casefold() and entry.samefile(target):
            os.rename(entry, target)
            return


def atomic_dump_json(
    data: Dict[str, Any], filepath: Union[str, Path] = "checkpoint.json"
) -> None:
    """
    Performs atomic file replacement to serialize state data to disk.
    Writes first to a temporary file (.tmp) and executes an atomic rename via os.replace
    to prevent file corruption if interrupted by supercomputer walltime terminations.

    Args:
        data (Dict[str, Any]): Checkpoint state dictionary.
        filepath (Union[str, Path]): Destination JSON file path.
    """
    target_path = Path(filepath).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(f"{target_path.suffix}.tmp")

    cleaned_data = sanitize_for_json(data)

    with open(temp_path, "w", encoding="utf-8") as f_out:
        json.dump(cleaned_data, f_out, indent=2)
        f_out.flush()
        os.fsync(f_out.fileno())

    replace_checkpoint_file(temp_path, target_path)


def load_checkpoint(
    filepath: Union[str, Path] = "checkpoint.json",
) -> Optional[Dict[str, Any]]:
    """
    Safely loads and deserializes a persistent simulation state checkpoint.

    Args:
        filepath (Union[str, Path]): Path to target checkpoint.json file.

    Returns:
        Optional[Dict[str, Any]]: Deserialized state dictionary, or None if file does not exist.
    """
    target_path = resolve_checkpoint_read_path(filepath).resolve()
    if not target_path.is_file():
        return None

    try:
        with open(target_path, "r", encoding="utf-8") as f_in:
            data = json.load(f_in)
        return data
    except Exception as err:
        print(f"[-] Warning: Failed to parse checkpoint '{target_path}': {err}")
        return None


def calculation_identity(structures, potential, parameters, task):
    """Hash scientific inputs and backend identity for native checkpoint reuse."""

    return _calculation_identity(structures, potential, parameters, task)


def _calculation_identity(structures, potential, parameters, task, legacy_engine=None):
    """Recompute a historical fingerprint only for known engine versions."""
    def file_hash(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def plain(value):
        if isinstance(value, Structure):
            return {
                "lattice": value.lattice.tolist(),
                "coordinates": value.frac_coords.tolist(),
                "elements": value.elements,
                "pbc": [bool(axis) for axis in value.pbc],
                "mask": value.selective_mask.tolist(),
            }
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, str):
            try:
                path = Path(value).expanduser()
                if path.is_file():
                    return {"path": str(path.resolve()), "sha256": file_hash(path)}
            except OSError:
                pass
            return value
        if value is None or type(value) in (str, int, float, bool):
            return value
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        raise TypeError(
            f"Cannot fingerprint scientific state of type {type(value).__name__}"
        )

    from canvas.core.parameters import EXECUTION_SPECS

    resources = {spec.name for spec in EXECUTION_SPECS}
    configuration = {
        key: value
        for key, value in parameters.items()
        if key not in resources and not key.startswith(("output", "checkpoint", "__"))
        # The original sampling checkpoints predate the explicit selector.
        and not (key == "derivative_method" and value == "finite_difference")
        and key not in ("resume_calc", "resume", "restart_latest", "overwrite_results", "overwrite")
    }
    backend = {"class": checkpoint_class(type(potential))}
    loaded_model = getattr(potential, "_loaded_model_file_identity", None)
    monitor = getattr(potential, "_deployment_monitor", None)
    portable = getattr(monitor, "policy", {}).get("portable", False)
    if loaded_model:
        backend["loaded_model_file"] = dict(loaded_model)
    if portable:
        # A sealed deployment verifies every member, head and precision. Only
        # the path to the same loaded byte stream may change across machines.
        if not loaded_model or file_hash(potential.model_path) != loaded_model["sha256"]:
            raise ValueError("Portable resume requires unchanged loaded weights")
        backend["loaded_model_file"].pop("path", None)
    transient = getattr(type(potential), "_checkpoint_transient_fields", ())
    for key, value in getattr(potential, "__dict__", {}).items():
        if key not in transient and not key.startswith("_") and not callable(value):
            try:
                backend[key] = plain(value)
            except TypeError:
                continue
    if portable:
        for attributes in (backend, backend.get("config", {})):
            if "model_path" in attributes:
                item = attributes["model_path"]
                if item != loaded_model:
                    raise ValueError("Conflicting model file identity")
                attributes["model_path"] = {"sha256": loaded_model["sha256"]}
    try:
        module_path = (
            inspect.getsourcefile(type(potential)) if potential is not None else None
        )
    except TypeError:
        module_path = None
    if module_path and Path(module_path).is_file():
        backend["implementation_sha256"] = checkpoint_digest(file_hash(module_path))
    engine_name = task.lower().removesuffix("engine")
    engine_path = Path(__file__).resolve().parents[1] / engine_name / "engine.py"
    implementation = (
        checkpoint_digest(file_hash(engine_path)) if engine_path.is_file() else None
    )
    state = {
        "task": task,
        "inputs": plain(structures),
        "parameters": plain(configuration),
        "backend": backend,
        "engine_sha256": legacy_engine or implementation,
    }
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_checkpoint_identity(checkpoint, identity):
    """Reject stale and legacy native states without a verifiable identity."""
    if checkpoint.get("calculation_identity") != identity:
        raise ValueError(
            "Checkpoint identity is missing or does not match structure, model "
            "and parameters; start a fresh run in a separate directory"
        )
