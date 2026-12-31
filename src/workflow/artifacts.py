"""Versioned, pickle-free workflow artifacts and complete structure snapshots."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from canvas.core.structure import Structure
from canvas.io.json_files import atomic_write, digest_file


def digest(value):
    """Hash canonical encoded data, including exact array bytes."""
    return hashlib.sha256(
        json.dumps(
            encode(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def encode(value):
    """Encode scientific values without importing arbitrary classes on load."""
    from canvas.phonon.force_constants import StrictForceConstants

    if isinstance(value, StrictForceConstants):
        result = {
            "__canvas_type__": "force_constants",
            "version": "1.0",
            "fields": {
                key: encode(getattr(value, key))
                for key in (
                    "primitive",
                    "supercell",
                    "supercell_matrix",
                    "prim_indices",
                    "r_lattice_shifts",
                    "ifc",
                )
            },
        }
        # The selected method describes how the raw IFCs were obtained.
        # Keep provenance outside the constructor fields for v1.0 readers.
        method = getattr(value, "derivative_method", None)
        if method is not None:
            result["derivative_method"] = method
        # This is provenance only. The solver still measures the translation
        # residual against its assembly bound at exact Gamma.
        if getattr(value, "_asr_applied", False):
            result["asr_applied"] = True
        return result
    if isinstance(value, Structure):
        value = Structure.coerce(value)
        properties = deepcopy(value.site_properties)
        ids = properties.setdefault(
            "workflow_atom_id",
            np.array([f"atom_{index + 1}" for index in range(value.num_atoms)]),
        )
        if len(set(map(str, ids))) != value.num_atoms:
            raise ValueError("Structure atom IDs must be unique")
        return {
            "__canvas_type__": "structure",
            "version": "1.0",
            "lattice": encode(value.lattice),
            "frac_coords": encode(value.frac_coords),
            "elements": list(value.elements),
            "selective_mask": encode(value.selective_mask),
            "pbc_dimension": value.pbc_dimension,
            "pbc": list(value.pbc),
            "comment": value.comment,
            "site_properties": encode(properties),
            "info": encode(value.info),
            "io_metadata": encode(getattr(value, "io_metadata", {})),
            "velocities": encode(getattr(value, "velocities", None)),
        }
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not valid workflow artifacts")
        return {
            "__canvas_type__": "array",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "bytes": value.tobytes().hex(),
        }
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"__canvas_type__": "float", "value": str(value)}
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    raise TypeError(f"Unsupported workflow artifact type: {type(value).__name__}")


def decode(value):
    """Restore only explicitly supported data types; never execute constructors."""
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("__canvas_type__")
    if kind == "array":
        return (
            np.frombuffer(bytes.fromhex(value["bytes"]), dtype=np.dtype(value["dtype"]))
            .copy()
            .reshape(value["shape"])
        )
    if kind == "float":
        return float(value["value"])
    if kind == "force_constants":
        from canvas.phonon.force_constants import StrictForceConstants

        if value.get("version") != "1.0":
            raise ValueError("Unsupported force constants artifact version")
        result = StrictForceConstants(**decode(value["fields"]))
        result._validate_and_opposite_map()
        if "derivative_method" in value:
            method = value["derivative_method"]
            if method not in ("finite_difference", "autodiff"):
                raise ValueError("Expected a resolved FC2 derivative method")
            result.derivative_method = method
        if type(value.get("asr_applied", False)) is not bool:
            raise ValueError("Expected boolean FC2 asr_applied metadata")
        if value.get("asr_applied", False):
            result._asr_applied = True
        return result
    if kind == "structure":
        if value.get("version") != "1.0":
            raise ValueError("Unsupported structure artifact version")
        result = Structure._from_native(
            lattice=decode(value["lattice"]),
            frac_coords=decode(value["frac_coords"]),
            elements=value["elements"],
            selective_mask=decode(value["selective_mask"]),
            pbc_dimension=value["pbc_dimension"],
            **({"pbc": value["pbc"]} if "pbc" in value else {}),
            comment=value["comment"],
            site_properties=decode(value["site_properties"]),
            info=decode(value["info"]),
            io_metadata=decode(value.get("io_metadata", {})),
        )
        if (
            result.num_atoms < 1
            or not np.isfinite(result.lattice).all()
            or not np.isfinite(result.frac_coords).all()
            or not np.isfinite(result.volume)
            or result.volume <= 1e-12
            or result.pbc_dimension not in range(4)
            or result.selective_mask.shape != (result.num_atoms, 3)
        ):
            raise ValueError("Invalid geometry or boundary state in structure artifact")
        velocities = decode(value["velocities"])
        if velocities is not None:
            velocities = np.asarray(velocities, dtype=float)
            if (
                velocities.shape != (result.num_atoms, 3)
                or not np.isfinite(velocities).all()
            ):
                raise ValueError("Invalid structure velocities")
            result.velocities = velocities
        return result
    if kind is not None:
        raise ValueError(f"Unknown artifact encoding: {kind}")
    return {key: decode(item) for key, item in value.items()}


def clone_structure(structure):
    """Copy geometry, boundary conditions, velocities and metadata independently."""
    return decode(encode(structure))




def save_artifact(path, outputs):
    """Save a task's immutable exported values with a format version."""
    atomic_write(path, {"artifact_version": "1.0", "outputs": encode(outputs)})
    return digest_file(path)


def load_artifact(path, expected_digest=None):
    """Read an artifact only after optional integrity verification."""
    if expected_digest and digest_file(path) != expected_digest:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("artifact_version") != "1.0":
        raise ValueError("Unsupported workflow artifact version")
    return decode(value["outputs"])
