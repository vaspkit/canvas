"""Scientific annotations and source identity for archived plot data."""

import hashlib
import json
from pathlib import Path
import re

from canvas.io.json_files import digest_file, read_json


def quantity_metadata(task, fields, units):
    """Annotate known result quantities without assuming bulk periodicity."""
    dimension = fields.get("dimension")
    if dimension not in (0, 1, 2, 3) or isinstance(dimension, bool):
        dimension = None
    extra = {}
    if task in ("single_point", "sp", "energy", "forces"):
        extra = {
            "energy": dict(normalization="structure total", energy_zero="potential"),
            "forces": dict(basis="Cartesian", component_order=["x", "y", "z"],
                           normalization="per atom"),
            "stress": dict(basis="Cartesian", component_order=[
                ["xx", "xy", "xz"], ["yx", "yy", "yz"], ["zx", "zy", "zz"]
            ], normalization="cell volume", sign="tension positive"),
        }
    elif task == "phonon":
        extra = {
            "q_coords_frac": dict(basis="reciprocal lattice",
                                  component_order=["b1", "b2", "b3"]),
            "q_coords_cart": dict(basis="Cartesian reciprocal",
                                  component_order=["x", "y", "z"]),
            "velocities": dict(basis="Cartesian", component_order=["x", "y", "z"]),
            "total_dos": dict(normalization="modes per primitive cell"),
            "pdos_atoms": dict(normalization="projected modes per primitive cell"),
            "bands": dict(normalization="cyclic frequency, signed imaginary modes"),
        }
    elif task == "qha":
        extra = {key: dict(normalization="reference cell", energy_zero="potential")
                 for key in ("helmholtz_f", "gibbs_g", "raw_e_cold", "fv_surface")}
        for key in ("v0_t", "raw_volumes"):
            extra[key] = dict(normalization="reference cell")
        for key in ("cv", "cp"):
            extra[key] = dict(normalization="mole of reference cells")
        extra["alpha_l"] = dict(normalization="equivalent isotropic linear")
    elif task == "neb":
        extra = {name: dict(energy_zero="final" if name == "reverse_barrier"
                            else "initial", normalization="system") for name in units}
    elif task == "eos":
        extra = {name: dict(normalization="cell", energy_zero="potential")
                 for name in ("e0_ev", "raw_energies")}
    result = {}
    for name, unit in units.items():
        if name in fields:
            record = dict(unit=unit, dimension=dimension, basis=None,
                          component_order=None, normalization=None, energy_zero=None)
            record.update(extra.get(name, {}))
            result[name] = record
    return result


def axis_unit(label):
    """Return the literal trailing unit annotation, preserving math markup."""
    match = re.search(r"(?:^|\s)(?:\(([^()]+)\)|\[([^\[\]]+)\])\s*$", label)
    return (match[1] or match[2]).strip() if match else None


def metadata_digest(scene):
    """Bind labels, artist/point ordering, interpolation and array identities."""
    payload = {k: v for k, v in scene.items() if k != "metadata_sha256"}
    content = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def verify_sources(scene, archive, receipt=None, config=None):
    """Check metadata and optional originating receipt before drawing."""
    if "metadata_sha256" in scene or "samples" in scene:
        if metadata_digest(scene) != scene.get("metadata_sha256"):
            raise ValueError("Plot metadata checksum mismatch (axis units, legend or data)")
    if config is not None:
        for spec in scene["axes"]:
            for name in ("x", "y"):
                label = config[f"{name}_label"]
                if label and axis_unit(label) != axis_unit(spec[f"{name}label"]):
                    raise ValueError(
                        f"Replot {name}_label changes the archived axis unit. "
                        "Keep the original unit or convert the source data first."
                    )
    if receipt is None:
        return
    receipt = Path(receipt).resolve()
    root = receipt.parent
    document = read_json(receipt)
    data = document.get("data", document)
    if "tasks_sha256" in data:
        if metadata_digest({"tasks": data.get("tasks")}) != data["tasks_sha256"]:
            raise ValueError("Original task metadata checksum mismatch in plot_receipt")
    rows = [row for row in data.get("plots", []) if row.get("data")
            and (root / row["data"]).resolve() == archive.resolve()]
    if len(rows) != 1:
        raise ValueError("Expected exactly one matching plot archive in plot_receipt")
    row = rows[0]
    if not row.get("data_sha256") or not row.get("arrays_sha256"):
        raise ValueError("plot_receipt lacks plot checksums. Supply the original "
                         "verified receipt or omit plot_receipt for legacy archives.")
    if (digest_file(archive) != row["data_sha256"]
            or (root / row["arrays"]).resolve() != (archive.parent / scene["arrays"]).resolve()
            or row["arrays_sha256"] != scene.get("arrays_sha256")):
        raise ValueError("Plot archive or array identity differs from plot_receipt")
    if data.get("array_file"):
        if digest_file(root / data["array_file"]) != data.get("array_sha256"):
            raise ValueError("Original result array checksum mismatch in plot_receipt")
