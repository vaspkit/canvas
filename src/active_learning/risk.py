"""Read immutable risk snapshots as unlabeled acquisition candidates."""

from pathlib import Path

import numpy as np

from canvas.io.extxyz import read_frames
from canvas.workflow.schema import read_json


def risk_frame(path):
    """Reconstruct the original ordered Cartesian rows r = s @ H in angstrom."""
    from canvas.io.risk import SCREENED_SCANS

    item = read_json(path)
    if (
        item.get("task") not in SCREENED_SCANS | {"md", "relax", "neb", "ssneb"}
        or not item.get("triggers")
        or not item.get("model_identity")
    ):
        raise ValueError(f"Expected a monitored calculation risk record: {path}")
    elements = item["elements"]
    n = len(elements)
    lattice = np.asarray(item["lattice_a"], float)
    fractional = np.asarray(item["frac_coords"], float)
    mask = np.asarray(item["selective_mask"])
    pbc = np.asarray(item["pbc"])
    ids = item["atom_ids"]
    if (
        not n
        or len(ids) != n
        or len(set(ids)) != n
        or mask.shape != (n, 3)
        or mask.dtype != bool
        or pbc.shape != (3,)
        or pbc.dtype != bool
        or lattice.shape != (3, 3)
        or abs(np.linalg.det(lattice)) < 1e-12
        or fractional.shape != (n, 3)
        or not np.isfinite(fractional).all()
        or not np.isfinite(lattice).all()
    ):
        raise ValueError(f"Invalid risk geometry or atom mapping: {path}")
    return dict(
        lattice=lattice,
        positions=fractional @ lattice,
        elements=elements,
        pbc=pbc,
        properties={"selective_mask": mask},
        info={"step": item["step"], "task": item["task"]},
    )


def pool_frames(path):
    """Use geometry only. The retained committee must recompute disagreement."""
    if Path(path).suffix.lower() == ".json":
        yield risk_frame(path)
    else:
        yield from read_frames(path)


def risk_paths(config, base):
    """Resolve named snapshots or the current contents of a risk directory."""
    values = config.get("risk_files", [])
    if not isinstance(values, list) or ("risk_files" in config and not values):
        raise ValueError("risk_files must be a nonempty list of paths")
    files = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid risk_files path")
        path = (base / Path(value).expanduser()).resolve(strict=True)
        paths = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not paths or any(p.suffix.lower() != ".json" for p in paths):
            raise ValueError(f"No risk JSON snapshots in {path}")
        files.extend(p.resolve(strict=True) for p in paths)
    return list(dict.fromkeys(files))
