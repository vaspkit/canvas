"""Fixed-path energy disagreement and active-learning handoff."""

from pathlib import Path

import numpy as np

from canvas.core.structure import write_extxyz
from canvas.io.checkpoint import atomic_dump_json


def _path_energies(images, models):
    """Total energies in eV with axes (member, ordered image)."""
    energies = np.array([
        [m.compute(x.copy(), compute_forces=False, compute_stress=False)[0]
         for x in images] for m in models
    ], float)
    if not np.isfinite(energies).all():
        raise ValueError("Nonfinite committee energy")
    return energies


def screen_path(images, model_paths, prefix, *, threshold_ev, dataset_type="default",
                device="cpu", dtype="float64"):
    """Evaluate fixed images with distinct MACE models on a common head.

    E[m,i] is the total energy (eV) of image i from member m. Subtract
    each model's own endpoint before calculating ensemble spreads. The
    activation energy is max_i E[m,i] minus the endpoint, so members may
    have different peak indices. Report sample SD, not error bars on the
    true barrier. No relaxation, stress work, or vibrational correction.

    Export interior images above threshold (either direction) for offline
    active-learning selection. Indices are zero based. An empty selection
    has no trajectory. Refuse an existing report or trajectory.
    """
    from canvas.active_learning.engine import _load_committee
    from canvas.potentials.precision import resolve_dtype

    images = list(images)
    if len(images) < 3 or not np.isfinite(threshold_ev) or threshold_ev < 0:
        raise ValueError("Need endpoints, interior images and a finite threshold >= 0")
    first = images[0]
    for image in images[1:]:
        if (list(image.elements) != list(first.elements)
                or not np.array_equal(image.pbc, first.pbc)
                or not np.array_equal(image.lattice, first.lattice)):
            raise ValueError("Require fixed cell, species order and PBC")
    report = Path(f"{prefix}_committee.json")
    trajectory = Path(f"{prefix}_uncertain.extxyz")
    if report.exists() or trajectory.exists():
        raise FileExistsError("Choose a new committee output prefix")
    if isinstance(model_paths, (str, Path)):
        raise ValueError("Supply separate model files")
    paths = [str(Path(x).expanduser().resolve(strict=True)) for x in model_paths]
    if len(paths) < 2 or not isinstance(dataset_type, str) or not dataset_type.strip():
        raise ValueError("Require two or more models on a common prediction head")
    params = dict(model_paths=paths, dataset_type=dataset_type, device=device,
                  dtype=resolve_dtype(dtype, "float64"), accepted_committee=None)
    models, hashes = _load_committee(params)
    energies = _path_energies(images, models)
    out = dict(model_sha256=list(hashes), dataset_type=dataset_type,
               device=device, dtype=params["dtype"], threshold_eV=threshold_ev,
               energies_eV=energies.tolist(), peak_indices=energies.argmax(1).tolist())
    selected = np.zeros(len(images), bool)
    for label, endpoint in (("forward", 0), ("reverse", -1)):
        relative = energies-energies[:, endpoint, None]
        barriers = relative.max(axis=1)
        spread = relative.std(axis=0, ddof=1)
        selected |= spread > threshold_ev
        out[label] = dict(barriers_eV=barriers.tolist(),
                          mean_eV=float(barriers.mean()),
                          sd_eV=float(barriers.std(ddof=1)),
                          profile_sd_eV=spread.tolist())
    selected[[0, -1]] = False
    ids = np.flatnonzero(selected).tolist()
    out.update(image_indices=ids, trajectories=[str(trajectory)] if ids else [])
    if ids:
        write_extxyz(str(trajectory), [images[i] for i in ids])
    atomic_dump_json(out, report)
    return out
