"""Read-only checks of the evaluated structure and resolved model metadata."""

import hashlib
import json
import platform
import sys

import numpy as np

from canvas.settings import __version__


def structure_checks(structure, dimension=None):
    """Screen periodic contacts without inferring dimensionality from vacuum."""
    from canvas.core.neighborlist import half_neighbors

    if structure is None or not getattr(structure, "num_atoms", 0):
        return {"geometry": {"status": "NOT_CHECKED"}}
    cell = np.asarray(structure.lattice, float)
    xyz = np.asarray(structure.cartesian_coords, float)
    pbc = np.asarray(structure.pbc, bool)
    valid = (
        np.isfinite(cell).all()
        and np.isfinite(xyz).all()
        and np.linalg.matrix_rank(cell) == 3
    )
    checks = {
        "geometry": dict(
            status="PASS" if valid else "FAIL", atoms=len(xyz), pbc=pbc.tolist()
        ),
    }
    observed = int(pbc.sum())
    checks["periodicity"] = dict(status="PASS", observed=observed)
    if dimension is not None and int(dimension) != observed:
        checks["periodicity"].update(status="WARNING", declared=int(dimension))
    if not valid:
        return checks
    # A short contact is a warning, not a universal chemical bond criterion.
    import periodictable

    radii = {}
    for element in set(structure.elements):
        atom = getattr(periodictable, element, None)
        radii[element] = getattr(atom, "covalent_radius", None) or 0.0
    limits = np.array([0.5 * radii[e] for e in structure.elements])
    cutoff = max(1e-8, 2 * limits.max())
    # Bound periodic image enumeration for nearly collapsed or very skew cells.
    repeats = np.ceil(cutoff * np.linalg.norm(np.linalg.inv(cell), axis=0))
    if np.prod(2 * repeats[pbc] + 1) > 4096:
        checks["contacts"] = dict(status="WARNING", reason="Check cell conditioning.")
        return checks
    i, j, shifts, _, distances = half_neighbors(xyz, cell, pbc, cutoff)
    overlap = distances < 1e-8
    close = distances < limits[i] + limits[j]
    checks["overlap"] = dict(
        status="FAIL" if overlap.any() else "PASS",
        count=int(overlap.sum()),
        limit_angstrom=1e-8,
    )
    entry = dict(
        status="PASS" if all(radii.values()) else "NOT_CHECKED",
        criterion="distance < half the sum of covalent radii",
    )
    if close.any() or overlap.any():
        k = int(np.argmin(np.where(close | overlap, distances, np.inf)))
        # A boundary atom may wrap into either adjacent image after rotation.
        # Reverse the shift with the pair so r[j] - r[i] + shift @ cell
        # describes the same undirected contact in the supplied coordinates.
        a, b = int(i[k]), int(j[k])
        entry.update(
            status="WARNING",
            pair=[min(a, b), max(a, b)],
            shift=(shifts[k] if a <= b else -shifts[k]).tolist(),
            distance_angstrom=float(distances[k]),
        )
    checks["short_contacts"] = entry
    return checks


def prepare_inputs(task, structure, params):
    """Snapshot inputs before a solver can change the working structure."""
    from canvas.io.checkpoint import calculation_identity

    import scipy

    evidence = dict(
        scipy=scipy.__version__,
        canvas=__version__,
        python=sys.version.split()[0],
        numpy=np.__version__,
        platform=sys.platform,
        machine=platform.machine(),
        task=task,
    )
    try:
        config = dict(params)
        if structure is not None:
            config["masses"] = getattr(structure, "masses", None)
            config["velocities"] = getattr(structure, "velocities", None)
        evidence["input_sha256"] = calculation_identity(structure, None, config, task)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        evidence["input_hash_unavailable"] = str(exc)
    checks = structure_checks(structure, params.get("pbc_dimension"))
    return checks, evidence


def model_checks(info):
    """Separate known element coverage and execution precision from extrapolation."""
    if not info:
        return {
            "model": dict(status="NOT_CHECKED", reason="No resolved model metadata.")
        }
    if info.get("members"):
        return {
            f"member_{i}.{key}": value
            for i, member in enumerate(info["members"])
            for key, value in model_checks(member).items()
        }
    elements, supported = info.get("elements"), info.get("supported_elements")
    missing = sorted(set(elements or ()) - set(supported or ()))
    known = bool(elements) and supported is not None
    settings = info.get("settings", {})
    heads = settings.get("available_heads") or []
    head = info.get("head")
    dtype = info.get("precision")
    checkpoint = settings.get("checkpoint_precision")
    checks = {
        "element_coverage": dict(
            status=("FAIL" if missing else "PASS") if known else "NOT_CHECKED",
            missing=missing if known else None,
        ),
        "precision": dict(status="NOT_CHECKED", inference=dtype, checkpoint=checkpoint),
        "training_domain": dict(
            status="NOT_CHECKED",
            declared=info.get("validity_range"),
            reason="Coverage of the physical state is unverified.",
        ),
    }
    if heads or head is not None:
        checks["model_head"] = dict(
            status=("PASS" if head in heads else "FAIL") if heads else "NOT_CHECKED",
            selected=head,
            available=heads,
        )
    if dtype and checkpoint and checkpoint != "unknown":
        same = str(dtype).removeprefix("torch.") == str(checkpoint).removeprefix(
            "torch."
        )
        checks["precision"]["status"] = "PASS" if same else "WARNING"
    return checks


def provenance_model(info):
    """Return stable model identifiers, without exposing local paths."""
    if not info:
        return {}
    if info.get("members"):
        return dict(
            backend=info["backend"],
            inner_a=info.get("inner_a"),
            outer_a=info.get("outer_a"),
            members=[provenance_model(m) for m in info["members"]],
        )
    identity = {
        k: info.get(k)
        for k in (
            "backend",
            "files",
            "head",
            "precision",
            "settings",
            "cutoff_a",
        )
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(
        model_metadata_sha256=digest,
        backend=info.get("backend"),
        device=info.get("device"),
        files=info.get("files", {}),
        precision=info.get("precision"),
        head=info.get("head"),
    )
