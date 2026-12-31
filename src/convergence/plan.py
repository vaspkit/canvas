"""Joint refinement, reuse of completed trials and recommendation export."""

import hashlib
import json
from itertools import islice, product
from pathlib import Path

import numpy as np

from canvas.io.checkpoint import atomic_dump_json, calculation_identity


def expanded(name, value, pbc):
    """Expand scalar meshes on periodic axes only."""
    if name in ("supercell_matrix", "qpoint_mesh") and type(value) is int:
        return [value if periodic else 1 for periodic in pbc]
    return value


def settings_for(p, pbc):
    """Iterate the Cartesian grid in input order without materializing its tail."""
    axes = {p["scan_parameter"]: p["scan_values"], **p["scan_axes"]}
    for key, values in axes.items():
        concrete = [expanded(key, x, pbc) for x in values]
        if any(x in concrete[:i] for i, x in enumerate(concrete)):
            raise ValueError("Duplicate mesh after periodic-axis expansion.")
    for values in islice(product(*axes.values()), p["scan_budget"] or None):
        yield dict(zip(axes, values))


def joint_window(p, rows, complete):
    """Require every point in the finest rectangular suffix to agree."""
    if not complete:
        for row in rows:
            row["stable"] = False
        return "budget_exhausted", None
    axes = [p["scan_values"], *p["scan_axes"].values()]
    shape = tuple(map(len, axes))
    means = np.array([r["mean"] for r in rows]).reshape(shape)
    half = np.array([r["half_width_95"] or 0.0 for r in rows]).reshape(shape)

    def suffix_max(x):
        for i in range(x.ndim):
            x = np.flip(np.maximum.accumulate(np.flip(x, i), axis=i), i)
        return x

    span = suffix_max(means + half) + suffix_max(half - means)
    limit = p["absolute_tolerance"] + p["relative_tolerance"] * suffix_max(abs(means))
    eligible = tuple(slice(0, max(0, n - p["stable_steps"])) for n in shape)
    for row in rows:
        row["stable"] = False
    candidates = np.argwhere((span <= limit)[eligible])
    for index in candidates:
        rows[np.ravel_multi_index(tuple(index), shape)]["stable"] = True
    if not len(candidates):
        return "unresolved", None
    best = min(candidates, key=lambda idx: sum(idx))
    return "stable", int(np.ravel_multi_index(tuple(best), shape))


def midpoint(p, rows, integer):
    """Bisect the largest unresolved scalar jump, preserving input order."""
    candidates = []
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        x, y = a["setting"], b["setting"]
        mid = x / 2 + y / 2
        if integer:
            mid = int(mid)
        scale = max(abs(a["mean"]), abs(b["mean"]))
        excess = (
            abs(a["mean"] - b["mean"])
            - p["absolute_tolerance"]
            - p["relative_tolerance"] * scale
        )
        if excess > 0 and min(x, y) < mid < max(x, y):
            candidates.append((excess, i + 1, mid))
    return max(candidates) if candidates else None


def code_digest():
    """Invalidate cached scalar observations after package code changes."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*.py")):
        if "tests" not in file.parts:
            digest.update(str(file.relative_to(root)).encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def observe(folder, task, structure, potential, options, field, digest, run):
    """Only reuse a finite, intact observation for an identical native run."""
    if digest is None:
        return run()
    from canvas.potentials import (
        EAMPotential, LennardJonesPotential, SWPotential, TersoffPotential,
    )

    if type(potential) not in (
        EAMPotential, LennardJonesPotential, SWPotential, TersoffPotential
    ):
        from canvas.potentials.mlip.mace import MACEPotential

        if type(potential) is not MACEPotential:
            raise ValueError(
                "reuse_trials requires a native LJ, EAM, SW, Tersoff or MACE potential."
            )
    from canvas.potentials import check_potential

    check_potential(potential, structure)
    signature = calculation_identity(
        structure,
        potential,
        dict(
            options,
            observation=field,
            source_hash=digest,
            velocities=getattr(structure, "velocities", None),
            masses=structure.masses,
            tables=getattr(potential, "_model_identities", {}),
        ),
        task,
    )
    path = folder / "observation.json"

    def checksum(value, profile):
        payload = json.dumps([signature, value.hex(), profile], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    if path.is_file():
        record = json.loads(path.read_text())
        value = record.get("value")
        profile = record.get("profile")
        if (
            record.get("identity") == signature
            and type(value) is float
            and np.isfinite(value)
            and record.get("digest") == checksum(value, profile)
        ):
            print(f"Reused {path}")
            return value if profile is None else (value, profile)
    observation = run()
    value, profile = observation if isinstance(observation, tuple) else (observation, None)
    if np.isfinite(value):
        atomic_dump_json(
            dict(identity=signature, value=value, profile=profile,
                 digest=checksum(value, profile)), path
        )
    return observation
