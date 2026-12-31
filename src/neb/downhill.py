"""Trace both signs of a geometric instability into atom-labelled basins."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.crystor.fingerprint import same_structure

from .validation import relax_endpoint


def _matches(state, target):
    """Preserve site identity even for crystallographically equivalent basins."""
    if not np.allclose(state.lattice, target.lattice, atol=.01, rtol=1e-4):
        return False
    delta = state.cartesian_coords - target.cartesian_coords
    delta = minimum_image(delta, target.lattice, target.pbc)
    return bool(np.max(np.linalg.norm(delta, axis=1)) <= .05
                and same_structure(state, target, tolerance=.05))


def trace(engine, images, peak, direction):
    """Follow ±δ in Cartesian or joint Å coordinates, without mass weighting."""
    primary = _trace(engine, images, peak, direction, engine.params["downhill_step"])
    extra = engine.params.get("downhill_steps", [])
    if extra:
        checks = [_trace(engine, images, peak, direction, d) for d in extra]
        primary["checks"] = checks
        if primary["status"] == "connected":
            for trial in checks:
                matches = trial["branches"][0].get("matches")
                if (trial["status"] != "connected"
                        or matches != primary["branches"][0]["matches"]):
                    primary["status"] = "amplitude_sensitive"
                    break
    return primary


def _trace(engine, images, peak, direction, amplitude):
    i = peak["image"]
    limits = [peak["left_minimum"], peak["right_minimum"]]
    rows = []
    for sign in (-1, 1):
        state = images[i].copy()
        q = engine.band_coordinates[i] if engine.cell else state.cartesian_coords
        moved = q + sign * amplitude * direction.reshape(q.shape)
        if engine.cell:
            state = engine.cell.image(engine.initial_structure, moved)
        else:
            state.cartesian_coords = moved
        try:
            final = relax_endpoint(state, engine.potential, engine.params)
        except RuntimeError as exc:
            rows.append(dict(sign=sign, error=str(exc)))
            continue
        candidates = [j for j in limits if _matches(final, images[j])]
        if len(candidates) > 1 and not engine.cell and not engine.params["use_mic"]:
            # Explicit winding can connect the same site in different cells.
            # Keep only endpoints reached in the unwrapped Cartesian frame.
            # A wrapped optimizer ending twice at one site still fails below.
            candidates = [
                j for j in candidates
                if np.max(np.linalg.norm(
                    final.cartesian_coords - images[j].cartesian_coords, axis=1
                )) <= .05
            ]
        rows.append(dict(
            sign=sign, matches=candidates,
            energy_eV=engine._evaluate_structure(final)[0],
            positions_A=final.cartesian_coords.tolist(),
            lattice_A=final.lattice.tolist(), elements=list(final.elements),
            pbc=np.asarray(final.pbc).tolist(),
        ))
    matches = [row.get("matches", []) for row in rows]
    if any("error" in row for row in rows):
        status = "relaxation_failed"
    elif any(len(m) != 1 for m in matches):
        status = "unmatched_or_ambiguous"
    elif matches[0] == matches[1]:
        status = "same_basin"
    else:
        status = "connected"
    return dict(status=status, branches=rows, amplitude_A=amplitude)
