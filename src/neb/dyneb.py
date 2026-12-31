"""Hold locally stationary images, reprojecting the entire band every step."""

import numpy as np


def advance(engine, coords, projected, mask=None, stresses=None):
    """Return updated coordinates and zero-based interior indices to evaluate."""
    active = np.ones(len(projected), dtype=bool)
    if engine.params["dyneb"]:
        forces = np.asarray(projected)
        atoms = forces if stresses is None else forces[:, :-2]
        active = np.linalg.norm(atoms, axis=2).max(axis=1) >= engine.force_tol
        if stresses is not None:
            active |= stresses >= engine.cell.tol
        # If all images are stationary, allow any pending climb gate to open.
        engine.optimizer.velocities[~active] = 0.
        forces = forces.copy()
        forces[~active] = 0.
        projected = forces
    updated = engine.optimizer.step(coords, projected, selective_mask=mask)
    for i in np.flatnonzero(~active):
        updated[i+1] = coords[i+1].copy()
    return updated, np.flatnonzero(active)
