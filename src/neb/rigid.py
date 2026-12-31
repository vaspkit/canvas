"""Rigid and internal Cartesian displacement spaces at stationary geometries."""

import numpy as np


def spaces(coords, masses, molecular):
    """Return orthonormal rigid and internal columns in sqrt(amu) Å space.

    Use unit masses for geometric displacements. At an isolated stationary
    point, rotations are e × (r_i - COM). Scaling by molecular radius makes
    the rank test independent of length units. A linear molecule has only
    two rotations and a single atom has none. Periodic cells do not rotate.
    """
    xyz = np.asarray(coords, float)
    weights = np.asarray(masses, float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Rigid projection requires positive finite masses")
    axes = np.eye(3)
    generators = np.tile(axes, (len(xyz), 1))
    if molecular and len(xyz) > 1:
        relative = xyz - xyz[0]
        relative -= np.average(relative, axis=0, weights=weights)
        radius = np.linalg.norm(relative, axis=1).max()
        if radius == 0:
            raise ValueError("Coincident molecular coordinates")
        rotations = np.cross(axes[:, None], relative / radius)
        generators = np.column_stack((generators, rotations.reshape(3, -1).T))
    generators *= np.repeat(np.sqrt(weights), 3)[:, None]
    vectors, singular, _ = np.linalg.svd(generators, full_matrices=True)
    rank = np.count_nonzero(singular > 1e-10 * singular[0])
    return vectors[:, :rank], vectors[:, rank:]


def stationary_basis(image, mask, default):
    """Keep constrained and periodic modes in their existing coordinate basis."""
    if np.any(image.pbc) or not np.all(mask):
        return default
    return spaces(image.cartesian_coords, np.ones(image.num_atoms), True)[1]
