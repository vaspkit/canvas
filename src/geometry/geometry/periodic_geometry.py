"""Scientific implementation for geometry: periodic_geometry; no HTTP or workspace state."""

from __future__ import annotations

import itertools

import numpy as np


def minimum_image(displacements, lattice):
    """Function: Solve the closest-lattice-vector problem by sphere decoding.

    Args:
        displacements (array-like): Cartesian vectors with a trailing spatial axis.
        lattice (array-like): Independent periodic basis rows in that space.
    Returns:
        numpy.ndarray: Closest Cartesian images, including nonperiodic components.
    Usage:
        >>> minimum_image([[1.9, 0., 0.]], np.eye(3) * 2).round(1)
        array([[-0.1,  0. ,  0. ]])
    """
    vectors = np.asarray(displacements, dtype=float)
    basis = np.asarray(lattice, dtype=float)
    metric = basis @ basis.T
    diagonal = np.diag(metric)
    if np.all(diagonal > 1e-24) and np.array_equal(metric, np.diag(diagonal)):
        coefficients = (vectors @ basis.T) / diagonal
        return vectors - np.rint(coefficients) @ basis
    q_matrix, r_matrix = np.linalg.qr(basis.T, mode="reduced")
    rank = len(basis)
    if np.any(np.abs(np.diag(r_matrix)) < 1e-12):
        raise ValueError("Periodic lattice vectors must be independent.")
    from canvas.core.geometry import _closest_images

    flat = vectors.reshape(-1, basis.shape[1])
    return _closest_images(flat, basis, q_matrix, r_matrix).reshape(vectors.shape)


def unwrap_layer(structure):
    """Function: Unwrap a slab by cutting its largest fractional c-axis gap.

    Args:
        structure (Structure): Slab with periodic row lattice vectors.
    Returns:
        numpy.ndarray: Cartesian coordinates preserving the slab across c images.
    Usage:
        unwrap_layer(structure)
    """
    fractional = structure.frac_coords.copy()
    heights = fractional[:, 2] % 1.0
    ordered = np.sort(heights)
    gaps = np.diff(np.r_[ordered, ordered[0] + 1.0])
    start = ordered[(int(np.argmax(gaps)) + 1) % len(ordered)]
    fractional[:, 2] = start + (heights - start) % 1.0
    return fractional @ structure.lattice_vectors


def minimum_separation(structure):
    """Function: Find the shortest interatomic or self-image separation.

    Args:
        structure (Structure): Periodic structure to inspect.
    Returns:
        float: Minimum separation, including nonzero periodic self images.
    Usage:
        minimum_separation(structure)
    """
    lattice = structure.lattice_vectors
    # A shortest lattice vector is no longer than the shortest basis vector.
    bound = float(np.linalg.norm(lattice, axis=1).min())
    limits = np.ceil(bound * np.linalg.norm(np.linalg.inv(lattice), axis=0)).astype(int)
    shifts = np.array(
        list(itertools.product(*(range(-size, size + 1) for size in limits)))
    )
    nonzero = np.any(shifts != 0, axis=1)
    closest = float(np.linalg.norm(shifts[nonzero] @ lattice, axis=1).min())
    positions = structure.cart_coords
    for index, position in enumerate(positions[:-1]):
        delta = minimum_image(positions[index + 1 :] - position, lattice)
        closest = min(closest, float(np.linalg.norm(delta, axis=1).min()))
    return closest


def nearest_periodic_vector(
    displacement, lattice, pbc=(True, True, True), *, exclude_zero=False
):
    """Function: Resolve exact nearest images with browser-compatible tie ordering.

    Args:
        displacement: Cartesian three-vector in angstroms.
        lattice: Full row basis; pbc selects translated directions.
        exclude_zero: Distinct images of one source use nonzero separation.
    Returns:
        numpy.ndarray: Shortest Cartesian vector, with deterministic image ties.
    Usage:
        vector = nearest_periodic_vector([9, 0, 0], np.eye(3) * 10)
    """
    delta, lattice = np.asarray(displacement, float), np.asarray(lattice, float)
    pbc = np.asarray(pbc, bool)
    if not pbc.any() or abs(np.linalg.det(lattice)) < 1e-12:
        return delta.copy()
    inverse = np.linalg.inv(lattice)
    frac = delta @ inverse
    initial = np.where(pbc, np.floor(frac + 0.5), 0)
    best = delta - initial @ lattice
    if exclude_zero and best @ best < 1e-12:
        best = delta.copy()
    # Reuse the canonical closest-lattice-vector solver for the certified bound.
    exact = minimum_image(delta, lattice[pbc])
    radius = np.linalg.norm(best if exclude_zero else exact)
    if not exclude_zero and best @ best <= exact @ exact + 1e-12:
        return best
    extent = radius * np.linalg.norm(inverse, axis=0) + 1e-9
    lower = np.where(pbc, np.ceil(frac - extent), 0).astype(int)
    upper = np.where(pbc, np.floor(frac + extent), 0).astype(int)
    for image in itertools.product(
        *(range(lo, hi + 1) for lo, hi in zip(lower, upper))
    ):
        candidate = delta - np.asarray(image) @ lattice
        squared = candidate @ candidate
        if (not exclude_zero or squared > 1e-12) and squared < best @ best - 1e-12:
            best = candidate
    return best
