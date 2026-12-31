"""Exact closest periodic images for row-vector cells and arbitrary PBC."""

import itertools

import numpy as np


def minimum_image(displacements, lattice, pbc=(True, True, True)):
    """Return Cartesian closest images, preserving every open direction.

    A QR sphere search solves the periodic closest-vector problem in at most
    three dimensions. Component rounding is used only for orthogonal bases.
    """
    cell = np.asarray(lattice, dtype=float)
    vectors = np.asarray(displacements, dtype=float)
    flags = np.asarray(pbc, dtype=bool)
    if (
        cell.shape != (3, 3)
        or flags.shape != (3,)
        or vectors.shape[-1:] != (3,)
        or not np.isfinite(cell).all()
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Expected finite Cartesian vectors, cell and three PBC flags")
    if not flags.any():
        return vectors.copy()
    basis = cell[flags]
    q, r = np.linalg.qr(basis.T, mode="reduced")
    if np.min(np.abs(np.diag(r))) < 1e-12:
        raise ValueError("Periodic lattice vectors must be linearly independent")
    flat = vectors.reshape(-1, 3)
    projected = flat @ q
    if np.allclose(r, np.diag(np.diag(r)), atol=1e-13, rtol=1e-13):
        shifts = np.rint(projected / np.diag(r))
        return (flat - shifts @ basis).reshape(vectors.shape)
    return _closest_images(flat, basis, q, r, projected).reshape(vectors.shape)


def _closest_images(flat, basis, q, r, projected=None):
    """Search the QR sphere using the caller's original tie and rounding rules."""
    legacy = projected is None
    slack = 1e-24 if legacy else 0.0
    tolerance = 1e-22 if legacy else 1e-13
    result = np.empty_like(flat)
    dimension = len(basis)
    for row, vector in enumerate(flat):
        target = vector @ q if legacy else projected[row]
        candidate = np.zeros(dimension, dtype=int)
        for index in range(dimension - 1, -1, -1):
            candidate[index] = round(
                (target[index] - r[index, index + 1 :] @ candidate[index + 1 :])
                / r[index, index]
            )
        best = candidate.copy()
        residual = target - r @ best
        best_norm = float(residual @ residual)

        def search(index, partial):
            nonlocal best, best_norm
            if index < 0:
                if partial < best_norm - slack:
                    best_norm, best = partial, candidate.copy()
                return
            remaining = (
                target[index] - r[index, index + 1 :] @ candidate[index + 1 :]
            )
            center = remaining / r[index, index]
            radius = np.sqrt(max(0.0, best_norm - partial) + slack) / abs(r[index, index])
            low, high = int(np.ceil(center - radius - 1e-12)), int(
                np.floor(center + radius + 1e-12)
            )
            for integer in sorted(range(low, high + 1), key=lambda n: abs(n - center)):
                candidate[index] = integer
                if legacy:
                    error = remaining - r[index, index] * integer
                    cost = partial + error * error
                else:
                    cost = partial + (r[index, index] * (integer - center)) ** 2
                if cost <= best_norm + tolerance:
                    search(index - 1, cost)

        search(dimension - 1, 0.0)
        result[row] = vector - best @ basis
    return result


def image_translations(lattice, pbc, cutoff, extent=1.0):
    """Enumerate all translations possibly within cutoff of wrapped positions."""
    cell = np.asarray(lattice, dtype=float)
    bounds = cutoff * np.linalg.norm(np.linalg.inv(cell), axis=0) + extent
    axes = [
        range(-int(np.ceil(b)), int(np.ceil(b)) + 1) if periodic else (0,)
        for b, periodic in zip(bounds, pbc)
    ]
    return np.asarray(list(itertools.product(*axes)), dtype=int)


class _PeriodicCell(np.ndarray):
    """Carry boundary flags through legacy geometry methods accepting only a cell."""

    def __array_finalize__(self, source):
        self.pbc = getattr(source, "pbc", (True, True, True))


def cell_with_pbc(lattice, pbc):
    """Attach PBC to a temporary cell view without changing legacy signatures."""
    cell = np.asarray(lattice, dtype=float).view(_PeriodicCell)
    cell.pbc = tuple(pbc)
    return cell


def axial_periodic_direction(lattice, pbc, fallback=2):
    """Resolve a Cartesian-aligned wire axis from actual boundary flags.

    A fallback preserves vacuum-box inputs whose file format declares all
    directions periodic. Rotated wires need a separate tensor-frame mapping.
    """
    flags = np.asarray(pbc, dtype=bool)
    axis = int(np.flatnonzero(flags)[0]) if flags.sum() == 1 else int(fallback)
    vector = np.asarray(lattice, dtype=float)[axis]
    transverse = np.delete(vector, axis)
    if np.linalg.norm(transverse) > 1e-10 * np.linalg.norm(vector):
        raise ValueError("Axial elasticity requires a Cartesian-aligned wire")
    return axis


def reduced_basis(lattice):
    """Return the Delaunay-reduced row basis and its unimodular mapping."""
    import spglib

    cell = np.asarray(lattice, dtype=float)
    basis = spglib.delaunay_reduce(cell, eps=1e-10)
    if basis is None:
        raise ValueError("Delaunay reduction did not converge")
    # Delaunay reduction in three dimensions yields a shortest independent basis.
    basis = basis[np.argsort(np.linalg.norm(basis, axis=1), kind="stable")]
    mapping = np.rint(basis @ np.linalg.inv(cell)).astype(np.int64)
    if abs(round(np.linalg.det(mapping))) != 1:
        raise ValueError("Expected a unimodular lattice mapping")
    if np.linalg.det(mapping) < 0:
        mapping[-1] *= -1
    return mapping @ cell, mapping
