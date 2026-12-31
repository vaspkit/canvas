"""Shared half-neighbor search for row-vector cells, with Cartesian displacements."""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from canvas.core import _native


def _zero_pairs(tree, radius, self_interaction):
    i, j = tree.query_pairs(radius, output_type="ndarray").T
    if self_interaction:
        diagonal = np.arange(tree.n)
        i, j = np.concatenate((i, diagonal)), np.concatenate((j, diagonal))
    return i, j


def _image_pairs(xyz, cell, pbc, radius, ordered, self_interaction):
    """Search the positive half of the translation lattice, including self images."""
    basis = cell[pbc]
    if np.linalg.matrix_rank(basis) != len(basis):
        raise ValueError("Periodic lattice vectors must be independent.")
    dual = np.linalg.pinv(basis)
    wrap = np.zeros(xyz.shape, dtype=int)
    wrap[:, pbc] = -np.floor(xyz @ dual).astype(int)
    pos = xyz + wrap @ cell
    extent = np.zeros(3, dtype=int)
    extent[pbc] = np.ceil(radius * np.linalg.norm(dual, axis=0)).astype(int)
    span = np.ptp(pos, axis=0)
    tree = cKDTree(pos)
    parts = []
    for image in product(*(range(-n, n + 1) for n in extent)):
        if image < (0, 0, 0):
            continue
        translation = image @ cell
        gap = np.maximum(abs(translation) - span, 0.)
        if gap @ gap > radius**2:
            continue
        if image == (0, 0, 0):
            i, j = _zero_pairs(tree, radius, self_interaction)
        else:
            other = cKDTree(pos + translation)
            pairs = tree.sparse_distance_matrix(other, radius, output_type="ndarray")
            i, j = pairs["i"], pairs["j"]
        if ordered:
            order = np.lexsort((j, i))
            i, j = i[order], j[order]
        parts.append((i, j, image + wrap[j] - wrap[i]))
    i, j, shifts = (np.concatenate(items) for items in zip(*parts))
    return i, j, shifts, xyz[j] - xyz[i] + shifts @ cell


def half_neighbors(positions, lattice, pbc, cutoffs, *, ordered=False, self_interaction=False):
    """Return i, j, S, D, d with D = xyz[j] - xyz[i] + S @ lattice.

    A scalar is a pair cutoff. Arrays give atomic radii, summed per pair.
    Ordered lists preserve the MD half-list convention in the wrapped cell:
    i < j for distinct sites in the zero image, then lexicographically positive images.
    """
    xyz = np.asarray(positions, dtype=float)
    cell = np.asarray(lattice, dtype=float)
    flags = np.asarray(pbc, dtype=bool)
    if not len(xyz):
        empty = np.empty(0, dtype=int)
        return empty, empty.copy(), np.empty((0, 3), int), np.empty((0, 3)), np.empty(0)

    scalar = np.isscalar(cutoffs)
    if not scalar:
        cutoffs = np.asarray(cutoffs, dtype=float)
    cutoff = float(cutoffs) if scalar else 2. * cutoffs.max()
    radius = cutoff * (1. + 1e-12)
    lengths = np.diag(cell)
    periodic_box = (flags.all() and np.array_equal(cell, np.diag(lengths))
                    and 2. * cutoff < lengths.min())
    if not flags.any() or periodic_box:
        if periodic_box:
            wrapped = xyz % lengths
            wrapped[wrapped >= lengths] = 0.
            tree = cKDTree(wrapped, boxsize=lengths)
        else:
            tree = cKDTree(xyz)
        i, j = _zero_pairs(tree, radius, self_interaction)
        dr = xyz[j] - xyz[i]
        if periodic_box:
            shifts = -np.rint(dr / lengths).astype(int)
            dr += shifts * lengths
        else:
            shifts = np.zeros(dr.shape, dtype=int)
        if ordered:
            if periodic_box:
                # Orient cross-boundary pairs as in the explicit image search.
                wrap = -np.floor(xyz @ np.linalg.pinv(cell)).astype(int)
                image = shifts - wrap[j] + wrap[i]
                # Each wrapped image coordinate is -1, 0 or 1 (balanced ternary).
                code = image @ np.array([9, 3, 1])
                reverse = code < 0
                i[reverse], j[reverse] = j[reverse], i[reverse]
                shifts[reverse] *= -1
                dr[reverse] *= -1
                order = np.lexsort((j, i, abs(code)))
            else:
                order = np.lexsort((j, i))
            i, j, shifts, dr = i[order], j[order], shifts[order], dr[order]
    else:
        i, j, shifts, dr = _image_pairs(xyz, cell, flags, radius, ordered, self_interaction)

    r2 = np.einsum("ij,ij->i", dr, dr)
    if scalar:
        keep = r2 < cutoff**2
        distances = np.sqrt(r2 if keep.all() else r2[keep])
    else:
        distances = np.sqrt(r2)
        keep = distances < cutoffs[i] + cutoffs[j]
        if not keep.all():
            distances = distances[keep]
    if not keep.all():
        i, j, shifts, dr = i[keep], j[keep], shifts[keep], dr[keep]
    return i, j, shifts, dr, distances


def directed_neighbors(struct, cutoff):
    """Expand a half list without changing edge order or dropping self images."""
    i, j, image, dr, distances = half_neighbors(
        struct.cartesian_coords, struct.lattice, struct.pbc, cutoff
    )
    if np.any(distances <= 0):
        raise ValueError("Coincident sites in periodic graph")
    return (
        np.r_[i, j],
        np.r_[j, i],
        np.concatenate([image, -image]).reshape(-1, 3),
        np.vstack((dr, -dr)).reshape(-1, 3),
    )


def buffered_neighbors(struct, cutoff, cache):
    """Reuse image shifts within a 0.30 Å skin while the cell is fixed."""
    xyz = np.asarray(struct.cartesian_coords, dtype=float)
    cell = np.asarray(struct.lattice, dtype=float)
    flags = tuple(struct.pbc)
    skin = 0.30
    if not np.isfinite(xyz).all() or not np.isfinite(cell).all():
        raise ValueError("Expected finite coordinates and lattice vectors")
    if cache is not None:
        radius, origin, lattice, pbc, i, j, shifts = cache
        if (
            radius == cutoff
            and flags == pbc
            and np.array_equal(cell, lattice)
            and origin.shape == xyz.shape
            and np.all(np.sum((xyz - origin) ** 2, axis=1) <= (skin / 2) ** 2)
        ):
            native = _native.select("images", len(i) >= 16384)
            if (native and xyz.shape == (len(xyz), 3) and i.ndim == 1
                    and i.shape == j.shape and shifts.shape == (len(i), 3)
                    and cell.shape == (3, 3) and i.dtype == j.dtype == np.int64):
                dr = np.empty((len(i), 3))
                native(len(i), len(xyz), np.ascontiguousarray(xyz),
                       np.ascontiguousarray(i), np.ascontiguousarray(j),
                       shifts @ cell, dr)
                return cache, i, j, dr
            return cache, i, j, xyz[j] - xyz[i] + shifts @ cell
    i, j, shifts, dr, _ = half_neighbors(xyz, cell, flags, cutoff + skin)
    cache = (cutoff, xyz.copy(), cell.copy(), flags, i, j, shifts)
    return cache, i, j, dr
