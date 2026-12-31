"""Unique lattice-site pairs for MC, without periodic image multiplicity."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.neighborlist import half_neighbors


def site_edges(structure, pbc, cutoff, *, fractional_roundtrip=True):
    """Return ordered i < j pairs, Cartesian i minus j vectors and distances.

    KMC uses the direct Cartesian image for jumps. Other MC paths preserve
    their fractional round trip for comparisons exactly on a shell boundary.
    """
    frac = structure.frac_coords
    cell = structure.lattice
    if len(frac) < 2 or cutoff <= 0 or np.isnan(cutoff):
        return np.empty((0, 2), dtype=int), np.empty((0, 3)), np.empty(0)

    # Limit image enumeration for cutoffs exceeding the wrapped cell span.
    # Every distinct pair then qualifies as a candidate, even without images.
    xyz = frac @ cell
    span = np.linalg.norm(np.ptp(xyz, axis=0))
    if cutoff >= span:
        pairs = np.column_stack(np.triu_indices(len(frac), 1))
    else:
        # MD counts periodic images with a strict cutoff. Collect a conservative
        # candidate set, then apply the original MC distance convention once per edge.
        scale = max(cutoff, np.max(np.abs(xyz)), np.max(np.abs(cell)))
        radius = cutoff + 64 * np.finfo(float).eps * scale
        i, j = half_neighbors(xyz, cell, pbc, radius)[:2]
        distinct = i != j
        pairs = np.stack((i[distinct], j[distinct]), axis=1)
        pairs.sort(axis=1)
        pairs = np.unique(pairs, axis=0)
    delta = frac[pairs[:, 0]] - frac[pairs[:, 1]]
    vectors = minimum_image(delta @ cell, cell, pbc)
    if fractional_roundtrip:
        image = vectors @ np.linalg.inv(cell)
        vectors = np.einsum("ij,jk->ik", image, cell)
    return pairs, vectors, np.linalg.norm(vectors, axis=1)
