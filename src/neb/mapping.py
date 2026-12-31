"""Opt-in endpoint correspondence for fixed and variable cells."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas.core.geometry import minimum_image


def _bases(initial, final, enabled):
    """Enumerate right-handed, index-one changes of periodic basis only."""
    identity = np.eye(3, dtype=int)
    yield identity
    if not enabled:
        return
    from canvas.crystor.fingerprint import _MappingBudget, _lattice_mappings

    axes = np.flatnonzero(initial.pbc)
    if len(axes) < 2:
        raise ValueError("Automatic cell mapping requires 2D or 3D PBC")
    for block in _lattice_mappings(
        initial.lattice[axes], final.lattice[axes], 1, 0.5,
        _MappingBudget(2_000_000),
    ):
        matrix = identity.copy()
        matrix[np.ix_(axes, axes)] = block
        if np.linalg.det(matrix) > 0 and not np.array_equal(matrix, identity):
            yield matrix


def _assignment(initial, frac, species, mic):
    """Minimize squared reference distances without shifting the origin.

    Keep the supplied origin even in a periodic lattice. An origin fit could
    remove a real collective displacement or move a frozen reference site.
    """
    lattice = initial.lattice
    start = initial.frac_coords
    order = np.arange(len(frac))
    if species is not None:
        symbols = np.asarray(initial.elements)
        for symbol in dict.fromkeys(initial.elements):
            rows = np.flatnonzero(symbols == symbol)
            cols = np.flatnonzero(species == symbol)
            delta = (frac[cols][None] - start[rows, None]) @ lattice
            if mic:
                delta = minimum_image(delta, lattice, initial.pbc)
            i, j = linear_sum_assignment(np.sum(delta**2, axis=-1))
            order[rows[i]] = cols[j]
    delta = (frac[order] - start) @ lattice
    if mic:
        delta = minimum_image(delta, lattice, initial.pbc)
    return np.sum(delta**2), order


def map_endpoint(initial, final, params, lattice_tol):
    """Choose a reproducible correspondence without changing either input."""
    if Counter(initial.elements) != Counter(final.elements):
        raise ValueError("Endpoint compositions differ")
    if tuple(initial.pbc) != tuple(final.pbc):
        raise ValueError("Mapping requires identical periodic axes")
    if min(np.linalg.det(s.lattice) for s in (initial, final)) <= 0:
        raise ValueError("Mapping requires right-handed cells")
    automatic = params["atom_mapping"] == "auto"
    if not automatic and list(initial.elements) != list(final.elements):
        raise ValueError("Use atom_mapping=auto or provide ordered endpoints")
    species = np.asarray(final.elements) if automatic else None
    best = None
    for matrix in _bases(initial, final, params["cell_mapping"] == "auto"):
        lattice = matrix @ final.lattice
        if not params.get("variable_cell", False):
            if np.max(abs(lattice - initial.lattice)) > lattice_tol:
                continue
        stretch = np.linalg.svd(np.linalg.solve(initial.lattice, lattice),
                                compute_uv=False)
        strain = np.linalg.norm(np.log(stretch))
        frac = final.frac_coords @ np.linalg.inv(matrix)
        cost, order = _assignment(initial, frac, species, params["use_mic"])
        # Compare principal log strain, then shuffle, then basis change.
        score = (round(strain, 10), round(cost, 10),
                 np.linalg.norm(matrix - np.eye(3)))
        if best is None or score < best[0]:
            best = score, matrix, order, frac[order]
    if best is None:
        raise ValueError("No compatible cell mapping; supply aligned endpoints")
    score, matrix, order, frac = best
    if score[0] < 1e-9 and score[1] < 1e-10:
        raise ValueError("Mapping collapses the path; use input correspondence")
    mapped = final.copy()
    mapped.lattice = matrix @ final.lattice
    mapped.frac_coords = frac
    mapped.atomic_species = initial.elements
    mapped.atom_counts = list(initial.atom_counts) if initial.atom_counts else None
    mapped.selective_mask = final.selective_mask[order]
    for name, values in final._site_properties.items():
        mapped.add_site_property(name, values[order])
    record = dict(basis=matrix.tolist(), final_indices=order.tolist())
    return mapped, record
