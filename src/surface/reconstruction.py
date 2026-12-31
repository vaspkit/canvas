"""Surface reconstruction seeds and chemical-potential-dependent Wulff shapes."""

import numpy as np

from canvas.core.builder import StructureBuilder
from .builder import subset
from .thermodynamics import surface_envelope
from .wulff import morphology


def reconstruction_seeds(slab, matrix, edits):
    """Generate modified slabs with integer in-plane repeats and site edits.

    Site indices refer to the returned unmodified supercell. Pairs of
    top/bottom edits must preserve symmetry for a single-face reference.
    These are starting structures only. Energies require relaxation.
    """
    m = np.asarray(matrix)
    if (tuple(slab.pbc) != (True, True, False) or m.shape != (2, 2)
            or m.dtype.kind not in "iu" or np.linalg.det(m) < 0.5):
        raise ValueError("Use an open slab and positive integer supercell determinant")
    repeat = np.eye(3, dtype=int)
    repeat[:2, :2] = m
    clean, _, _ = StructureBuilder.make_supercell(slab, repeat)
    results = {"clean": clean}
    for edit in edits:
        name = edit["name"]
        removed = edit.get("remove", [])
        shifts = edit.get("shifts_a", [])
        shifted = [i for i, _ in shifts]
        sites = [*removed, *shifted]
        if (not sites or len(set(sites)) != len(sites) or name in results
                or any(type(i) is not int or not 0 <= i < len(clean) for i in sites)
                or len(removed) == len(clean)):
            raise ValueError("Use unique names and disjoint valid indices, retaining atoms")
        coords = clean.cartesian_coords.copy()
        for i, shift in shifts:
            if np.shape(shift) != (3,) or not np.isfinite(shift).all():
                raise ValueError("Expected finite Cartesian shifts in angstrom")
            coords[i] += shift
        keep = np.delete(np.arange(len(clean)), removed)
        results[name] = subset(clean, keep, clean.lattice.copy(), coords[keep])
    return results


def conditional_shape(lattice, families, mu_range_ev, mu_ev):
    """Evaluate one Wulff polyhedron from equivalent-face pair energies.

    For each family only the minimum of (E_excess - mu*N)/(2A) enters
    the polyhedron. Pair sums alone cannot assign polar opposite faces.
    """
    cell = np.array(lattice, float)
    if (cell.shape != (3, 3) or not np.isfinite(cell).all()
            or abs(np.linalg.det(cell)) < 1.e-12 or not families
            or not mu_range_ev[0] <= mu_ev <= mu_range_ev[1]):
        raise ValueError("Supply a valid cell and a chemical potential inside the scan")
    rows = []
    normals = []
    for family in families:
        if family["equivalent_faces"] is not True:
            raise ValueError("Cannot split polar slab pairs into single-face energies")
        envelope = surface_envelope(family["candidates"], mu_range_ev,
                                    equivalent_faces=True)
        value = {k: a+b*mu_ev for k, (a,b) in envelope["single_face_lines_j_m2"].items()}
        gamma = min(value.values())
        orbit = np.asarray(family["orbit"])
        if (orbit.ndim != 2 or orbit.shape[1] != 3 or not orbit.size
                or orbit.dtype.kind not in "iu" or not np.all(orbit.any(axis=1))):
            raise ValueError("Supply complete nonzero integer Miller orbits")
        for h in orbit:
            normals.append(h / np.linalg.norm(h))
        rows.append(dict(orbit=orbit.tolist(), gamma_j_m2=gamma,
                         phases=sorted(k for k, v in value.items() if v <= gamma+1.e-10),
                         intervals=envelope["intervals"]))
    vectors = np.round(normals, 12)
    if (len(set(map(tuple, vectors))) != len(normals) or np.linalg.matrix_rank(vectors) < 3
            or set(map(tuple, vectors)) != set(map(tuple, -vectors))):
        raise ValueError("Use distinct Miller normals spanning 3D with opposites")
    return dict(shape=morphology(cell, rows), families=rows, mu_ev=mu_ev)
