"""Shared coefficients for clamped training curves and low-dimensional elasticity."""

from collections import Counter

import numpy as np

from canvas.constants import EV_PER_ANG2_TO_MJ_PER_M2, EV_PER_ANGSTROM_CUBED_TO_GPA


def _axes(cell):
    """Return an orthonormal frame along the periodic rows and their length or area."""
    basis = cell.lattice[np.asarray(cell.pbc, bool)]
    if not len(basis):
        raise ValueError("Require at least one periodic axis")
    unit = basis[0] / np.linalg.norm(basis[0])
    if len(basis) == 1:
        return unit[None, :], np.linalg.norm(basis[0])
    cross = np.cross(*basis[:2])
    area = np.linalg.norm(cross)
    return np.stack((unit, np.cross(cross / area, unit))), area


def reduced_stencil(cell, step):
    """Central ±h engineering strains in the actual periodic subspace.

    Return [I,J,sign,a,b] coefficients for contraction with the Cartesian
    tensile-positive stresses in eV/Å³. Include V0/A0 or V0/L0 once.
    """
    dim = sum(cell.pbc)
    if dim not in (1, 2) or type(step) not in (int, float) or not 0 < step < 1:
        raise ValueError("Reduced elasticity needs 1D or 2D and 0 < step < 1")
    axes, measure = _axes(cell)
    projectors = [np.outer(u, u) for u in axes]
    if dim == 2:
        xy = np.outer(*axes)
        projectors.append((xy + xy.T) / 2)
    cells = []
    for p in projectors:
        for sign in (-1, 1):
            sample = cell.copy()
            sample.lattice = cell.lattice @ (np.eye(3) + sign * step * p)
            sample.frac_coords = cell.frac_coords.copy()
            cells.append(sample)
    factor = EV_PER_ANGSTROM_CUBED_TO_GPA * 0.1 ** (3 - dim)
    return cells, np.asarray(projectors) * factor * cell.volume / (2 * step * measure)


def coefficients(kind, cells, row):
    """Linear combinations of total energies or projected Cauchy stresses."""
    cell, *samples = cells
    if not samples:
        raise ValueError("Empty property curve")
    n = np.array([len(s) for s in samples])
    host = Counter(cell.elements)
    for sample in samples:
        if any(Counter(sample.elements)[e] * len(cell) != count * len(sample)
               for e, count in host.items()):
            raise ValueError("Inconsistent stoichiometry in property curve")
    if kind == "surface":
        if not all(cell.pbc) or any(sum(s.pbc) != 2 for s in samples):
            raise ValueError("Require bulk and 2D slabs")
        areas = np.array([_axes(s)[1] for s in samples])
        # Excess divided by both faces gives their average in J/m².
        return "surface", EV_PER_ANG2_TO_MJ_PER_M2 / (2000 * areas)
    if any(not np.array_equal(cell.pbc, s.pbc) for s in samples):
        raise ValueError("Incompatible boundary conditions")
    if kind == "phase":
        return kind, 1.0 / n
    if kind == "gsfe":
        plane = row["plane"]
        if (len(plane) != 2 or any(type(i) is not int or i not in range(3)
                                   or not cell.pbc[i] for i in plane)
                or len(set(plane)) != 2 or any(
                    len(s) != len(cell) or not np.allclose(s.lattice, cell.lattice,
                                                          atol=1e-8, rtol=0)
                    for s in samples)):
            raise ValueError("Expected matched slip cells and two periodic axes")
        area = np.linalg.norm(np.cross(*cell.lattice[plane]))
        return kind, np.full(len(n), EV_PER_ANG2_TO_MJ_PER_M2 / area)
    dim = int(sum(cell.pbc))
    direction = np.asarray(row["direction"], float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or not np.linalg.norm(direction):
        raise ValueError("Invalid tensile direction")
    u = direction / np.linalg.norm(direction)
    basis = cell.lattice[np.asarray(cell.pbc, bool)]
    if not dim or not np.allclose(u @ np.linalg.pinv(basis) @ basis, u, atol=1e-10, rtol=0):
        raise ValueError("Tensile direction must be periodic")
    ratios = [1 if dim == 3 else s.volume / _axes(s)[1] for s in samples]
    factor = EV_PER_ANGSTROM_CUBED_TO_GPA * 0.1 ** (3 - dim)
    return f"tensile_{dim}d", np.array(ratios)[:, None, None] * factor * np.outer(u, u)


def contract(key, info, cells, energy, stress):
    """Use identical linear maps on NumPy reference and Torch prediction arrays."""
    tensor = hasattr(energy, "new_tensor")
    h = energy.new_tensor(info) if tensor else info
    if key.startswith("elastic_"):
        delta = stress[1::2] - stress[::2]
        matrix = (h[:, None] * delta[None]).sum((-2, -1))
        return (matrix + matrix.T) / 2
    if key == "tensile" or key.startswith("tensile_"):
        return (h * stress[1:]).sum((-2, -1))
    ratio = [len(s) / len(cells[0]) for s in cells[1:]]
    counts = energy.new_tensor(ratio) if tensor else np.asarray(ratio)
    return (energy[1:] - counts * energy[0]) * h
