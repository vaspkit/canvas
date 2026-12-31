"""Fixed-cell selective dynamics in the Cartesian mass metric."""

import numpy as np


class FixedCellMotion:
    """Cache allowed displacements for N atoms with fractional T/F flags.

    A mobile fractional component selects a *row* of the cell in angstrom.
    Project onto the span of those rows, including in a triclinic cell.
    The original Cartesian forces must remain available for diagnostics.
    """

    def __init__(self, structure):
        flags = np.asarray(structure.selective_mask, dtype=bool)
        cell = np.asarray(structure.lattice, dtype=float)
        self.reference = np.array(structure.cartesian_coords, dtype=float, copy=True)
        self.mobile = int(flags.sum())
        self.masses = np.asarray(structure.masses, dtype=float)
        self.projectors = np.zeros((len(flags), 3, 3))
        for allowed in np.unique(flags, axis=0):
            count = int(allowed.sum())
            if count == 0:
                continue
            basis = cell[allowed].T
            if np.linalg.matrix_rank(basis) != count:
                raise ValueError("Dependent selective-dynamics lattice directions.")
            q, _ = np.linalg.qr(basis)
            match = np.all(flags == allowed, axis=1)
            self.projectors[match] = np.eye(3) if count == 3 else q @ q.T

        # A = sum_i m_i P_i (amu). Its rank is the number of independent
        # momentum constraints. A chain may have only one, not three.
        matrix = np.einsum("i,ijk->jk", self.masses, self.projectors)
        values, axes = np.linalg.eigh(matrix)
        keep = values > 1e-12 * values[-1]
        self.rank = int(keep.sum())
        self.inverse = (axes[:, keep] / values[keep]) @ axes[:, keep].T

    def degrees(self, fix_com):
        return self.mobile - (self.rank if fix_com else 0)

    def project(self, vectors):
        """Project Cartesian [N,3] vectors, preserving their physical units."""
        return np.einsum("ijk,ik->ij", self.projectors, vectors)

    def velocities(self, values, fix_com):
        """Return P_i(v_i - lambda) in angstrom/fs, lambda=A^+ sum m_i P_i v_i."""
        free = self.project(values)
        if fix_com:
            shift = self.inverse @ (self.masses @ free)
            free -= self.projectors @ shift
        return free

    def anchor(self, positions):
        """Avoid accumulated drift in the frozen fractional components."""
        return self.reference + self.project(positions - self.reference)


def fixed_cell_motion(structure):
    """Keep unrestricted dynamics on its original path without an SVD or QR."""
    if np.all(getattr(structure, "selective_mask", True)):
        return None
    return FixedCellMotion(structure)
