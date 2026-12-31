"""Native tensor barostat geometry and exact affine matrix subflows.

Cell vectors and Cartesian particle coordinates are rows: Hdot=H@rate.
Symmetric strain removes independent rigid rotation from barostat momenta.
"""
from __future__ import annotations
import numpy as np
from scipy.special import exprel

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA, EV_TO_JOULE

CELL_MODE_ALIASES = {
    'iso': 'isotropic', 'isotropic': 'isotropic',
    'normal': 'normal',
    'in_plane': 'in_plane', 'axial': 'axial',
    'aniso': 'anisotropic', 'anisotropic': 'anisotropic',
    'tri': 'flexible', 'triclinic': 'flexible', 'flexible': 'flexible',
}


def resolve_cell_mode(value):
    key = str(value).strip().lower()
    if key not in CELL_MODE_ALIASES:
        raise ValueError(
            "cell_mode must be isotropic, anisotropic, flexible, normal, "
            "in_plane or axial."
        )
    return CELL_MODE_ALIASES[key]


def periodic_load_geometry(cell, pbc, mode):
    """Return the Cartesian projector and load per GPa for slab/wire MD.

    With periodic measure S (area in A^2 or length in A), V/S is constant
    for uniform periodic dilation and fixed open rows, even for tilted boxes.
    The compression-positive load is V * (P:Q) / (d*S), where Q projects on
    the d periodic directions and P includes kinetic pressure. Convert the
    existing box pressure from GPa to eV/A^3 before reporting N/m or nN.
    """
    lattice = np.asarray(cell, dtype=float)
    flags = np.asarray(pbc, dtype=bool)
    if mode not in ("in_plane", "axial") or flags.shape != (3,):
        raise ValueError("Periodic load requires in_plane or axial and three PBC flags.")
    dim = 2 if mode == "in_plane" else 1
    if flags.sum() != dim:
        raise ValueError(f"{mode} requires exactly {dim} periodic lattice vectors.")
    volume = abs(np.linalg.det(lattice))
    rows = lattice[flags]
    axis = np.cross(*rows) if dim == 2 else rows[0]
    measure = np.linalg.norm(axis)
    if not np.isfinite(volume) or volume < 1e-10 or not measure > 0:
        raise ValueError("A nonsingular cell is required for periodic pressure.")
    projector = np.outer(axis, axis) / (measure * measure)
    if dim == 2:
        projector = np.eye(3) - projector
    # 1 eV/A^2 = 16.02176634 N/m, 1 eV/A = 1.602176634 nN.
    unit = EV_TO_JOULE * (1e20 if dim == 2 else 1e19)
    return projector, volume * unit / (measure * EV_PER_ANGSTROM_CUBED_TO_GPA)


def strain_basis(cell, mode):
    """Frobenius-orthonormal strain generators, in Cartesian coordinates."""
    mode = resolve_cell_mode(mode)
    if mode in ("in_plane", "axial"):
        # The two-argument geometry utility uses leading periodic rows.
        # Integrators use periodic_load_geometry with the actual PBC mask.
        dim = 2 if mode == "in_plane" else 1
        projector, _ = periodic_load_geometry(cell, np.arange(3) < dim, mode)
        return projector[None] / np.sqrt(dim)
    if mode == 'isotropic':
        return np.eye(3)[None] / np.sqrt(3.)
    if mode == 'normal':
        normal = np.cross(cell[0], cell[1])
        normal /= np.linalg.norm(normal)
        axis = cell[2] / np.linalg.norm(cell[2])
        if not np.allclose(np.cross(normal, axis), 0., atol=1e-10, rtol=0):
            raise ValueError("Normal cell dynamics requires c perpendicular to a and b.")
        return np.outer(normal, normal)[None]
    if mode == 'anisotropic':
        frame = cell / np.linalg.norm(cell, axis=1)[:, None]
        if not np.allclose(frame @ frame.T, np.eye(3), atol=1e-8, rtol=0):
            raise ValueError("Independent cell-axis dynamics requires orthogonal initial cell vectors; use flexible for nonorthogonal cells.")
        return np.array([np.outer(axis, axis) for axis in frame])
    result = [np.diag(row) for row in np.eye(3)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        element = np.zeros((3, 3));element[i, j] = element[j, i] = 1 / np.sqrt(2.)
        result.append(element)
    return np.array(result)


def affine_matrices(generator, interval):
    """Return exp(A*dt) and phi_1(A*dt) without inverting singular A.

    Generators are real symmetric; eigh handles repeated/zero eigenvalues and
    avoids unstable eigenvector inversion or scalar division at zero strain.
    """
    values, vectors = np.linalg.eigh(generator)
    scaled = values * interval
    if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled)) > 50:
        raise ValueError("Excessive barostat strain in one MD step; reduce timestep or increase taup_fs.")
    return ((vectors * np.exp(scaled)) @ vectors.T,
            (vectors * exprel(scaled)) @ vectors.T)
