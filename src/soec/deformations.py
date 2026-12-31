"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Kinematic strain tensor mapping, Voigt stress transformation, and basis strain generators.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure


from canvas.core.symmetry import voigt_to_strain_tensor as _voigt_strain


def voigt_to_strain_tensor(eta: np.ndarray) -> np.ndarray:
    """
    Function:
        Transforms a 6-dimensional Voigt strain vector into a symmetric 3x3
        continuum strain tensor:
        eta = [e_11, e_22, e_33, 2*e_23, 2*e_13, 2*e_12]^T.
    Args:
        eta (np.ndarray): 1D array of shape (6,) containing Voigt strain components.
    Returns:
        np.ndarray: Symmetric strain tensor matrix of shape (3, 3).
    Usage:
        >>> eps = voigt_to_strain_tensor(np.array([0.01, 0, 0, 0, 0, 0]))
    """
    return _voigt_strain(np.asarray(eta, dtype=np.float64))


def stress_tensor_to_voigt(stress: np.ndarray) -> np.ndarray:
    """
    Function:
        Converts a 3x3 Cauchy stress tensor in units of eV/Å³ into a 6D Voigt
        vector in units of GPa:
        sigma_V = [sigma_xx, sigma_yy, sigma_zz, sigma_yz, sigma_xz, sigma_xy]^T.
    Args:
        stress (np.ndarray): 3x3 Cauchy stress tensor in eV/Å³.
    Returns:
        np.ndarray: 6D Voigt stress vector in GPa.
    Usage:
        >>> s_voigt = stress_tensor_to_voigt(cauchy_stress_matrix)
    """
    sg = np.asarray(stress, dtype=np.float64) * EV_PER_ANGSTROM_CUBED_TO_GPA
    return np.array([
        sg[0, 0],
        sg[1, 1],
        sg[2, 2],
        0.5 * (sg[1, 2] + sg[2, 1]),
        0.5 * (sg[0, 2] + sg[2, 0]),
        0.5 * (sg[0, 1] + sg[1, 0]),
    ], dtype=np.float64)


def apply_affine_strain(base_struct: Structure, eta: np.ndarray) -> Structure:
    """
    Function:
        Applies an affine transformation to the real-space lattice vectors:
        L_deformed = L_0 @ (I + epsilon)
        Direct fractional coordinates are strictly preserved to isolate internal forces.
    Args:
        base_struct (Structure): Reference undeformed crystal structure.
        eta (np.ndarray): 6D Voigt strain vector.
    Returns:
        Structure: Strained crystal structure configuration.
    Usage:
        >>> strained_cell = apply_affine_strain(crystal, eta_vector)
    """
    eps = voigt_to_strain_tensor(eta)
    strained = base_struct.copy()
    strained.lattice = base_struct.lattice @ (np.eye(3) + eps)
    strained.frac_coords = base_struct.frac_coords.copy()
    return strained


def get_stress_strain_modes() -> List[Tuple[int, np.ndarray]]:
    """
    Function:
        Generates the 6 canonical basis strain modes required to solve all 36
        components of the stiffness tensor C_ij via the linear stress-strain method.
    Args:
        None
    Returns:
        List[Tuple[int, np.ndarray]]: Sequence of (column_index, unit_voigt_vector).
    Usage:
        >>> modes = get_stress_strain_modes()
    """
    modes = []
    for col in range(6):
        unit_vec = np.zeros(6, dtype=np.float64)
        unit_vec[col] = 1.0
        modes.append((col, unit_vec))
    return modes


def get_energy_strain_modes() -> List[Tuple[str, Tuple[int, ...], np.ndarray]]:
    """
    Function:
        Generates the 21 independent strain modes (6 diagonal and 15 off-diagonal)
        required to isolate all independent elastic constants via quadratic polynomial
        energy-strain fitting.
    Args:
        None
    Returns:
        List[Tuple[str, Tuple[int, ...], np.ndarray]]: Sequence of tuples containing:
            - mode_type ('diag' or 'cross')
            - component_indices ( (i,) for diagonal, (i, j) for off-diagonal )
            - unit_strain_pattern (np.ndarray of shape (6,))
    Usage:
        >>> modes = get_energy_strain_modes()
    """
    modes = []

    # 1. Six pure diagonal modes: eta = delta * e_i
    for i in range(6):
        unit_vec = np.zeros(6, dtype=np.float64)
        unit_vec[i] = 1.0
        modes.append(("diag", (i,), unit_vec))

    # 2. Fifteen cross-coupling modes: eta = delta * (e_i + e_j)
    for i in range(6):
        for j in range(i + 1, 6):
            unit_vec = np.zeros(6, dtype=np.float64)
            unit_vec[i] = 1.0
            unit_vec[j] = 1.0
            modes.append(("cross", (i, j), unit_vec))

    return modes


_VOIGT_PAIRS = {
    2: ((0, 0), (1, 1), (0, 1)),
    3: ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)),
}


def voigt_to_elastic_tensor(
    matrix: np.ndarray, *, compliance: bool = False
) -> np.ndarray:
    """Expand a symmetric 2D or 3D engineering Voigt matrix without changing units.

    For compliance, divide by two for each shear index so that contraction
    with the full symmetric stress gives tensor strain.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape not in ((3, 3), (6, 6)) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3x3 or 6x6 Voigt matrix")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14):
        raise ValueError("Voigt matrix must be symmetric")
    dim = 2 if len(matrix) == 3 else 3
    index = np.empty((dim, dim), dtype=int)
    for position, (i, j) in enumerate(_VOIGT_PAIRS[dim]):
        index[i, j] = index[j, i] = position
    if compliance:
        factors = np.where(np.arange(len(matrix)) < dim, 1, 2)
        matrix = matrix / np.outer(factors, factors)
    return matrix[index[:, :, None, None], index]


def elastic_tensor_to_voigt(
    tensor: np.ndarray, *, compliance: bool = False
) -> np.ndarray:
    """Pack a fourth-rank elastic tensor using engineering shear strains."""
    tensor = np.asarray(tensor, dtype=float)
    if tensor.shape not in ((2,) * 4, (3,) * 4) or not np.isfinite(tensor).all():
        raise ValueError("Expected a finite fourth-rank 2D or 3D tensor")
    for axes in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
        if not np.allclose(tensor, tensor.transpose(axes), rtol=1e-10, atol=1e-14):
            raise ValueError("Elastic tensor must have minor and major symmetry")
    i, j = np.asarray(_VOIGT_PAIRS[len(tensor)]).T
    matrix = tensor[i[:, None], j[:, None], i, j]
    if compliance:
        factors = np.where(i == j, 1, 2)
        matrix *= np.outer(factors, factors)
    return matrix
