"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.toec.deformations
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & THEORETICAL FORMULATION:
================================================================================
1. Exact Finite-Deformation Kinematics:
   Converts 6D Voigt Green-Lagrange strain vectors into symmetric 3x3 strain tensors:
       eta_voigt = [eta_1, eta_2, eta_3, eta_4, eta_5, eta_6]^T
                 = [eta_xx, eta_yy, eta_zz, 2*eta_yz, 2*eta_xz, 2*eta_xy]^T
   Computes the exact symmetric deformation gradient F via spectral decomposition:
       C = 2 * eta + I = F^T @ F
       F = sqrt(C) = Q @ diag(sqrt(lambda_i)) @ Q^T
   Preserves fractional atomic coordinates while deforming the lattice box:
       L_deformed = L_0 @ F^T

2. 2nd Piola-Kirchhoff (PK2) Stress Transformation:
   Transforms Cauchy true stresses (sigma) to work-conjugate PK2 stresses (S):
       S = det(F) * inv(F) @ sigma @ inv(F)^T
   Maps S to standard 6D Voigt notation in GPa:
       S_voigt = [S_xx, S_yy, S_zz, S_yz, S_xz, S_xy]^T

3. Dimension-Adaptive (1D / 2D / 3D) Strain Basis Generators:
   - 1D Nanowire / Chain: Pure axial strain mode along the designated periodic axis.
   - 2D Monolayer: In-plane strain modes restricted to indices {0, 1, 5} (xx, yy, xy).
   - 3D Bulk: Diagonal modes, biaxial cross-coupling modes, and essential triaxial
     coupling modes (triaxial hydrostatic and triaxial shear) to ensure robust,
     high-signal observability for cross-coupling constants like C123 and C456.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Literal, Tuple

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure


from canvas.core.symmetry import voigt_to_strain_tensor as _voigt_strain


def voigt_to_strain_tensor(eta: np.ndarray) -> np.ndarray:
    """
    Transforms a 6-dimensional Voigt Green-Lagrange strain vector into a
    symmetric 3x3 strain tensor matrix:
        eta_voigt = [eta_1, eta_2, eta_3, eta_4, eta_5, eta_6]^T
                  = [eta_xx, eta_yy, eta_zz, 2*eta_yz, 2*eta_xz, 2*eta_xy]^T

    Args:
        eta (np.ndarray): 1D array of shape (6,) containing Voigt strain components.

    Returns:
        np.ndarray: Symmetric strain tensor matrix of shape (3, 3).
    """
    return _voigt_strain(np.asarray(eta, dtype=np.float64))


def strain_tensor_to_deformation_gradient(eta_tensor: np.ndarray) -> np.ndarray:
    """
    Computes the exact finite deformation gradient tensor F from the symmetric
    Green-Lagrange strain tensor eta via spectral decomposition:
        2*eta + I = F^T @ F = C (Right Cauchy-Green tensor)
        F = sqrt(C) = Q @ diag(sqrt(lambda_i)) @ Q^T

    Args:
        eta_tensor (np.ndarray): 3x3 symmetric Green-Lagrange strain tensor.

    Returns:
        np.ndarray: 3x3 symmetric deformation gradient tensor F.

    Raises:
        ValueError: If non-physical strain causes metric eigenvalues to be non-positive.
    """
    c_tensor = 2.0 * np.asarray(eta_tensor, dtype=np.float64) + np.eye(3, dtype=np.float64)

    # Diagonalize metric tensor C
    vals, vecs = np.linalg.eigh(c_tensor)
    if np.any(vals <= 1e-12):
        raise ValueError(
            f"Non-physical finite strain encountered. Negative metric eigenvalue: {vals}"
        )

    # F = Q @ sqrt(Lambda) @ Q^T
    sqrt_vals = np.sqrt(vals)
    return vecs @ np.diag(sqrt_vals) @ vecs.T


def cauchy_to_second_piola_kirchhoff(
    cauchy_stress: np.ndarray,
    def_grad: np.ndarray,
) -> np.ndarray:
    """
    Transforms a 3x3 Cauchy true stress tensor (sigma) into the work-conjugate
    Second Piola-Kirchhoff (2nd PK) stress tensor (S):
        S = det(F) * inv(F) @ sigma @ inv(F)^T

    Args:
        cauchy_stress (np.ndarray): 3x3 Cauchy stress tensor in eV/Å³.
        def_grad (np.ndarray): 3x3 finite deformation gradient tensor F.

    Returns:
        np.ndarray: 3x3 Second Piola-Kirchhoff stress tensor in eV/Å³.
    """
    sigma = np.asarray(cauchy_stress, dtype=np.float64)
    F = np.asarray(def_grad, dtype=np.float64)

    det_F = float(np.linalg.det(F))
    inv_F = np.linalg.inv(F)

    # Pull-back transformation to initial reference configuration
    s_tensor = det_F * (inv_F @ sigma @ inv_F.T)
    # Enforce strict numerical symmetry
    return 0.5 * (s_tensor + s_tensor.T)


def stress_tensor_to_voigt_2nd_pk(
    cauchy_stress: np.ndarray,
    def_grad: np.ndarray,
) -> np.ndarray:
    """
    Transforms a 3x3 Cauchy true stress tensor into a 6D Voigt 2nd PK
    stress vector in units of GPa:
        S_V = [S_xx, S_yy, S_zz, S_yz, S_xz, S_xy]^T

    Args:
        cauchy_stress (np.ndarray): 3x3 Cauchy true stress tensor in eV/Å³.
        def_grad (np.ndarray): 3x3 deformation gradient tensor F.

    Returns:
        np.ndarray: 6D Voigt 2nd PK stress vector in GPa.
    """
    s_mat = cauchy_to_second_piola_kirchhoff(cauchy_stress, def_grad)
    s_mat_gpa = s_mat * EV_PER_ANGSTROM_CUBED_TO_GPA

    return np.array([
        s_mat_gpa[0, 0],
        s_mat_gpa[1, 1],
        s_mat_gpa[2, 2],
        0.5 * (s_mat_gpa[1, 2] + s_mat_gpa[2, 1]),
        0.5 * (s_mat_gpa[0, 2] + s_mat_gpa[2, 0]),
        0.5 * (s_mat_gpa[0, 1] + s_mat_gpa[1, 0]),
    ], dtype=np.float64)


def apply_finite_strain(
    base_struct: Structure,
    eta_voigt: np.ndarray,
) -> Tuple[Structure, np.ndarray]:
    """
    Applies finite Lagrangian strain to the real-space lattice vectors:
        L_deformed = L_0 @ F^T
    Fractional coordinates are preserved to isolate internal non-affine
    displacement forces for subsequent internal coordinate relaxation.

    Args:
        base_struct (Structure): Reference undeformed crystal structure.
        eta_voigt (np.ndarray): 6D Voigt Green-Lagrange strain vector.

    Returns:
        Tuple[Structure, np.ndarray]:
            - Strained Structure object with deformed lattice vectors.
            - 3x3 deformation gradient tensor F.
    """
    eta_tensor = voigt_to_strain_tensor(eta_voigt)
    F = strain_tensor_to_deformation_gradient(eta_tensor)

    strained = base_struct.copy()
    strained.lattice = base_struct.lattice @ F.T
    strained.frac_coords = base_struct.frac_coords.copy()
    return strained, F


def get_toec_stress_modes(
    dimension: Literal["1d", "2d", "3d"] = "3d",
    periodic_axis_1d: int = 0,
) -> List[Tuple[str, Tuple[int, ...], np.ndarray]]:
    """
    Generates dimension-adaptive canonical strain basis modes for non-linear elasticity.

    Mode Breakdown:
    - 1D Nanowire / Chain (1 mode):
        Pure axial strain along the periodic axis.
    - 2D Monolayer (6 modes):
        3 diagonal modes (xx, yy, xy) and 3 biaxial cross-coupling modes.
    - 3D Bulk (23 modes):
        * 6 diagonal modes: eta = delta * e_i
        * 15 biaxial cross modes: eta = delta * (e_i + e_j)
        * 1 triaxial hydrostatic mode: eta = delta * (e_xx + e_yy + e_zz),
          essential for providing dominant normal-stress response to resolve C123.
        * 1 triaxial shear mode: eta = delta * (e_yz + e_xz + e_xy),
          providing direct coupling to resolve C456.

    Args:
        dimension (Literal["1d", "2d", "3d"]): Material dimensionality.
        periodic_axis_1d (int): Direction (0, 1, 2) of periodic axis for 1D.

    Returns:
        List[Tuple[str, Tuple[int, ...], np.ndarray]]:
            List of (mode_label, active_indices, unit_voigt_vector).
    """
    modes: List[Tuple[str, Tuple[int, ...], np.ndarray]] = []

    # 1. 1D Nanowire / Chain
    if dimension == "1d":
        axis_map = {0: 0, 1: 1, 2: 2}  # Voigt: 0->xx, 1->yy, 2->zz
        col = axis_map.get(periodic_axis_1d, 0)
        axis_name = {0: "xx", 1: "yy", 2: "zz"}[col]
        unit_vec = np.zeros(6, dtype=np.float64)
        unit_vec[col] = 1.0
        modes.append((f"1D_Axial_{axis_name}", (col,), unit_vec))
        return modes

    # Select active indices based on dimensionality
    active_indices = [0, 1, 5] if dimension == "2d" else list(range(6))
    voigt_names = {0: "xx", 1: "yy", 2: "zz", 3: "yz", 4: "xz", 5: "xy"}

    # 2. Diagonal modes: eta = delta * e_i
    for i in active_indices:
        unit_vec = np.zeros(6, dtype=np.float64)
        unit_vec[i] = 1.0
        label = f"Mode_D_{voigt_names[i]}"
        modes.append((label, (i,), unit_vec))

    # 3. Biaxial cross-coupling modes: eta = delta * (e_i + e_j)
    for idx_a, i in enumerate(active_indices):
        for j in active_indices[idx_a + 1 :]:
            unit_vec = np.zeros(6, dtype=np.float64)
            unit_vec[i] = 1.0
            unit_vec[j] = 1.0
            label = f"Mode_C_{voigt_names[i]}_{voigt_names[j]}"
            modes.append((label, (i, j), unit_vec))

    # 4. Triaxial coupling modes for 3D bulk
    # Essential for lifting near-zero rank deficiencies for C123 and C456
    if dimension == "3d":
        # Triaxial hydrostatic mode: u = [1, 1, 1, 0, 0, 0]
        # Yields direct response: B_1 = C111 + 4*C112 + 2*C123
        unit_vec_tri = np.zeros(6, dtype=np.float64)
        unit_vec_tri[0] = 1.0
        unit_vec_tri[1] = 1.0
        unit_vec_tri[2] = 1.0
        modes.append(("Mode_Triaxial_hydro", (0, 1, 2), unit_vec_tri))

        # Triaxial shear mode: u = [0, 0, 0, 1, 1, 1]
        # For cubic axes the only shear contribution is B_4 = 2*C456.
        unit_vec_shear = np.zeros(6, dtype=np.float64)
        unit_vec_shear[3] = 1.0
        unit_vec_shear[4] = 1.0
        unit_vec_shear[5] = 1.0
        modes.append(("Mode_Triaxial_shear", (3, 4, 5), unit_vec_shear))

    return modes


def get_toec_energy_modes(
    dimension: Literal["1d", "2d", "3d"] = "3d",
    periodic_axis_1d: int = 0,
) -> List[Tuple[str, Tuple[int, ...], np.ndarray]]:
    """Return a full-rank homogeneous cubic strain design (56/10/1 modes).

    Both signs of each pair distinguish C_iij from C_ijj; triple sums
    determine the remaining three-distinct-index coefficients.
    """
    active = (
        [periodic_axis_1d]
        if dimension == "1d"
        else [0, 1, 5] if dimension == "2d" else list(range(6))
    )
    modes = []
    for index in active:
        vector = np.eye(6)[index]
        modes.append((f"Cubic_D_{index}", (index,), vector))
    for first, second in combinations(active, 2):
        for sign in (1, -1):
            vector = np.eye(6)[first] + sign * np.eye(6)[second]
            modes.append((f"Cubic_P_{first}_{second}_{sign}", (first, second), vector))
    for indices in combinations(active, 3):
        vector = np.sum(np.eye(6)[list(indices)], axis=0)
        modes.append(("Cubic_T_" + "_".join(map(str, indices)), indices, vector))
    return modes
