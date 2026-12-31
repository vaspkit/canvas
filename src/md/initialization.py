"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.initialization
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. thermalize_velocities:
   - Sets atomic velocities according to the classical Maxwell-Boltzmann distribution.
2. remove_center_of_mass_drift:
   - Projects out linear momentum to guarantee a non-drifting computational frame.
3. remove_rigid_rotation:
   - Neutralizes angular momentum by inverting the microscopic moment of inertia tensor.
4. scale_to_exact_temperature:
   - Enforces instantaneous kinetic energy to strictly match 0.5 * N_dof * k_B * T.
"""

from __future__ import annotations

import math
from typing import Optional
import numpy as np

from canvas.constants import (
    AMU_TO_EV_FS2_PER_ANG2,
    BOLTZMANN_CONSTANT_EV_K,
)
from canvas.core.structure import Structure
from canvas.md.constraints import fixed_cell_motion


def thermalize_velocities(
    structure: Structure,
    temperature_k: float,
    zero_linear_momentum: bool = True,
    zero_angular_momentum: bool = False,
    exact_temperature: bool = False,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Draws atomic velocities from the Maxwell-Boltzmann distribution and attaches them to `structure`.
    """
    if not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("Initial temperature must be finite and nonnegative.")
    if zero_linear_momentum and structure.num_atoms <= 1 and temperature_k > 0:
        raise ValueError("Positive-temperature initialization requires unconstrained degrees of freedom.")
    if zero_angular_momentum and any(structure.pbc):
        raise ValueError("Rigid rotation removal applies only to isolated clusters.")
    motion = fixed_cell_motion(structure)
    if motion is not None and zero_angular_momentum:
        raise ValueError("Rigid rotation removal with fixed sites is unsupported.")
    if temperature_k == 0:
        velocities = np.zeros((structure.num_atoms, 3), dtype=np.float64)
        structure.velocities = velocities
        return velocities

    rng = np.random.default_rng(seed)
    masses_amu = np.asarray(structure.masses, dtype=np.float64)
    masses_int = masses_amu * AMU_TO_EV_FS2_PER_ANG2

    # Standard deviation per atom: sigma_i = sqrt(k_B * T / m_i)
    sigmas = np.sqrt(BOLTZMANN_CONSTANT_EV_K * temperature_k / masses_int)[:, None]
    velocities = rng.normal(0.0, 1.0, size=(structure.num_atoms, 3)) * sigmas

    if motion is not None:
        if motion.degrees(zero_linear_momentum) <= 0:
            raise ValueError("No unconstrained degrees of freedom for initialization.")
        velocities = motion.velocities(velocities, zero_linear_momentum)
    elif zero_linear_momentum:
        velocities = remove_center_of_mass_drift(structure, velocities)

    if zero_angular_momentum:
        velocities = remove_rigid_rotation(structure, velocities)

    if exact_temperature:
        velocities = scale_to_exact_temperature(structure, velocities, temperature_k, zero_linear_momentum)

    structure.velocities = velocities
    return velocities


def remove_center_of_mass_drift(structure: Structure, velocities: np.ndarray) -> np.ndarray:
    """Subtracts the center-of-mass velocity vector from atomic velocities."""
    motion = fixed_cell_motion(structure)
    if motion is not None:
        return motion.velocities(velocities, True)
    masses = (np.asarray(structure.masses, dtype=np.float64) * AMU_TO_EV_FS2_PER_ANG2)[:, None]
    total_m = np.sum(masses)
    if total_m > 0:
        p_com = np.sum(masses * velocities, axis=0)
        return velocities - (p_com / total_m)
    return velocities


def remove_rigid_rotation(structure: Structure, velocities: np.ndarray) -> np.ndarray:
    """Eliminates angular velocity around the center of mass using the inertia tensor."""
    if fixed_cell_motion(structure) is not None:
        raise ValueError("Rigid rotation removal with fixed sites is unsupported.")
    masses = (np.asarray(structure.masses, dtype=np.float64) * AMU_TO_EV_FS2_PER_ANG2)[:, None]
    total_m = np.sum(masses)
    com = np.sum(masses * structure.cartesian_coords, axis=0) / total_m
    r = structure.cartesian_coords - com

    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    m = masses.ravel()

    i11 = np.sum(m * (y**2 + z**2))
    i22 = np.sum(m * (x**2 + z**2))
    i33 = np.sum(m * (x**2 + y**2))
    i12 = -np.sum(m * x * y)
    i13 = -np.sum(m * x * z)
    i23 = -np.sum(m * y * z)

    inertia = np.array([[i11, i12, i13], [i12, i22, i23], [i13, i23, i33]], dtype=np.float64)
    momenta = masses * velocities
    l_tot = np.sum(np.cross(r, momenta), axis=0)

    omega = np.linalg.pinv(inertia, rcond=1e-12) @ l_tot
    return velocities - np.cross(omega, r)


def scale_to_exact_temperature(
    structure: Structure,
    velocities: np.ndarray,
    temperature_k: float,
    com_fixed: bool = True,
) -> np.ndarray:
    """Linearly scales velocities so instantaneous kinetic energy exactly matches target T."""
    masses = (np.asarray(structure.masses, dtype=np.float64) * AMU_TO_EV_FS2_PER_ANG2)[:, None]
    ndof = 3 * structure.num_atoms - (3 if com_fixed else 0)
    motion = fixed_cell_motion(structure)
    if motion is not None:
        velocities = motion.velocities(velocities, com_fixed)
        ndof = motion.degrees(com_fixed)
    curr_ekin = 0.5 * np.sum(masses * (velocities**2))
    if ndof <= 0 or not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("Exact temperature requires positive degrees of freedom and nonnegative finite temperature.")
    target_ekin = 0.5 * ndof * BOLTZMANN_CONSTANT_EV_K * temperature_k
    if curr_ekin > 1e-12:
        return velocities * math.sqrt(target_ekin / curr_ekin)
    return velocities
