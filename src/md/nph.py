"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.nph
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. ParrinelloRahmanNPH:
   - Isoenthalpic-isobaric ensemble (N, P, H) integrator.
   - Preserves extended enthalpy with scalar or symmetric tensor barostat dynamics
     and strictly deactivated thermostats.
   - Uses symmetric splitting and exact affine coordinate/velocity subflows.

Mathematical & Theoretical Foundations:
========================================
1. Isotropic MTK extended-system equations (eta = p_eps / W):
       dr/dt = v + eta*r; dh/dt = eta*h
       dv/dt = F/m - (1 + 3/N_dof)*eta*v
       dp_eps/dt = 3*V*(P_internal-P_external) + (3/N_dof)*2*K
2. Conserved extended enthalpy:
       H = K + U + P_external*V + p_eps**2/(2*W)
   The public ParrinelloRahmanNPH name is retained for compatibility;
   cell_mode selects isotropic dilation, independent orthogonal axes or symmetric full strain.

"""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from canvas.constants import (
    BOLTZMANN_CONSTANT_EV_K,
    GPA_TO_EV_PER_ANGSTROM_CUBED,
)
from canvas.core.structure import Structure
from canvas.md.base import BaseIntegrator
from canvas.md.barostat import (
    affine_matrices,
    periodic_load_geometry,
    resolve_cell_mode,
    strain_basis,
)


class ParrinelloRahmanNPH(BaseIntegrator):
    """
    MTK NPH integrator with scalar/tensor strain; historical name retained.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        pressure_gpa: float = 0.0,
        taup_fs: float = 1000.0,
        reference_temperature_k: float = 300.0,
        fix_com: bool = True,
        cell_mode: str = "isotropic",
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_p_ev_ang3 = float(pressure_gpa * GPA_TO_EV_PER_ANGSTROM_CUBED)
        self.taup = float(taup_fs)
        self.natoms = structure.num_atoms

        # Barostat virtual mass W
        k_t = BOLTZMANN_CONSTANT_EV_K * reference_temperature_k
        self.w_mass = (3.0 * self.natoms + 3.0) * k_t * (self.taup**2)

        self._validate_bath(float(reference_temperature_k), self.taup)
        if reference_temperature_k <= 0 or not np.isfinite(self.target_p_ev_ang3):
            raise ValueError("NPH requires a positive reference temperature and finite pressure.")
        self.p_eps = 0.0  # Legacy isotropic cell momentum
        self._configure_cell(cell_mode)

    def _configure_cell(self, cell_mode):
        self.cell_mode = resolve_cell_mode(cell_mode)
        self._enable_pressure_control(self.cell_mode)
        if self.cell_mode in ("in_plane", "axial"):
            pbc = self.structure.pbc
            projector, _ = periodic_load_geometry(self.cell, pbc, self.cell_mode)
            # Q/sqrt(d) is Frobenius-normalized, so the same MTK tensor
            # equations and mass apply. Particle motion remains 3D.
            self.strain_generators = projector[None] / np.sqrt(sum(pbc))
        else:
            self.strain_generators = strain_basis(self.cell, self.cell_mode)
        self.cell_dof = len(self.strain_generators)
        # Each independent normal strain has W_iso/3: the equal-axis
        # tensor limit exactly reproduces the existing scalar barostat.
        self.cell_mass = self.w_mass / 3.
        self.cell_momenta = np.zeros(self.cell_dof)

    def _barostat_kinetic(self):
        if self.cell_mode == "isotropic":
            return .5 * self.p_eps**2 / self.w_mass
        return .5 * float(self.cell_momenta @ self.cell_momenta) / self.cell_mass

    def _scale_barostat_momenta(self, factor):
        if self.cell_mode == "isotropic":
            self.p_eps *= factor
        else:
            self.cell_momenta *= factor

    def _tensor_barostat_force(self):
        pressure = self.get_pressure_tensor_ev_ang3()
        drive = (self.get_volume() * (pressure - self.target_p_ev_ang3 * np.eye(3))
                 + 2 * self.get_kinetic_energy() / self.ndof * np.eye(3))
        return np.einsum("aij,ij->a", self.strain_generators, drive)

    def _propagate_tensor_physical(self):
        half = .5 * self.dt
        self.cell_momenta += half * self._tensor_barostat_force()
        rate = np.einsum("a,aij->ij", self.cell_momenta, self.strain_generators) / self.cell_mass
        drag = -rate - np.trace(rate) / self.ndof * np.eye(3)
        velocity_map, velocity_force_map = affine_matrices(drag, half)
        position_map, position_velocity_map = affine_matrices(rate, self.dt)
        self.velocities = self.velocities @ velocity_map + half * (self.forces / self.masses) @ velocity_force_map
        self.positions = self.positions @ position_map + self.dt * self.velocities @ position_velocity_map
        updated = self.cell @ position_map
        if self.cell_mode in ("in_plane", "axial"):
            fixed = ~np.asarray(self.structure.pbc, dtype=bool)
            updated[fixed] = self.cell[fixed]
        self.cell = updated
        self.compute_forces()
        self.velocities = self.velocities @ velocity_map + half * (self.forces / self.masses) @ velocity_force_map
        self.cell_momenta += half * self._tensor_barostat_force()
        if self.fix_com:
            self.remove_com_velocity()

    def _barostat_force(self) -> float:
        kinetic_twice = 2.0 * self.get_kinetic_energy()
        return (3.0 * self.get_volume() *
                (self.get_pressure_gpa() * GPA_TO_EV_PER_ANGSTROM_CUBED - self.target_p_ev_ang3)
                + (3.0 / self.ndof) * kinetic_twice)

    def _propagate_physical(self) -> None:
        """Symmetric isotropic MTK splitting with exact affine subflows."""
        if self.cell_mode != "isotropic":
            self._propagate_tensor_physical()
            return
        from scipy.special import exprel
        half = 0.5 * self.dt
        self.p_eps += half * self._barostat_force()
        rate = self.p_eps / self.w_mass
        drag = (1.0 + 3.0 / self.ndof) * rate * half
        self.velocities = (self.velocities * math.exp(-drag)
                           + half * self.forces / self.masses * exprel(-drag))
        dilation = rate * self.dt
        self.positions = (self.positions * math.exp(dilation)
                          + self.dt * self.velocities * exprel(dilation))
        self.cell *= math.exp(dilation)
        self.compute_forces()
        self.velocities = (self.velocities * math.exp(-drag)
                           + half * self.forces / self.masses * exprel(-drag))
        self.p_eps += half * self._barostat_force()
        if self.fix_com:
            self.remove_com_velocity()

    def step(self) -> None:
        self._propagate_physical()

    def get_conserved_quantity(self) -> float:
        """Returns conserved enthalpy: H = E_kin + E_pot + P_ext * V + 0.5 * p_eps^2 / W."""
        vol = self.get_volume()
        return (
            self.get_kinetic_energy()
            + self.potential_energy
            + self.target_p_ev_ang3 * vol
            + self._barostat_kinetic()
        )
