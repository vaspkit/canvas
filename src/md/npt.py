"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.npt
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. IsotropicMTKNPT:
   - Martyna-Tobias-Klein (MTK) isothermal-isobaric ensemble with isotropic
     volume dilation and Nosé-Hoover chain thermostat.
2. BerendsenNPT:
   - First-order pressure coupling via cell and coordinate scaling.

Mathematical & Theoretical Foundations:
========================================
1. MTK Equations of Motion:
   Coordinate & cell propagation:
       dr_i / dt = p_i / m_i + (p_eps / W) * r_i
       dh_{alpha, beta} / dt = sum_gamma (p_g)_{alpha, gamma} * h_{gamma, beta} / W
   Internal driving stress:
       d(p_eps) / dt = 3 * V * (P_{internal} - P_{target}) + (1 / N_{dof}) * sum_i (p_i^2 / m_i)
   Conserved MTK Hamiltonian:
       H_{MTK} = E_{kin} + U(r) + P_{ext} * V + 0.5 * p_eps^2 / W + H_{thermostat} + H_{barostat}
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union
import numpy as np

from canvas.constants import (
    BOLTZMANN_CONSTANT_EV_K,
    EV_PER_ANGSTROM_CUBED_TO_GPA,
    GPA_TO_EV_PER_ANGSTROM_CUBED,
)
from canvas.core.structure import Structure
from canvas.md.base import BaseIntegrator
from canvas.md.nph import ParrinelloRahmanNPH
from canvas.md.nvt import NoseHooverChainNVT, YOSHIDA_WEIGHTS


class IsotropicMTKNPT(ParrinelloRahmanNPH):
    """
    MTK NPT with scalar/tensor cell dynamics and separate NHC chains.
    The historical public name and isotropic default remain compatible.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        pressure_gpa: float = 0.0,
        taut_fs: float = 100.0,
        taup_fs: float = 1000.0,
        chain_length: int = 3,
        fix_com: bool = True,
        num_subcycles: int = 1,
        cell_mode: str = "isotropic",
    ) -> None:
        BaseIntegrator.__init__(self, structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.target_p_ev_ang3 = float(pressure_gpa * GPA_TO_EV_PER_ANGSTROM_CUBED)
        self.taut = float(taut_fs)
        self.taup = float(taup_fs)

        self._validate_bath(self.target_t, self.taut)
        self._validate_bath(self.target_t, self.taup)
        if self.target_t <= 0 or not np.isfinite(self.target_p_ev_ang3):
            raise ValueError("MTK requires positive temperature and finite pressure.")
        if int(chain_length) != chain_length or chain_length < 1 or int(num_subcycles) != num_subcycles or num_subcycles < 1:
            raise ValueError("Chain length and subcycle count must be positive integers.")
        self.n_loop = int(num_subcycles)
        self.k_t = BOLTZMANN_CONSTANT_EV_K * self.target_t
        self.natoms = structure.num_atoms

        # MTK barostat virtual mass W (eV * fs^2)
        self.w_mass = (3.0 * self.natoms + 3.0) * self.k_t * (self.taup**2)

        # Barostat coordinate and momentum
        self.eps = 0.0
        self.p_eps = 0.0
        self._configure_cell(cell_mode)

        # Barostat NHC chain
        self.m_chain = int(chain_length)
        self.r_mass = np.zeros(self.m_chain, dtype=np.float64)
        self.r_mass[0] = self.cell_dof * self.k_t * (self.taut**2)
        self.r_mass[1:] = self.k_t * (self.taut**2)
        self.xi = np.zeros(self.m_chain, dtype=np.float64)
        self.p_xi = np.zeros(self.m_chain, dtype=np.float64)

        # Particle NHC chain
        self.thermostat = NoseHooverChainNVT(
            structure=structure,
            potential=potential,
            timestep_fs=timestep_fs,
            temperature_k=temperature_k,
            taut_fs=taut_fs,
            chain_length=chain_length,
            num_subcycles=num_subcycles,
            fix_com=fix_com,
        )

    def _integrate_barostat_chain(self, delta: float) -> None:
        """Propagates thermostat chain coupled to barostat momentum."""
        m_len = self.m_chain
        for w in np.tile(YOSHIDA_WEIGHTS, self.n_loop):
            step_w = w * delta / self.n_loop
            d2, d4 = step_w / 2.0, step_w / 4.0
            # Forward
            for j in range(m_len - 1, -1, -1):
                if j < m_len - 1:
                    self.p_xi[j] *= math.exp(-d4 * self.p_xi[j + 1] / self.r_mass[j + 1])
                g_j = (2 * self._barostat_kinetic() - self.cell_dof * self.k_t) if j == 0 else ((self.p_xi[j - 1] ** 2) / self.r_mass[j - 1] - self.k_t)
                self.p_xi[j] += d2 * g_j
                if j < m_len - 1:
                    self.p_xi[j] *= math.exp(-d4 * self.p_xi[j + 1] / self.r_mass[j + 1])

            self.xi += step_w * (self.p_xi / self.r_mass)
            self._scale_barostat_momenta(math.exp(-step_w * self.p_xi[0] / self.r_mass[0]))

            # Backward
            for j in range(m_len):
                if j < m_len - 1:
                    self.p_xi[j] *= math.exp(-d4 * self.p_xi[j + 1] / self.r_mass[j + 1])
                g_j = (2 * self._barostat_kinetic() - self.cell_dof * self.k_t) if j == 0 else ((self.p_xi[j - 1] ** 2) / self.r_mass[j - 1] - self.k_t)
                self.p_xi[j] += d2 * g_j
                if j < m_len - 1:
                    self.p_xi[j] *= math.exp(-d4 * self.p_xi[j + 1] / self.r_mass[j + 1])

    def step(self) -> None:
        dt2 = 0.5 * self.dt

        # 1. Propagate barostat and particle thermostats
        self._integrate_barostat_chain(dt2)
        self.thermostat.velocities = self.velocities
        self.thermostat._propagate_nhc(dt2)
        self.velocities = self.thermostat.velocities

        self._propagate_physical()

        # 6. Final thermostat sub-cycling
        self.thermostat.velocities = self.velocities
        self.thermostat._propagate_nhc(dt2)
        self.velocities = self.thermostat.velocities
        self._integrate_barostat_chain(dt2)

        if self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        vol = self.get_volume()
        h_phys = self.get_kinetic_energy() + self.potential_energy + self.target_p_ev_ang3 * vol
        h_baro = (self._barostat_kinetic() + np.sum(.5 * self.p_xi**2 / self.r_mass)
                  + self.k_t * (self.cell_dof * self.xi[0] + np.sum(self.xi[1:])))
        th = self.thermostat
        h_thermo = (self.ndof * self.k_t * th.eta[0] + self.k_t * np.sum(th.eta[1:])
                    + 0.5 * np.sum(th.p_eta**2 / th.q_mass))
        return float(h_phys + h_baro + h_thermo)


class BerendsenNPT(BaseIntegrator):
    """
    Berendsen isotropic volume-and-cell pressure coupling integrator.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        pressure_gpa: float = 0.0,
        taut_fs: float = 100.0,
        taup_fs: float = 1000.0,
        compressibility_gpa_inv: float = 0.005,
        fix_com: bool = True,
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.target_p_gpa = float(pressure_gpa)
        self.taut = float(taut_fs)
        self.taup = float(taup_fs)
        self.beta = float(compressibility_gpa_inv)
        self._validate_bath(self.target_t, self.taut)
        self._validate_bath(self.target_t, self.taup)
        if not np.isfinite(self.target_p_gpa) or not np.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("Pressure must be finite and compressibility positive.")
        self._enable_pressure_control()

    def step(self) -> None:
        # 1. Thermal velocity scaling
        curr_t = self.get_temperature()
        if curr_t > 1e-6:
            scl_t = math.sqrt(max(0.0, 1.0 + (self.dt / self.taut) * (self.target_t / curr_t - 1.0)))
            self.velocities *= max(0.8, min(1.2, scl_t))

        # 2. Pressure volume scaling
        curr_p = self.get_pressure_gpa()
        volume_scale = 1.0 + (self.dt / self.taup) * self.beta * (curr_p - self.target_p_gpa)
        if volume_scale <= 0:
            raise ValueError("Berendsen pressure step would invert the cell; reduce timestep or coupling.")
        mu = float(np.cbrt(volume_scale))
        mu = max(0.95, min(1.05, mu))

        # Scale cell and coordinates
        self.cell *= mu
        self.positions *= mu

        self.compute_forces()  # Scaling changed the forces used by the first half kick.

        # 3. Standard Verlet update
        dt = self.dt
        self.velocities += 0.5 * dt * (self.forces / self.masses)
        self.positions += dt * self.velocities
        self.compute_forces()
        self.velocities += 0.5 * dt * (self.forces / self.masses)

        if self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        return self.get_kinetic_energy() + self.potential_energy
