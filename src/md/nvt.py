"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.nvt
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. BussiNVT (CSVR - Canonical Sampling through Velocity Rescaling):
   - Integrates stochastic velocity scaling with exact canonical distribution sampling.
2. NoseHooverChainNVT:
   - Continuous deterministic Hamiltonian thermostat using multi-variable Nosé-Hoover
     chains with 4th-order Suzuki-Yoshida operator factorization.
3. LangevinNVT:
   - Langevin thermostat using BAOAB splitting and exact Ornstein-Uhlenbeck noise,
     modeling Brownian motion and viscous dissipation.
4. AndersenNVT:
   - Stochastic impulsive collision heat-bath thermostat.
5. BerendsenNVT:
   - First-order weak-coupling temperature scaling for rapid equilibration.

Mathematical & Theoretical Foundations:
========================================
1. Bussi-Donadio-Parrinello Velocity Rescaling (CSVR):
   Equations of motion modify kinetic energy K via stochastic differential equation:
       dK = (K_{target} - K) * (dt / tau) + 2 * sqrt(K * K_{target} / N_{dof}) * (dW / sqrt(tau))
   Scaling factor alpha:
       alpha^2 = exp(-dt/tau) + (K_{target} / (N_dof * K)) * (1 - exp(-dt/tau)) * (R_1^2 + sum_{i=2}^{N_dof} R_i^2)
                 + 2 * exp(-dt / (2*tau)) * R_1 * sqrt((K_{target} / (N_dof * K)) * (1 - exp(-dt/tau)))
   where R_1 ~ Normal(0, 1), sum_{i=2}^{N_dof} R_i^2 ~ Gamma((N_dof - 1)/2, 2).

2. Nosé-Hoover Chain Equations of Motion:
       dr_i / dt = p_i / m_i
       dp_i / dt = F_i - (p_{eta, 1} / Q_1) * p_i
       d(eta_j) / dt = p_{eta, j} / Q_j
       d(p_{eta, 1}) / dt = sum_i (p_i^2 / m_i) - N_{dof} k_B T - (p_{eta, 2} / Q_2) * p_{eta, 1}
       d(p_{eta, j}) / dt = (p_{eta, j-1}^2 / Q_{j-1}) - k_B T - (p_{eta, j+1} / Q_{j+1}) * p_{eta, j}
   Conserved Pseudo-Energy:
       H_{conserved} = E_{kin} + U(r) + sum_j [ 0.5 * p_{eta, j}^2 / Q_j + N_{dof} k_B T eta_1 + k_B T sum_{j>1} eta_j ]
"""

from __future__ import annotations

import math
from typing import Any, Optional
import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.core.structure import Structure
from canvas.md.base import BaseIntegrator

# Suzuki-Yoshida 4th-order operator splitting weights
YOSHIDA_WEIGHTS = [
    1.0 / (2.0 - 2.0 ** (1.0 / 3.0)),
    -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0)),
    1.0 / (2.0 - 2.0 ** (1.0 / 3.0)),
]


class BussiNVT(BaseIntegrator):
    """
    Canonical Sampling through Velocity Rescaling (CSVR) Thermostat (Bussi et al., 2007).
    Guarantees strict canonical ensemble distribution while maintaining symplectic trajectories.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        taut_fs: float = 100.0,
        fix_com: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.taut = float(taut_fs)
        self._validate_bath(self.target_t, self.taut)
        self.rng = np.random.default_rng(seed)
        self.cum_work_thermostat = 0.0

    def _calculate_alpha(self, current_ekin: float) -> float:
        """Calculates Bussi stochastic velocity scale factor alpha."""
        if current_ekin < 1e-12:
            return 1.0

        target_ekin = 0.5 * self.ndof * BOLTZMANN_CONSTANT_EV_K * self.target_t
        c = math.exp(-self.dt / self.taut)
        r1 = self.rng.normal(0.0, 1.0)

        # Draw sum of squares from Gamma distribution: Gamma(k=(N-1)/2, theta=2)
        if self.ndof > 1:
            r_rest_sq = 2.0 * self.rng.gamma(0.5 * (self.ndof - 1), 1.0)
        else:
            r_rest_sq = 0.0

        term = (1.0 - c) * target_ekin / (current_ekin * self.ndof)
        alpha_sq = c + term * (r_rest_sq + r1**2) + 2.0 * r1 * math.sqrt(c * term)
        sign = 1.0 if math.sqrt(c) + r1 * math.sqrt(term) >= 0 else -1.0
        return sign * math.sqrt(max(0.0, alpha_sq))

    def step(self) -> None:
        # 1. Stochastic thermostat scaling (Kick phase 1)
        ekin = self.get_kinetic_energy()
        if ekin <= 1e-12 and self.target_t > 0:
            # A direction must be drawn when all particle momenta vanish.
            self.velocities = self.rng.normal(size=self.velocities.shape) * np.sqrt(
                BOLTZMANN_CONSTANT_EV_K * self.target_t / self.masses)
            if self._motion is not None:
                self._project_kick()
            elif self.fix_com:
                self.remove_com_velocity()
            target_k = 0.5 * BOLTZMANN_CONSTANT_EV_K * self.target_t * (1.0 - math.exp(-self.dt / self.taut)) * self.rng.chisquare(self.ndof)
            self.velocities *= math.sqrt(target_k / self.get_kinetic_energy())
        else:
            self.velocities *= self._calculate_alpha(ekin)
        self.cum_work_thermostat += self.get_kinetic_energy() - ekin

        self._fixed_verlet()
        if self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        """Conserved quantity: E_tot - cumulative energy transferred to heat bath."""
        return self.get_kinetic_energy() + self.potential_energy - self.cum_work_thermostat


class NoseHooverChainNVT(BaseIntegrator):
    """
    Martyna-Tuckerman-Klein Liouville-operator derived Nose-Hoover Chain Integrator.
    Employs 4th-order Suzuki-Yoshida multi-time-stepping for high numerical stability.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        taut_fs: float = 100.0,
        chain_length: int = 3,
        num_subcycles: int = 1,
        fix_com: bool = True,
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.taut = float(taut_fs)
        self._validate_bath(self.target_t, self.taut)
        self.m_chain = int(chain_length)
        self.n_loop = int(num_subcycles)
        if self.target_t <= 0 or chain_length != self.m_chain or self.m_chain < 1 or num_subcycles != self.n_loop or self.n_loop < 1:
            raise ValueError("NHC requires positive temperature, chain length and subcycle count.")

        self.k_t = BOLTZMANN_CONSTANT_EV_K * self.target_t

        # Initialize chain masses Q_j (in eV * fs^2)
        self.q_mass = np.zeros(self.m_chain, dtype=np.float64)
        self.q_mass[0] = self.ndof * self.k_t * (self.taut**2)
        self.q_mass[1:] = self.k_t * (self.taut**2)

        self.eta = np.zeros(self.m_chain, dtype=np.float64)
        self.p_eta = np.zeros(self.m_chain, dtype=np.float64)

    def _propagate_nhc(self, dt_half: float) -> None:
        """Sub-cycles the thermostat chain using Suzuki-Yoshida integration."""
        sub_dt = dt_half / self.n_loop
        m_len = self.m_chain

        for _ in range(self.n_loop):
            for w in YOSHIDA_WEIGHTS:
                delta = w * sub_dt
                d2, d4 = delta / 2.0, delta / 4.0

                # Forward update of NHC momenta
                for j in range(m_len - 1, -1, -1):
                    if j < m_len - 1:
                        self.p_eta[j] *= math.exp(-d4 * self.p_eta[j + 1] / self.q_mass[j + 1])
                    curr_ekin = np.sum(self.masses * (self.velocities**2))
                    g_j = (curr_ekin - self.ndof * self.k_t) if j == 0 else ((self.p_eta[j - 1] ** 2) / self.q_mass[j - 1] - self.k_t)
                    self.p_eta[j] += d2 * g_j
                    if j < m_len - 1:
                        self.p_eta[j] *= math.exp(-d4 * self.p_eta[j + 1] / self.q_mass[j + 1])

                # Drift chain coordinates
                self.eta += delta * (self.p_eta / self.q_mass)

                # Rescale velocities
                scale = math.exp(-delta * (self.p_eta[0] / self.q_mass[0]))
                self.velocities *= scale

                # Backward update of NHC momenta
                for j in range(m_len):
                    if j < m_len - 1:
                        self.p_eta[j] *= math.exp(-d4 * self.p_eta[j + 1] / self.q_mass[j + 1])
                    curr_ekin = np.sum(self.masses * (self.velocities**2))
                    g_j = (curr_ekin - self.ndof * self.k_t) if j == 0 else ((self.p_eta[j - 1] ** 2) / self.q_mass[j - 1] - self.k_t)
                    self.p_eta[j] += d2 * g_j
                    if j < m_len - 1:
                        self.p_eta[j] *= math.exp(-d4 * self.p_eta[j + 1] / self.q_mass[j + 1])

    def step(self) -> None:
        dt = self.dt

        # 1. Thermostat half-step propagation
        self._propagate_nhc(0.5 * dt)

        self._fixed_verlet()

        # Thermostat second half-step propagation
        self._propagate_nhc(0.5 * dt)

        if self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        """Computes continuous conserved extended Hamiltonian for the NHC ensemble."""
        e_phys = self.get_kinetic_energy() + self.potential_energy
        e_thermo = (
            self.ndof * self.k_t * self.eta[0]
            + self.k_t * np.sum(self.eta[1:])
            + 0.5 * np.sum((self.p_eta**2) / self.q_mass)
        )
        return float(e_phys + e_thermo)


class LangevinNVT(BaseIntegrator):
    """
    Langevin dynamics using BAOAB operator splitting.
    Accounts for solvent drag and thermal stochastic agitation.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        friction_per_fs: float = 0.01,
        fix_com: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.friction = float(friction_per_fs)
        self.rng = np.random.default_rng(seed)

        self._validate_bath(self.target_t, 1.0)
        if not np.isfinite(self.friction) or self.friction < 0:
            raise ValueError("Langevin friction must be finite and nonnegative.")
        self._update_coefficients()

    def _update_coefficients(self) -> None:
        self.decay = math.exp(-self.friction * self.dt)
        self.noise_sigma = np.sqrt(-math.expm1(-2 * self.friction * self.dt) *
                                   BOLTZMANN_CONSTANT_EV_K * self.target_t / self.masses)

    def step(self) -> None:
        """BAOAB splitting with an exact Ornstein-Uhlenbeck momentum step."""
        half = 0.5 * self.dt
        self.velocities += half * self.forces / self.masses
        self._project_kick()
        self.positions += half * self.velocities
        noise = self.rng.normal(size=self.velocities.shape) * self.noise_sigma
        if self._motion is not None:
            # Restrict the OU innovation as well as the deterministic kick.
            noise = self._motion.velocities(noise, self.fix_com)
        elif self.fix_com:
            noise -= np.sum(self.masses * noise, axis=0) / np.sum(self.masses)
        self.velocities = self.decay * self.velocities + noise
        self.positions += half * self.velocities
        if self._motion is not None:
            self.positions[:] = self._motion.anchor(self.positions)
        self.compute_forces()
        self.velocities += half * self.forces / self.masses
        if self._motion is not None:
            self._project_kick()
        elif self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        """Langevin dynamics is non-Hamiltonian and dissipative; returns mechanical energy."""
        return self.get_kinetic_energy() + self.potential_energy


class BerendsenNVT(BaseIntegrator):
    """
    Berendsen weak-coupling velocity scaling thermostat.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        taut_fs: float = 100.0,
        fix_com: bool = True,
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.taut = float(taut_fs)
        self._validate_bath(self.target_t, self.taut)

    def step(self) -> None:
        # 1. Velocity scaling
        curr_t = self.get_temperature()
        if curr_t > 1e-6:
            scl = math.sqrt(max(0.0, 1.0 + (self.dt / self.taut) * (self.target_t / curr_t - 1.0)))
            scl = max(0.8, min(1.2, scl))
            self.velocities *= scl

        self._fixed_verlet()
        if self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        return self.get_kinetic_energy() + self.potential_energy


class AndersenNVT(BaseIntegrator):
    """
    Andersen stochastic collision thermostat.
    Randomly reselects particle velocities from the Maxwell-Boltzmann distribution.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float = 1.0,
        temperature_k: float = 300.0,
        collision_prob: float = 0.01,
        fix_com: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(structure, potential, timestep_fs, fix_com)
        self.target_t = float(temperature_k)
        self.collision_prob = float(collision_prob)
        if self._motion is not None and self.fix_com:
            raise ValueError(
                "Pairwise Andersen collisions with fixed COM do not support "
                "constrained degrees of freedom."
            )
        self._validate_bath(self.target_t, 1.0)
        if not np.isfinite(self.collision_prob) or not 0 <= self.collision_prob <= 1:
            raise ValueError("Andersen collision probability must lie in [0, 1].")
        self.rng = np.random.default_rng(seed)

    def step(self) -> None:
        self._fixed_verlet()

        # With fixed COM, pairwise Gibbs collisions preserve the constrained
        # Maxwell distribution and total momentum, including unequal masses.
        mask = self.rng.random(len(self.velocities)) < self.collision_prob
        if self.fix_com:
            n = len(self.velocities)
            for i in np.flatnonzero(mask):
                j = int(self.rng.integers(n - 1))
                if j >= i:
                    j += 1
                mi, mj = self.masses[i, 0], self.masses[j, 0]
                center = (mi * self.velocities[i] + mj * self.velocities[j]) / (mi + mj)
                relative = self.rng.normal(size=3) * math.sqrt(
                    BOLTZMANN_CONSTANT_EV_K * self.target_t * (1 / mi + 1 / mj))
                self.velocities[i] = center + mj / (mi + mj) * relative
                self.velocities[j] = center - mi / (mi + mj) * relative
        else:
            self.velocities[mask] = (self.rng.normal(size=(np.count_nonzero(mask), 3)) *
                                     np.sqrt(BOLTZMANN_CONSTANT_EV_K * self.target_t / self.masses[mask]))

        if self._motion is not None:
            self._project_kick()
        elif self.fix_com:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        return self.get_kinetic_energy() + self.potential_energy
