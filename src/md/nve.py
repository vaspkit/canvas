"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.nve
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. VelocityVerlet:
   - Symplectic, time-reversible, second-order integration algorithm for the
     Microcanonical Ensemble (N, V, E).
   - Preserves phase-space volume (Liouville's theorem) with energy conservation
     bounded by O(dt^2) numerical fluctuations.
   - Center-of-mass velocity correction and instantaneous kinetic/conserved tracking.

Mathematical & Theoretical Foundations:
========================================
1. Velocity Verlet Algorithmic Propagator:
   Half-kick velocity:
       v(t + dt/2) = v(t) + 0.5 * (F(t) / m) * dt
   Full drift position:
       r(t + dt) = r(t) + v(t + dt/2) * dt
   Force evaluation at updated coordinates:
       F(t + dt) = - grad U(r(t + dt))
   Final half-kick velocity:
       v(t + dt) = v(t + dt/2) + 0.5 * (F(t + dt) / m) * dt

2. Microcanonical Conserved Hamiltonian:
       E_{total} = E_{kin} + E_{pot} = 0.5 * sum_i m_i * ||v_i||^2 + U(r_1, ..., r_N) = Constant
"""

from __future__ import annotations

import numpy as np

from canvas.core.structure import Structure
from canvas.md.base import BaseIntegrator


class VelocityVerlet(BaseIntegrator):
    """
    Standard symplectic Velocity-Verlet integrator for the NVE ensemble.
    """

    def __init__(
        self,
        structure: Structure,
        potential: object,
        timestep_fs: float = 1.0,
        fix_com: bool = True,
    ) -> None:
        super().__init__(
            structure=structure,
            potential=potential,
            timestep_fs=timestep_fs,
            fix_com=fix_com,
        )

    def step(self) -> None:
        """Executes one complete velocity-Verlet cycle."""
        self._fixed_verlet()
        if self.fix_com and self._motion is None:
            self.remove_com_velocity()

    def get_conserved_quantity(self) -> float:
        """In NVE, the total invariant is the exact total mechanical energy: H = E_kin + E_pot."""
        return self.get_kinetic_energy() + self.potential_energy