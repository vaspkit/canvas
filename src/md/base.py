"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.base
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. MDState:
   - Immutable/snapshot data structure capturing instant physical observables:
     positions, velocities, forces, cell matrix, stress tensor, potential energy,
     kinetic energy, instantaneous temperature, pressure, and conserved Hamiltonian.
2. BaseIntegrator (Abstract Base Propagator):
   - Foundation class governing time advancement, Liouville operator splitting,
     and the observer/callback pattern.
   - Observer Hook Management: attach(), call_observers(), step-by-step generator irun().
   - Kinematic sanity tools: Center-of-mass momentum evaluation and removal.
   - Exact kinetic energy and instantaneous temperature/pressure calculators.

Mathematical & Theoretical Foundations:
========================================
1. Classical Equations of Motion:
   For an N-particle system with Hamiltonian H(r, p) = sum_i p_i^2 / (2 m_i) + U(r):
       dr_i / dt = p_i / m_i = v_i
       dp_i / dt = - grad_{r_i} U(r) = F_i

2. Liouville Operator Decomposition:
   The classical Liouvillian iL = iL_r + iL_p acts on phase space variables:
       iL_r = sum_i v_i * (d / d r_i)
       iL_p = sum_i (F_i / m_i) * (d / d v_i)
   Symplectic Velocity-Verlet propagator factorizes via Strang-splitting:
       exp(iL * dt) = exp(iL_p * dt/2) * exp(iL_r * dt) * exp(iL_p * dt/2) + O(dt^3)

3. Temperature and Pressure Tensor from Microscopic Coordinates:
       T_inst = (2 * E_kin) / (N_dof * k_B)
       P_inst = (2 * E_kin - Tr(Virial)) / (3 * V)
   where Virial tensor W_{alpha, beta} = - sum_i r_{i, alpha} * F_{i, beta} + V * sigma_{ext}.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.constants import (
    AMU_TO_EV_FS2_PER_ANG2,
    BOLTZMANN_CONSTANT_EV_K,
    EV_PER_ANGSTROM_CUBED_TO_GPA,
)
from canvas.core.structure import Structure
from canvas.md.constraints import fixed_cell_motion


class _TrajectoryStructure(Structure):
    """Native Structure with explicit periodic-axis metadata for MD snapshots."""

    @property
    def pbc(self):
        return tuple(getattr(self, "info", {}).get("_md_pbc", super().pbc))

    def copy(self):
        return copy_md_structure(self)


def copy_md_structure(structure: Structure, pbc=None) -> Structure:
    """Copy native fields while retaining velocities and explicit boundary axes."""
    structure = Structure.coerce(structure)
    flags = tuple(structure.pbc if pbc is None else pbc)
    if len(flags) != 3:
        raise ValueError("Three periodic-axis flags are required.")
    result = _TrajectoryStructure._from_native(
        lattice=structure.lattice.copy(), frac_coords=structure.frac_coords.copy(),
        elements=list(structure.elements), atom_counts=structure.atom_counts,
        selective_mask=structure.selective_mask.copy(), comment=structure.comment,
        pbc_dimension=sum(flags),
        site_properties={key: value.copy() for key, value in structure.site_properties.items()},
    )
    result.info = dict(getattr(structure, "info", {}))
    result.info["_md_pbc"] = flags
    if getattr(structure, "velocities", None) is not None:
        result.velocities = np.array(structure.velocities, dtype=float, copy=True)
    return result


@dataclass
class MDState:
    """Snapshot container for instantaneous thermodynamic and kinematic quantities."""
    step: int
    time_fs: float
    positions: np.ndarray          # Shape (N, 3) in Angstroms
    velocities: np.ndarray         # Shape (N, 3) in Angstroms/fs
    forces: np.ndarray             # Shape (N, 3) in eV/Angstrom
    cell: np.ndarray               # Shape (3, 3) in Angstroms
    potential_energy: float        # in eV
    kinetic_energy: float          # in eV
    temperature_k: float           # in Kelvin
    pressure_gpa: float            # in GPa
    stress_gpa: np.ndarray         # Shape (3, 3) in GPa
    conserved_energy: float        # in eV
    pressure_tensor_gpa: Optional[np.ndarray] = None


class BaseIntegrator(ABC):
    """
    Abstract Base Class for all numerical molecular dynamics propagators.
    Implements the lifecycle loop, observer callbacks, and atomic force management.
    """

    def __init__(
        self,
        structure: Structure,
        potential: Any,
        timestep_fs: float,
        fix_com: bool = True,
    ) -> None:
        self.structure = structure
        self.potential = potential
        self.dt = float(timestep_fs)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("MD timestep must be finite and positive.")
        self.fix_com = bool(fix_com)

        self.step_count = 0
        self.time_fs = 0.0

        # Cache internal masses in units of eV * fs^2 / Angstrom^2
        # mass_internal = mass_amu * 103.64269197
        self.masses_amu = np.asarray(structure.masses, dtype=np.float64)
        self.masses = (self.masses_amu * AMU_TO_EV_FS2_PER_ANG2)[:, None]  # (N, 1)

        # Initialize velocities if not present
        if not hasattr(structure, "velocities") or structure.velocities is None:
            self.velocities = np.zeros((structure.num_atoms, 3), dtype=np.float64)
        else:
            self.velocities = np.array(structure.velocities, dtype=np.float64, copy=True)

        self.positions = np.array(structure.cartesian_coords, dtype=np.float64, copy=True)
        self.cell = np.array(structure.lattice, dtype=np.float64, copy=True)

        # Observers: List of tuples (callable, interval_steps)
        self._observers: List[Tuple[Callable[[BaseIntegrator], None], int]] = []

        # Current force & potential cache
        self.forces = np.zeros_like(self.positions)
        self.potential_energy = 0.0
        self.stress_tensor_ev_per_ang3 = np.zeros((3, 3), dtype=np.float64)

        self._motion = fixed_cell_motion(structure)
        self.ndof = 3 * structure.num_atoms - (3 if fix_com else 0)
        if self._motion is not None:
            self.ndof = self._motion.degrees(fix_com)
            if self.ndof <= 0:
                raise ValueError("No unconstrained degrees of freedom for MD.")
        if self.ndof <= 0:
            raise ValueError("MD requires positive degrees of freedom; disable fix_com for a single atom.")
        if self.masses.shape != (structure.num_atoms, 1) or not np.all(np.isfinite(self.masses)) or np.any(self.masses <= 0):
            raise ValueError("Atomic masses must be finite and positive.")
        self._validate_geometry()
        if self.velocities.shape != self.positions.shape or not np.all(np.isfinite(self.velocities)):
            raise ValueError("Velocities must be a finite (N, 3) array.")
        if self._motion is not None:
            self.velocities = self._motion.velocities(self.velocities, self.fix_com)
        elif self.fix_com:
            self.remove_com_velocity()
        self._initialized = False
        self._requires_stress = False

    def attach(self, callback: Callable[[BaseIntegrator], None], interval: int = 1) -> None:
        """Attaches an observer callable invoked every `interval` integration steps."""
        if isinstance(interval, bool) or int(interval) != interval or interval < 1:
            raise ValueError(f"Observer interval must be >= 1, got {interval}")
        self._observers.append((callback, interval))

    def call_observers(self) -> None:
        """Triggers all attached observers whose interval criteria are met."""
        for callback, interval in self._observers:
            if self.step_count % interval == 0:
                callback(self)

    def compute_forces(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Queries the interatomic potential for energy, forces, and virial stress tensor.
        Synchronizes current positions and lattice to the underlying Structure object.
        """
        self._validate_geometry()
        # Cartesian assignment converts through the current lattice.
        self.structure.lattice = self.cell.copy()
        self.structure.cartesian_coords = self.positions
        self.structure.velocities = self.velocities.copy()

        calc_res = self.potential.compute(self.structure)
        if isinstance(calc_res, (tuple, list)):
            energy = float(calc_res[0])
            forces = np.asarray(calc_res[1], dtype=np.float64)
            stress = calc_res[2] if len(calc_res) > 2 else None
        else:
            energy = float(calc_res.energy)
            forces = np.asarray(calc_res.forces, dtype=np.float64)
            stress = getattr(calc_res, "stress", None)

        if not np.isfinite(energy) or forces.shape != self.positions.shape or not np.all(np.isfinite(forces)):
            raise ValueError("Potential returned invalid energy or forces.")
        missing_stress = stress is None
        if stress is None:
            if self._requires_stress:
                raise ValueError("Pressure-controlled MD requires a potential stress tensor.")
            stress = np.full((3, 3), np.nan)
        stress = np.asarray(stress, dtype=np.float64)
        if stress.shape != (3, 3) or (not np.all(np.isfinite(stress)) and not missing_stress):
            raise ValueError("Potential stress must be a finite (3, 3) tensor, or None for fixed-cell MD.")
        if self._requires_stress and not np.all(np.isfinite(stress)):
            raise ValueError("Pressure-controlled MD requires finite stress.")
        self.potential_energy = energy
        self.forces = forces.copy()
        self.stress_tensor_ev_per_ang3 = stress.copy()
        return energy, forces, stress

    def _validate_geometry(self) -> None:
        if self.cell.shape != (3, 3) or not np.all(np.isfinite(self.cell)) or abs(np.linalg.det(self.cell)) < 1e-10:
            raise ValueError("MD cell must be finite and nonsingular.")
        if not np.all(np.isfinite(self.velocities)):
            raise ValueError("MD velocities must remain finite.")
        if self.positions.shape != (self.structure.num_atoms, 3) or not np.all(np.isfinite(self.positions)):
            raise ValueError("MD positions must be a finite (N, 3) array.")

    def _validate_bath(self, temperature: float, damping: float) -> None:
        if not np.isfinite(temperature) or temperature < 0 or not np.isfinite(damping) or damping <= 0:
            raise ValueError("Bath temperature must be nonnegative and damping positive, both finite.")

    def _enable_pressure_control(self, cell_mode="isotropic") -> None:
        if self._motion is not None:
            raise ValueError("Variable-cell MD requires freely moving atoms.")
        if cell_mode not in ("in_plane", "axial") and not all(self.structure.pbc):
            raise ValueError("Isotropic pressure control requires three periodic directions.")
        self._requires_stress = True

    def get_kinetic_energy(self) -> float:
        """Evaluates total kinetic energy: E_kin = 0.5 * sum_i m_i * v_i^2 in eV."""
        return 0.5 * float(np.sum(self.masses * (self.velocities ** 2)))

    def get_temperature(self) -> float:
        """Evaluates instantaneous temperature: T = 2 * E_kin / (N_dof * k_B) in Kelvin."""
        return self._temperature(self.get_kinetic_energy())

    def _temperature(self, e_kin: float) -> float:
        return (2.0 * e_kin) / (self.ndof * BOLTZMANN_CONSTANT_EV_K)

    def get_volume(self) -> float:
        """Calculates volume of the simulation box in Angstroms^3."""
        return float(np.abs(np.linalg.det(self.cell)))

    def get_pressure_gpa(self) -> float:
        """
        Calculates instantaneous scalar hydrostatic pressure:
            P = (2 * E_kin - Tr(Virial)) / (3 * V) in GPa
        """
        return self._pressure_gpa(self.get_kinetic_energy(), self.get_volume())

    def _pressure_gpa(self, e_kin: float, vol: float) -> float:
        if not np.isfinite(vol) or vol < 1e-10:
            raise ValueError("Pressure requires a finite nonzero cell volume.")
        # The potential returns configurational Cauchy stress; add kinetic pressure here.
        tr_virial = np.trace(self.stress_tensor_ev_per_ang3) * vol
        p_ev_ang3 = (2.0 * e_kin / 3.0 - tr_virial / 3.0) / vol
        return float(p_ev_ang3 * EV_PER_ANGSTROM_CUBED_TO_GPA)

    def _record_pressure_tensor(self, volume: float) -> np.ndarray:
        """Instantaneous 3x3 pressure in GPa, including kinetic momentum flux.

        The recorder preserves NaN stress for fixed-cell models without a
        virial. Pressure control has its own stricter symmetry checks.
        """
        kinetic = self.velocities.T @ (self.masses * self.velocities)
        return (kinetic / volume - self.stress_tensor_ev_per_ang3) * (
            EV_PER_ANGSTROM_CUBED_TO_GPA
        )

    def get_pressure_tensor_ev_ang3(self) -> np.ndarray:
        """Kinetic plus configurational pressure, compression positive."""
        stress = self.stress_tensor_ev_per_ang3
        if stress.shape != (3, 3) or not np.all(np.isfinite(stress)):
            raise ValueError("A finite stress tensor is required for tensor pressure.")
        if not np.allclose(stress, stress.T, rtol=1e-7, atol=1e-10):
            raise ValueError("Tensor pressure control requires symmetric Cauchy stress.")
        kinetic = self.velocities.T @ (self.masses * self.velocities)
        return kinetic / self.get_volume() - .5 * (stress + stress.T)

    def remove_com_velocity(self) -> None:
        """Zeroes the net translational center-of-mass momentum."""
        if self._motion is not None:
            self.velocities[:] = self._motion.velocities(self.velocities, True)
            return
        total_mass = np.sum(self.masses)
        if total_mass > 0:
            p_com = np.sum(self.masses * self.velocities, axis=0)
            self.velocities -= (p_com / total_mass)

    def _project_kick(self) -> None:
        """Project velocities after a kick; retain full forces in eV/angstrom."""
        if self._motion is not None:
            self.velocities[:] = self._motion.velocities(self.velocities, self.fix_com)

    def _fixed_verlet(self) -> None:
        """Fixed-cell kick, drift, kick. Apply constraints before each drift.

        v_half = v + dt F/(2m), x_new = x + dt v_half, then use F(x_new).
        Internal [N,3] positions and velocities are in angstrom and angstrom/fs.
        Thermostats surround this physical update with their own bath steps.
        """
        self.velocities += 0.5 * self.dt * (self.forces / self.masses)
        self._project_kick()
        self.positions += self.dt * self.velocities
        if self._motion is not None:
            self.positions[:] = self._motion.anchor(self.positions)
        self.compute_forces()
        self.velocities += 0.5 * self.dt * (self.forces / self.masses)
        self._project_kick()

    def get_state(self) -> MDState:
        """Extracts an immutable current physical state snapshot."""
        stress_gpa = self.stress_tensor_ev_per_ang3 * EV_PER_ANGSTROM_CUBED_TO_GPA
        return MDState(
            step=self.step_count,
            time_fs=self.time_fs,
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            forces=self.forces.copy(),
            cell=self.cell.copy(),
            potential_energy=self.potential_energy,
            kinetic_energy=self.get_kinetic_energy(),
            temperature_k=self.get_temperature(),
            pressure_gpa=self.get_pressure_gpa(),
            stress_gpa=stress_gpa.copy(),
            conserved_energy=self.get_conserved_quantity(),
            pressure_tensor_gpa=self._record_pressure_tensor(self.get_volume()),
        )

    @abstractmethod
    def step(self) -> None:
        """Advances the state forward by one numerical integration time step dt."""
        pass

    @abstractmethod
    def get_conserved_quantity(self) -> float:
        """Returns the specific theoretical invariant (Hamiltonian or pseudo-energy) in eV."""
        pass

    def irun(self, num_steps: int):
        """Generator workflow yielding execution progress per time step."""
        if isinstance(num_steps, bool) or int(num_steps) != num_steps or num_steps < 0:
            raise ValueError("num_steps must be a nonnegative integer.")
        if not self._initialized:
            self.compute_forces()
            self._initialized = True
            if self.fix_com:
                self.remove_com_velocity()
            self.call_observers()

        target_step = self.step_count + num_steps
        while self.step_count < target_step:
            self.step()
            self.structure.velocities = self.velocities.copy()
            self.step_count += 1
            self.time_fs += self.dt
            self.call_observers()
            yield self.step_count == target_step

    def run(self, num_steps: int) -> None:
        """Executes the MD simulation trajectory for `num_steps` iterations."""
        for _ in self.irun(num_steps):
            pass
