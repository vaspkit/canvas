"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.kmc
Author: CANVAS Core Development Team

================================================================================
THEORETICAL FOUNDATIONS & COMPUTATIONAL MECHANICS:
================================================================================
1. Harmonic Transition State Theory (hTST) & Attempt Frequencies:
   Under the quasi-equilibrium assumption of transition state theory, the thermally
   activated rate constant k_{i} for an elementary transition event i over an
   activation barrier E_{a, i} at temperature T is given by:
       k_{i} = nu_0 * exp( - E_{a, i} / (k_B * T) )
   where:
       - nu_0 is the characteristic attempt frequency, physically associated with
         the localized Debye phonon frequency (typically 1e12 to 1e13 s^-1).
       - k_B is the Boltzmann constant (8.617333262145e-5 eV/K).
       - E_{a, i} is the local activation energy barrier in eV.

2. Bell-Evans-Polanyi (BEP) Linear Free-Energy Principle:
   To evaluate local barrier variations efficiently without invoking expensive
   on-the-fly nudged elastic band (NEB) saddle-point searches at every step,
   the activation energy is parameterized via the thermodynamic energy difference:
       Delta E = E_final - E_initial
       E_{a, i} = max(0.01 + max(0, Delta E),
                     E_0 + Delta E/2 + (alpha_bep - 1/2)*abs(Delta E))
   where:
       - E_0 is the baseline migration barrier in the homogeneous reference matrix.
       - alpha_bep in [0, 1] is the BEP transfer coefficient (typically 0.50).
       - The same transition-state energy is used in both directions, ensuring
         k_forward / k_reverse = exp(-Delta E / k_B T).

3. Rejection-Free BKL / Gillespie Stochastic Time Advancement:
   Unlike standard Metropolis-Hastings MCMC where moves are frequently rejected,
   the Bortz-Kalos-Lebowitz (BKL) algorithm is strictly rejection-free:
   a) Compiles all M active transition channels and calculates total escape rate:
          R_tot = sum_{i=1}^{M} k_{i}
   b) Stochastically advances the continuous physical clock:
          Delta t = - ln( u_1 ) / R_tot,   where u_1 ~ Uniform(0, 1)
   c) Selects the discrete transition event m to execute according to its
      normalized probability weight P_m = k_m / R_tot:
          sum_{i=1}^{m-1} k_i < u_2 * R_tot <= sum_{i=1}^{m} k_i,  u_2 ~ Uniform(0, 1)

4. Unwrapped Coordinate Tracking & Mean Squared Displacement (MSD):
   Tracks atomic hop vectors continuously across periodic boundaries without modulo
   wrapping, directly evaluating the time-dependent tracer diffusion coefficient:
       MSD(t) = (1 / N_atoms) * sum_{j=1}^{N_atoms} || r_j(t) - r_j(0) ||^2
       D_tracer = MSD(t) / (6 * t)   (for 3D isotropic bulk diffusion).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN as BOLTZMANN_EV_PER_K
from canvas.mc.neighbors import site_edges
from canvas.mc.occupancy import _physical_atoms
from canvas.core.structure import Structure
from canvas.mc.result import MCResult
from canvas.mc.schema import MCParams, resolve_mc_params
from canvas.mc.sro import MultiShellSROAnalyzer
from canvas.potentials.base import BasePotential


def sample_log_rates(events, log_rates, rng):
    """Draw an event and residence time in s from natural log rates in s^-1."""
    log_rates = np.asarray(log_rates, dtype=float)
    if not len(events) or log_rates.shape != (len(events),):
        raise ValueError("Expected one log rate per available event")
    if not np.isfinite(log_rates).all():
        raise FloatingPointError("KMC log rates must be finite")
    maximum = float(np.max(log_rates))
    weights = np.exp(log_rates - maximum)
    total = float(weights.sum())
    log_total = maximum + math.log(total)
    uniform = max(float(rng.random()), np.nextafter(0.0, 1.0))
    log_wait = math.log(-math.log(uniform)) - log_total
    if log_wait > math.log(np.finfo(float).max):
        raise FloatingPointError("KMC event time exceeds floating-point range")
    waiting_time = math.exp(log_wait)
    if waiting_time == 0.0:
        raise FloatingPointError("KMC event time is below floating-point range")
    threshold = float(rng.random()) * total
    index = np.searchsorted(np.cumsum(weights), threshold, side="right")
    return events[min(int(index), len(events) - 1)], waiting_time


@dataclass
class KMCEvent:
    """
    Encapsulates a single elementary kinetic transition event.

    Attributes:
        site_from (int): 0-based lattice site index of the migrating atom.
        site_to (int): 0-based destination site index (e.g., vacancy or exchange partner).
        elem_from (str): Chemical species identity at site_from prior to hop.
        elem_to (str): Chemical species identity at site_to prior to hop.
        delta_e (float): Thermodynamic potential energy change E_final - E_initial (eV).
        barrier (float): Effective activation energy barrier E_a (eV).
        rate (float): Forward transition rate constant k (s^-1).
        hop_vector (np.ndarray): Real-space Cartesian displacement vector of the hop (Å).
    """
    site_from: int
    site_to: int
    elem_from: str
    elem_to: str
    delta_e: float
    barrier: float
    rate: float
    hop_vector: np.ndarray


class KMCEngine:
    """
    Master Kinetic Monte Carlo (KMC) execution engine for atomic migration,
    vacancy-mediated diffusion, and physical time-resolved structural relaxation.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Union[Dict[str, Any], MCParams]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes the Kinetic Monte Carlo simulation engine.

        Args:
            struct (Structure): Reference supercell defining lattice geometry and initial occupancy.
            potential (BasePotential): Potential energy calculator or neural network model.
            params (Optional[Union[Dict[str, Any], MCParams]]): Configuration parameters.
            **kwargs (Any): Dynamic keyword overrides for simulation parameters.
        """
        self.initial_structure: Structure = struct.copy()
        self.current_structure: Structure = struct.copy()
        self.lowest_structure: Structure = struct.copy()
        self.potential: BasePotential = potential

        merged_params = (params.to_dict() if isinstance(params, MCParams) else (params or {})).copy()
        merged_params.update(kwargs)
        self.params: MCParams = resolve_mc_params(merged_params)
        self._vacancy_element = self.params.vacancy_element or "Vac"

        # Count chemical species separately from lattice vacancies.
        all_elements = self.initial_structure.elements
        self.species: List[str] = sorted(list({el for el in all_elements if el != self._vacancy_element}))
        self.num_atoms: int = len(all_elements)
        self.concentrations: Dict[str, float] = {
            elem: all_elements.count(elem) / self.num_atoms for elem in self.species
        }

        # Kinetic parameters & attempt frequencies
        self.temperature_k: float = max(float(getattr(self.params, "temperature_k", 300.0)), 1e-3)
        self.beta: float = 1.0 / (BOLTZMANN_EV_PER_K * self.temperature_k)
        self.attempt_freq: float = float(getattr(self.params, "attempt_frequency", 1e13))
        self.base_barrier: float = float(getattr(self.params, "base_barrier", 0.65))
        self.bep_alpha: float = float(getattr(self.params, "bep_alpha", 0.50))
        self.kmc_mode: str = str(getattr(self.params, "kmc_mode", "vacancy")).lower()

        # Pseudo-random number generator instantiation
        seed = self.params.random_seed if self.params.random_seed is not None else int(time.time())
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Precompute nearest-neighbor connectivity graph and Cartesian hop vectors
        self.neighbor_pairs: List[Tuple[int, int]] = []
        self.neighbor_vectors: Dict[Tuple[int, int], np.ndarray] = {}
        self._build_connectivity_graph()

        # Unwrapped Cartesian displacement accumulator for accurate MSD tracking
        self.unwrapped_displacements: np.ndarray = np.zeros((self.num_atoms, 3), dtype=np.float64)

        # Baseline thermodynamic potential energy
        self.current_energy: float = self._evaluate_energy(self.current_structure)
        self.initial_energy: float = self.current_energy
        self.lowest_energy: float = self.current_energy

    def _build_connectivity_graph(self) -> None:
        """
        Constructs undirected nearest-neighbor connectivity pairs (i, j) and extracts
        their periodic minimum-image Cartesian jump vectors under PBC.
        """
        cutoff = float(self.params.neighbor_cutoff)
        structure = self.initial_structure
        pairs, vectors, distances = site_edges(
            structure, structure.pbc, cutoff, fractional_roundtrip=False
        )
        keep = (distances > 1e-4) & (distances <= cutoff)
        self.neighbor_pairs = [tuple(pair) for pair in pairs[keep].tolist()]
        self.neighbor_vectors = {}
        for (i, j), vector in zip(self.neighbor_pairs, vectors[keep]):
            # Preserve the original orientation even at a half-cell tie.
            self.neighbor_vectors[i, j] = -vector
            self.neighbor_vectors[j, i] = vector.copy()

    def _evaluate_energy(self, target_struct: Structure) -> float:
        """
        Evaluates the potential energy of a microstate configuration in eV.
        """
        target_struct = _physical_atoms(target_struct, self._vacancy_element)
        if target_struct.num_atoms == 0:
            return 0.0

        if hasattr(self.potential, "compute"):
            res = self.potential.compute(target_struct)
            return float(res[0]) if isinstance(res, (tuple, list)) else float(res)
        if hasattr(self.potential, "calculate"):
            res = self.potential.calculate(target_struct)
            return float(res["energy"])
        raise AttributeError("[KMCEngine] Potential evaluator lacks compute() or calculate() interface.")

    def _compute_event_rate(self, delta_e: float) -> Tuple[float, float]:
        """
        Evaluates the effective activation energy barrier E_a and transition rate k
        via the Bell-Evans-Polanyi (BEP) principle and Harmonic Transition State Theory.

        Returns:
            Tuple[float, float]: (Activation barrier in eV, Rate constant in s^-1).
        """
        # One transition-state height shared by a move and its reverse.
        # Uphill slope is alpha; the reverse slope is necessarily 1-alpha.
        barrier = max(
            0.01 + max(0.0, delta_e),
            self.base_barrier + 0.5 * delta_e + (self.bep_alpha - 0.5) * abs(delta_e),
        )
        rate = self.attempt_freq * math.exp(-barrier * self.beta)
        return barrier, rate

    def _build_event_catalog(self) -> List[KMCEvent]:
        """
        Compiles all kinetically accessible transition events from the active microstate.
        Supports both vacancy-mediated hopping and direct nearest-neighbor site exchanges.

        Returns:
            List[KMCEvent]: Array of available kinetic transitions with forward rates.
        """
        elements = self.current_structure.elements
        # Keep the historical vacancy-major order so the same uniform draw
        # selects the same event. No site is changed until all rates exist.
        if self.kmc_mode == "vacancy":
            pairs = []
            for v, symbol in enumerate(elements):
                if symbol != self._vacancy_element:
                    continue
                for a, b in self.neighbor_pairs:
                    if v in (a, b) and elements[a] != elements[b]:
                        pairs.append((b if v == a else a, v))
        else:
            pairs = [(i, j) for i, j in self.neighbor_pairs if elements[i] != elements[j]]

        def candidates():
            for i, j in pairs:
                trial = self.current_structure.copy()
                names = list(elements)
                names[i], names[j] = names[j], names[i]
                trial.elements = names
                yield trial

        if hasattr(self, "_energy_map"):
            energies = self._energy_map(
                _physical_atoms(s, self._vacancy_element) for s in candidates()
            )
        else:
            energies = map(self._evaluate_energy, candidates())
        events = []
        for (i, j), energy in zip(pairs, energies, strict=True):
            delta = energy-self.current_energy
            barrier, rate = self._compute_event_rate(delta)
            events.append(KMCEvent(i, j, elements[i], elements[j], delta,
                                   barrier, rate, self.neighbor_vectors[i, j]))
        return events

    def _execute_selected_event(self, event: KMCEvent) -> None:
        """
        Executes the chosen transition event: updates atomic occupancy, potential energy,
        and continuous unwrapped Cartesian trajectory displacements.
        """
        elems = list(self.current_structure.elements)
        elems[event.site_from], elems[event.site_to] = (
            elems[event.site_to],
            elems[event.site_from],
        )
        self.current_structure.elements = elems
        self.current_energy += event.delta_e

        first, second = event.site_from, event.site_to
        old_first = self.unwrapped_displacements[first].copy()
        old_second = self.unwrapped_displacements[second].copy()
        self.unwrapped_displacements[second] = (
            old_first + event.hop_vector if event.elem_from != self._vacancy_element else 0.0
        )
        self.unwrapped_displacements[first] = (
            old_second - event.hop_vector if event.elem_to != self._vacancy_element else 0.0
        )

        # Track global minimal energy microstate
        if self.current_energy < self.lowest_energy:
            self.lowest_energy = self.current_energy
            self.lowest_structure = self.current_structure.copy()

    def _sample_event(self, events):
        """Sample a Gillespie event and waiting time using scaled log rates."""
        log_rates = np.array(
            [
                math.log(self.attempt_freq) - self.beta * event.barrier
                for event in events
            ]
        )
        return sample_log_rates(events, log_rates, self.rng)

    def _compute_current_msd(self) -> float:
        """
        Evaluates the instantaneous Mean Squared Displacement (MSD) in Å^2
        averaged across all chemical atoms (excluding vacant sites).
        """
        non_vac_mask = [el != self._vacancy_element for el in self.current_structure.elements]
        if not any(non_vac_mask):
            return 0.0
        disp_norms_sq = np.sum(self.unwrapped_displacements[non_vac_mask] ** 2, axis=-1)
        return float(np.mean(disp_norms_sq))

    def _compute_sro_matrix(self) -> np.ndarray:
        """
        Evaluates the Warren-Cowley Short-Range Order (WC-SRO) tensor for chemical species.
        """
        try:
            sro_struct = _physical_atoms(self.current_structure, self._vacancy_element)
            analyzer = MultiShellSROAnalyzer(
                struct=sro_struct,
                cutoffs=[float(self.params.neighbor_cutoff)],
                species=self.species,
            )
            tensor = analyzer.compute()
            return tensor[0] if tensor.ndim == 3 else tensor
        except Exception:
            return np.zeros((len(self.species), len(self.species)), dtype=np.float64)

    def _append_movie_frame(
        self,
        movie_file: Any,
        target_struct: Structure,
        step: int,
        physical_time_s: float,
        energy_ev: float,
        event_desc: str,
    ) -> None:
        """
        Streams atomic structure snapshot into standard ExtXYZ movie trajectory format.
        """
        lat = target_struct.lattice
        lat_str = " ".join(f"{v:.6f}" for row in lat for v in row)
        pbc_text = " ".join("T" if flag else "F" for flag in target_struct.pbc)
        comment = (
            f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 '
            f"energy={energy_ev:.8f} Step={step} Time_s={physical_time_s:.6e} "
            f'Event="{event_desc}" pbc="{pbc_text}"'
        )
        movie_file.write(f"{self.num_atoms}\n{comment}\n")
        coords = target_struct.cartesian_coords
        for elem, (x, y, z) in zip(target_struct.elements, coords):
            movie_file.write(f"{elem:<4} {x:14.8f} {y:14.8f} {z:14.8f}\n")
        movie_file.flush()

    def run(
        self,
        total_steps: Optional[int] = None,
        max_time_s: Optional[float] = None,
    ) -> MCResult:
        """
        Executes the rejection-free BKL/Gillespie Kinetic Monte Carlo simulation loop.

        Args:
            total_steps (Optional[int]): Maximum number of kinetic transitions to execute.
            max_time_s (Optional[float]): Physical simulation time upper threshold (in seconds).

        Returns:
            MCResult: Validated data container encapsulating time-resolved trajectory,
                diffusion statistics, and Warren-Cowley ordering matrices.
        """
        n_steps_limit = int(total_steps or getattr(self.params, "total_steps", 1000))
        t_limit = float(max_time_s or self.params.max_time_s or math.inf)

        prefix = str(self.params.output_prefix or "kmc")
        traj_dat_path = Path(f"{prefix}_trajectory.dat")
        movie_xyz_path = Path(f"{prefix}_movie.extxyz")

        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        sys.stdout.write(f"\n{sep_double}\n")
        sys.stdout.write(
            f"  CANVAS KINETIC MONTE CARLO (BKL / GILLESPIE) ENGINE\n"
            f"  Physical Mechanism    : {self.kmc_mode.upper()} HOPPING KINETICS\n"
            f"  Thermal Bath Temp (T) : {self.temperature_k:.1f} K\n"
            f"  Attempt Frequency v_0 : {self.attempt_freq:.2e} s^-1\n"
            f"  Baseline Barrier E_0  : {self.base_barrier:.3f} eV (BEP alpha: {self.bep_alpha:.2f})\n"
            f"  Max Steps / Time Cap  : {n_steps_limit} transitions / {t_limit:.2e} s\n"
        )
        sys.stdout.write(f"{sep_double}\n")
        # Layout budget: 6 + 3 + 12 + 3 + 14 + 3 + 13 + 3 + 11 + 3 + 8 = 79 chars (strictly <= 80)
        header = (
            f"{'Step':^6} | {'Time (s)':^12} | {'Energy (eV)':^14} | "
            f"{'R_tot (1/s)':^13} | {'MSD (A^2)':^11} | {'Status':^8}"
        )
        sys.stdout.write(f"{header}\n")
        sys.stdout.write(f"{sep_single}\n")
        sys.stdout.flush()

        # Open real-time streaming file buffers
        from .checkpoint import RunState

        state = RunState(
            self,
            "rng current_structure lowest_structure current_energy "
            "lowest_energy unwrapped_displacements ",
            traj_dat_path, movie_xyz_path,
        )
        f_traj, f_movie = state.streams()
        if not state.old:
            f_traj.write(
                f"# {'Step':>8} {'Time_s':>16} {'Energy_eV':>18} {'R_tot_s1':>16} "
                f"{'MSD_A2':>14} {'D_est_cm2s':>16} {'Status':>10}\n"
            )
            f_traj.flush()

        # Step 0: Reference baseline record
        physical_time = 0.0
        current_msd = 0.0
        if not state.old:
            self._append_movie_frame(f_movie, self.current_structure, 0, physical_time, self.current_energy, "INITIAL")

        sys.stdout.write(
            f"{0:6d} | {physical_time:12.4e} | {self.current_energy:14.6f} | "
            f"{0.0:13.4e} | {current_msd:11.4f} | {'INIT':^8}\n"
        )
        sys.stdout.flush()

        steps_rec: List[int] = [0]
        energy_rec: List[float] = [self.current_energy]
        rates_rec: List[float] = [1.0]

        sro_steps: List[int] = [0]
        sro_matrices: List[np.ndarray] = [self._compute_sro_matrix()]

        step = 0
        movie_step = 0
        t0_wall = time.perf_counter()
        (physical_time, current_msd, movie_step, steps_rec, energy_rec, rates_rec, sro_steps, sro_matrices) = state.recover(
            physical_time, current_msd, movie_step, steps_rec, energy_rec, rates_rec, sro_steps, sro_matrices,
        )
        step = state.step
        interrupted = False

        try:
            while step < n_steps_limit and physical_time < t_limit:
                # 1. Compile active kinetic transition channels
                events = self._build_event_catalog()
                if not events:
                    sys.stdout.write(f"\n[!] Warning: Kinetic absorbing state reached (No accessible events at step {step + 1}).\n")
                    break

                selected_event, delta_t = self._sample_event(events)
                r_tot = sum(event.rate for event in events)
                next_time = physical_time + delta_t
                capped = np.isfinite(t_limit) and next_time > t_limit
                if capped:
                    # Observe the current configuration at the requested horizon.
                    physical_time = t_limit
                    status_tag = "TIME_CAP"
                else:
                    if not np.isfinite(next_time):
                        raise FloatingPointError(
                            "KMC event time exceeds floating-point range"
                        )
                    physical_time = next_time
                    step += 1
                    self._execute_selected_event(selected_event)
                    current_msd = self._compute_current_msd()
                    is_lowest = abs(self.current_energy - self.lowest_energy) < 1e-6
                    status_tag = "LOWEST" if is_lowest else "HOP"

                terminal = step == n_steps_limit or physical_time >= t_limit
                # Tracer diffusivity: 1 Å²/s = 1e-16 cm²/s.
                d_est_cm2s = (current_msd / max(6.0 * physical_time, 1e-30)) * 1e-16

                # 5. Live stream trajectory row to disk
                if step > steps_rec[-1] and (terminal or step % self.params.sample_interval == 0):
                    steps_rec.append(step)
                    energy_rec.append(self.current_energy)
                    rates_rec.append(1.0)

                    f_traj.write(
                        f"{step:10d} {physical_time:16.8e} {self.current_energy:18.8f} {r_tot:16.8e} "
                        f"{current_msd:14.6f} {d_est_cm2s:16.6e} {status_tag:>10}\n"
                    )
                    f_traj.flush()

                # 6. Stream movie snapshot to ExtXYZ
                if step > movie_step and (terminal or step % self.params.trajectory_interval == 0):
                    desc = status_tag if capped else f"{selected_event.elem_from}->{selected_event.elem_to}"
                    self._append_movie_frame(f_movie, self.current_structure, step, physical_time, self.current_energy, desc)
                    movie_step = step

                # 7. Track Short-Range Order evolution
                if step > sro_steps[-1] and (terminal or step % self.params.sro_interval == 0):
                    sro_steps.append(step)
                    sro_matrices.append(self._compute_sro_matrix())

                # 8. Console logging
                if terminal or step % self.params.log_interval == 0:
                    sys.stdout.write(
                        f"{step:6d} | {physical_time:12.4e} | {self.current_energy:14.6f} | "
                        f"{r_tot:13.4e} | {current_msd:11.4f} | {status_tag:^8}\n"
                    )
                    sys.stdout.flush()

                state.save(step, physical_time, current_msd, movie_step, steps_rec, energy_rec, rates_rec, sro_steps, sro_matrices,
                           streams=(f_traj, f_movie), final=terminal)

        except KeyboardInterrupt:
            interrupted = True
            sys.stdout.write("\n\n>>> [KMCEngine] Simulation interrupted by user (Ctrl+C)!\n")
            sys.stdout.flush()

        finally:
            f_traj.close()
            f_movie.close()

        sys.stdout.write(f"{sep_double}\n\n")
        sys.stdout.flush()

        elapsed_wall = time.perf_counter() - t0_wall
        executed_steps = step
        throughput = executed_steps / max(elapsed_wall, 1e-6)

        # Final diffusion coefficient audit
        final_d_cm2s = (current_msd / max(6.0 * physical_time, 1e-30)) * 1e-16

        # Assemble result contract
        result = MCResult(
            steps=np.array(steps_rec, dtype=np.int64),
            temperatures=np.full(len(steps_rec), self.temperature_k, dtype=np.float64),
            energies=np.array(energy_rec, dtype=np.float64),
            acceptance_rates=np.ones(len(steps_rec), dtype=np.float64),
            sro_steps=np.array(sro_steps, dtype=np.int64),
            sro_matrices=np.array(sro_matrices, dtype=np.float64),
            species=self.species,
            concentrations=self.concentrations,
            initial_structure=self.initial_structure,
            final_structure=self.current_structure,
            lowest_structure=self.lowest_structure,
            initial_energy=self.initial_energy,
            final_energy=self.current_energy,
            lowest_energy=self.lowest_energy,
            elapsed_time=elapsed_wall,
            throughput=throughput,
            params=self.params,
            regime=f"Kinetic Monte Carlo (BKL, {self.kmc_mode.capitalize()})",
            extra_metadata={
                "physical_time_s": physical_time,
                "final_msd_ang2": current_msd,
                "tracer_diffusivity_cm2s": final_d_cm2s,
                "attempt_frequency": self.attempt_freq,
                "base_barrier": self.base_barrier,
            },
        )

        out_txt = f"{prefix}_summary.txt"
        out_pos = f"{prefix}_lowest.vasp"
        result.save_report_txt(out_txt)
        result.save_lowest_structure(out_pos)

        sys.stdout.write(
            f">>> [KMCEngine] Simulation finished ({'Interrupted' if interrupted else 'Complete'}):\n"
            f"    - Simulated Physical Time: {physical_time:.6e} s\n"
            f"    - Mean Squared Displ.   : {current_msd:.4f} A^2\n"
            f"    - Estimated Diffusivity  : {final_d_cm2s:.4e} cm^2/s\n"
            f"    - Live Trajectory Log    : {traj_dat_path}\n"
            f"    - ExtXYZ Movie Frames    : {movie_xyz_path}\n"
            f"    - Summary Audit Report   : {out_txt}\n"
            f"    - Lowest Energy POSCAR   : {out_pos}\n\n"
        )
        sys.stdout.flush()
        return result


__all__ = ["KMCEvent", "KMCEngine"]
