"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.engine
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & THEORETICAL FOUNDATION:
================================================================================
1. Exact Detailed Balance & Symmetric Proposal Distributions (Scheme A):
   - Local Kawasaki-Type Exchange (swap_mode='neighbor'):
     Draws trial swap pairs uniformly from the complete precomputed nearest-neighbor
     connectivity graph (containing ALL pairs regardless of element occupancy).
     The forward proposal probability q(A -> B) = 1 / |E_neighbors| is strictly
     equal to the reverse proposal probability q(B -> A) = 1 / |E_neighbors|.
   - Global Permutation Exchange (swap_mode='random'):
     Draws trial swap pairs uniformly from all N*(N - 1)/2 distinct lattice site
     combinations: q(A -> B) = q(B -> A) = 2 / (N * (N - 1)).
   - Hybrid Dual-Scale Kinetics (swap_mode='hybrid'):
     Stochastically combines global topological jumps with local Kawasaki hops.
     Because both constituents satisfy spatial symmetry, the hybrid proposal
     distribution satisfies exact microscopic reversibility:
         q(A -> B) == q(B -> A)  ===>  Hastings Ratio = q(B -> A) / q(A -> B) == 1.0.
     Standard Metropolis acceptance: P_acc = min(1.0, exp(-Delta E / (k_B * T))).

2. Trivial Identity Transitions (Self-Loops):
   - Proposing an exchange between identical chemical elements results in zero
     energy difference (Delta E = 0.0). Under the Metropolis criterion, this
     identity move is accepted with probability P_acc = min(1.0, exp(0)) = 1.0.
   - The microstate remains unchanged without invoking expensive ML potential
     re-evaluations, faithfully maintaining Markov chain ergodic measure.

3. Physical Regime Classification & Ensemble Demarcation:
   - Rigid-Lattice MCMC (relax_substeps == 0):
     Strict Canonical (N, V, T) equilibrium sampling preserving the classical
     lattice-gas partition function over discrete configurational phase space.
   - Relaxed Basin-Hopping Search (relax_substeps > 0):
     Ionic coordinate minimization per microstate, explicitly designated as
     a relaxed configurational ground-state search (non-equilibrium sampling).

4. Real-Time Streaming & High-Availability Fault Tolerance:
   - Streams thermodynamic histories (.dat) and ExtXYZ movies (.extxyz) on disk.
   - Dispatches explicit file flushing (.flush()) on every sampling interval to
     guarantee zero data loss upon HPC wallclock preemption.
   - Traps SIGINT / KeyboardInterrupt (Ctrl+C) gracefully, packaging all states
     sampled up to the interruption point into an authentic MCResult artifact.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN as BOLTZMANN_EV_PER_K
from canvas.mc.neighbors import site_edges
from canvas.mc.occupancy import physical_atoms
from canvas.core.structure import Structure
from canvas.mc.result import MCResult
from canvas.mc.schema import MCParams, resolve_mc_params
from canvas.potentials.base import BasePotential
from canvas.relax.optimizer import StructureOptimizer


def _site_pairs(structure, pbc, cutoff):
    """Return unique MC edges in proposal order, including the cutoff shell."""
    pairs, _, distance = site_edges(structure, pbc, cutoff)
    return pairs[(distance > 1e-4) & (distance <= cutoff)]


class MCEngine:
    """
    Master Markov Chain Monte Carlo (MCMC) execution engine for canonical
    lattice-gas alloys, simulated annealing, and relaxed basin-hopping searches.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Union[Dict[str, Any], MCParams]] = None,
    ) -> None:
        """
        Initializes the Monte Carlo execution engine.

        Args:
            struct (Structure): Undeformed reference supercell specifying lattice geometry.
            potential (BasePotential): Potential energy calculator or neural network model.
            params (Optional[Union[Dict[str, Any], MCParams]]): Configuration parameters.
        """
        struct = Structure.coerce(struct)
        self.initial_structure: Structure = struct.copy()
        self.current_structure: Structure = struct.copy()
        self.lowest_structure: Structure = struct.copy()
        self.potential: BasePotential = potential
        self.params: MCParams = resolve_mc_params(params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(
            {"auto_plot": params.auto_plot} if isinstance(params, MCParams) else params
        )

        # Unique chemical species and nominal bulk concentrations
        all_elements = self.initial_structure.elements
        self.species: List[str] = sorted(list(set(all_elements)))
        self.num_atoms: int = len(all_elements)
        self.concentrations: Dict[str, float] = {
            elem: all_elements.count(elem) / self.num_atoms for elem in self.species
        }

        # Independent pseudo-random number generator
        seed = self.params.seed if self.params.seed is not None else int(time.time())
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Precompute static nearest-neighbor connectivity graph (PBC Minimum Image Convention)
        self.neighbor_pairs: List[Tuple[int, int]] = self._build_neighbor_list()

        # Physical regime audit (Equilibrium MCMC vs. Basin-Hopping Search)
        self.is_relaxed_search: bool = self.params.relax_substeps > 0

    def _build_neighbor_list(self, cutoff: Optional[float] = None) -> List[Tuple[int, int]]:
        """
        Constructs the undirected nearest-neighbor connectivity graph under
        Periodic Boundary Conditions (PBC) using the Minimum Image Convention (MIC).

        Args:
            cutoff (Optional[float]): Optional explicit radial cutoff radius in Å.
                If None, falls back to self.params.neighbor_cutoff.

        Returns:
            List[Tuple[int, int]]: All distinct undirected edge index pairs (i, j) with i < j.
        """
        r_cut = float(cutoff) if cutoff is not None else float(self.params.neighbor_cutoff)
        pairs = _site_pairs(self.initial_structure, self.current_structure.pbc, r_cut)
        return [tuple(pair) for pair in pairs.tolist()]

    def _select_swap_pair(self) -> Tuple[int, int]:
        """
        Selects two site indices for trial exchange using Scheme A (symmetric proposal).

        Theoretical Formulation:
            1. 'neighbor' Mode (Kawasaki Lattice Exchange):
               Uniformly draws one pair from self.neighbor_pairs (which includes all
               coordination edges regardless of chemical species). Because the edge graph
               is static and undirected, q(A -> B) = q(B -> A) = 1 / |E_neighbors|.
            2. 'random' Mode (Global Permutation Exchange):
               Uniformly draws two distinct site indices across the crystal lattice.
               q(A -> B) = q(B -> A) = 2 / (N * (N - 1)).
            3. 'hybrid' Mode:
               Stochastically branches between global and local moves. Since both branch
               proposals are individually symmetric, the compound proposal is symmetric:
               q(A -> B) = p_global * q_global + (1 - p_global) * q_local == q(B -> A).

        Returns:
            Tuple[int, int]: Tuple of two distinct atomic site indices (site_a, site_b).
        """
        is_global = False
        if self.params.swap_mode == "random":
            is_global = True
        elif self.params.swap_mode == "hybrid":
            is_global = bool(self.rng.random() < self.params.hybrid_ratio)
        elif self.params.swap_mode == "neighbor":
            is_global = False

        # Attempt local nearest-neighbor exchange if requested and neighbors exist
        if not is_global and len(self.neighbor_pairs) > 0:
            pair_idx = self.rng.integers(0, len(self.neighbor_pairs))
            return self.neighbor_pairs[pair_idx]

        # Uniform global site selection across all N*(N - 1)/2 site pairs
        idx_a, idx_b = self.rng.choice(self.num_atoms, size=2, replace=False)
        return int(idx_a), int(idx_b)

    def _evaluate_energy(self, target_struct: Structure) -> float:
        """
        Evaluates potential energy of the given microstate, supporting optional
        internal coordinate micro-relaxation under clamped cell parameters.

        Args:
            target_struct (Structure): Atomic microstate configuration.

        Returns:
            float: Total potential energy in eV.
        """
        lattice_struct = target_struct
        occupied_indices = np.flatnonzero(np.asarray(lattice_struct.elements) != "Vac")
        target_struct = physical_atoms(lattice_struct)
        if target_struct.num_atoms == 0:
            return 0.0

        if self.params.relax_substeps > 0 and target_struct.num_atoms > 1:
            relax_target = target_struct.copy()
            # Pin the origin atom to suppress rigid translational zero-mode drift
            mask = relax_target.selective_mask.copy()
            mask[0, :] = False
            relax_target.selective_mask = mask

            opt_params = {
                "relax_mode": "positions",
                "force_tol": self.params.relax_force_tol,
                "grad_tol": 1e-6,
                "max_iters": self.params.relax_substeps,
                "print_interval": 0,
                "nprint": 0,
                "verbose": False,
                "traj_interval": 0,
            }
            if np.any(mask):
                optimizer = StructureOptimizer(relax_target, self.potential, opt_params)
                relaxed = optimizer.run()
            else:
                relaxed = relax_target
            # Restore occupied coordinates to their original lattice-site IDs.
            # Vacancies and the caller's constraint mask remain unchanged.
            coordinates = lattice_struct.frac_coords.copy()
            coordinates[occupied_indices] = relaxed.frac_coords
            lattice_struct.frac_coords = coordinates
            if target_struct is not lattice_struct:
                target_struct.frac_coords = relaxed.frac_coords.copy()

            if hasattr(self.potential, "compute"):
                energy, _, _ = self.potential.compute(relaxed)
                return float(energy)
            res = self.potential.calculate(relaxed)
            return float(res["energy"])

        if hasattr(self.potential, "compute"):
            energy, _, _ = self.potential.compute(target_struct)
            return float(energy)

        res = self.potential.calculate(target_struct)
        return float(res["energy"])

    def _get_scheduled_temperature(self, step: int) -> float:
        """
        Evaluates the instantaneous thermal bath temperature for the current step.

        Args:
            step (int): Current Monte Carlo trial step counter.

        Returns:
            float: Thermal bath temperature in Kelvin.
        """
        t_init = self.params.initial_temperature_k
        t_final = self.params.temperature_k
        n_steps = max(1, self.params.steps)

        if (self.params.mc_mode == "canonical"
                or self.params.schedule == "isothermal"):
            return t_final
        elif self.params.schedule == "linear":
            progress = min(1.0, max(0.0, step / n_steps))
            return t_init - progress * (t_init - t_final)
        elif self.params.schedule == "exponential":
            if t_final <= 0.0 or t_init <= 0.0:
                progress = min(1.0, max(0.0, step / n_steps))
                return t_init - progress * (t_init - t_final)
            decay_rate = (t_final / t_init) ** (1.0 / n_steps)
            return t_init * (decay_rate ** step)

        return t_final

    def compute_sro_matrix(self, target_struct: Structure) -> np.ndarray:
        """
        Computes the complete Warren-Cowley Short-Range Order (WC-SRO) tensor.
        Automatically utilizes MultiShellSROAnalyzer if 'sro_cutoffs' are configured.
        """
        if self.params.sro_cutoffs is not None and len(self.params.sro_cutoffs) > 0:
            from canvas.mc.sro import MultiShellSROAnalyzer
            analyzer = MultiShellSROAnalyzer(
                struct=target_struct,
                cutoffs=self.params.sro_cutoffs,
                species=self.species,
            )
            return analyzer.compute()

        #  Shell 1 
        cutoff = self.params.shell_cutoff or self.params.neighbor_cutoff
        pairs = _site_pairs(target_struct, self.current_structure.pbc, cutoff)
        n_species = len(self.species)
        indices = {element: index for index, element in enumerate(self.species)}
        labels = np.array([indices[e] for e in target_struct.elements], dtype=int)
        counts = np.zeros((n_species, n_species), dtype=np.int64)
        left, right = labels[pairs.T]
        # Each undirected edge contributes once from each endpoint.
        np.add.at(counts, (left, right), 1)
        np.add.at(counts, (right, left), 1)
        sro = np.zeros_like(counts, dtype=np.float64)
        for m_idx, total in enumerate(counts.sum(axis=1)):
            if total:
                for n_idx, element in enumerate(self.species):
                    concentration = self.concentrations[element]
                    if concentration > 1e-9:
                        sro[m_idx, n_idx] = 1.0 - (
                            counts[m_idx, n_idx] / total / concentration
                        )

        return 0.5 * (sro + sro.T)

    def _print_header(
        self,
        schedule_name: str,
        t_init: float,
        t_final: float,
        steps: int,
        swap_mode: str,
        hybrid_ratio: float = 0.0,
    ) -> None:
        """
        Renders a standardized 80-column ASCII table header.
        Budget Breakdown (Strict 80 Characters):
        Step(6) + " | "(3) + Temp(10) + " | "(3) + Energy(15) + " | "(3) +
        Delta_E(13) + " | "(3) + Accept(11) + " | "(3) + Status(10) = 80 chars.
        """
        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        if swap_mode == "neighbor":
            mode_str = "KAWASAKI-NEIGHBOR EXCHANGE"
        elif swap_mode == "random":
            mode_str = "GLOBAL PERMUTATION EXCHANGE"
        elif swap_mode == "hybrid":
            mode_str = f"HYBRID ({100.0 * (1.0 - hybrid_ratio):.0f}% KAWASAKI / {100.0 * hybrid_ratio:.0f}% GLOBAL)"
        else:
            mode_str = swap_mode.upper()

        # Regime indicator distinguishing canonical MCMC from basin-hopping
        if self.is_relaxed_search:
            ensemble_str = f"Relaxed Basin-Hopping Search ({self.params.relax_substeps} relax steps)"
        else:
            ensemble_str = "Canonical (N, V, T) Rigid-Lattice Gibbs MCMC"

        sys.stdout.write(f"\n{sep_double}\n")
        sys.stdout.write(
            f"  CANVAS MONTE CARLO & SIMULATED ANNEALING ENGINE\n"
            f"  Physical Regime       : {ensemble_str}\n"
            f"  Kinetic Move Strategy : {mode_str}\n"
            f"  Thermal Schedule      : {schedule_name.upper()} ({t_init:.1f} K -> {t_final:.1f} K, {steps} steps)\n"
        )
        sys.stdout.write(f"{sep_double}\n")

        header = (
            f"{'Step':^6} | {'Temp (K)':^10} | {'Energy (eV)':^15} | "
            f"{'Delta E (eV)':^13} | {'Accept (%)':^11} | {'Status':^10}"
        )
        sys.stdout.write(f"{header}\n")
        sys.stdout.write(f"{sep_single}\n")
        sys.stdout.flush()

    @staticmethod
    def _log_step(
        step: int,
        temp_k: float,
        energy_ev: float,
        delta_e_ev: float,
        accept_pct: float,
        status: str,
    ) -> None:
        """
        Formats and prints a single MC step row strictly constrained to 80 characters.
        """
        line = (
            f"{step:6d} | {temp_k:8.1f} K | {energy_ev:15.6f} | "
            f"{delta_e_ev:+13.6f} | {accept_pct:9.2f} % | {status:^10}"
        )
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    def _append_movie_frame(
        self,
        movie_file: Any,
        target_struct: Structure,
        step: int,
        temp_k: float,
        energy_ev: float,
        status: str,
    ) -> None:
        """
        Streams atomic structure frame into standard ExtXYZ movie trajectory format.
        """
        lat = target_struct.lattice
        lat_str = " ".join(f"{v:.6f}" for row in lat for v in row)
        pbc_text = " ".join("T" if flag else "F" for flag in target_struct.pbc)
        comment = (
            f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 '
            f'energy={energy_ev:.8f} Step={step} Temp_K={temp_k:.2f} '
            f'Status="{status}" pbc="{pbc_text}"'
        )
        movie_file.write(f"{self.num_atoms}\n{comment}\n")
        coords = target_struct.cartesian_coords
        for elem, (x, y, z) in zip(target_struct.elements, coords):
            movie_file.write(f"{elem:<4} {x:14.8f} {y:14.8f} {z:14.8f}\n")
        movie_file.flush()

    def run(self) -> MCResult:
        """
        Executes the Monte Carlo annealing simulation loop with symmetric proposal
        detailed balance, live data persistence, and graceful interrupt handling.

        Returns:
            MCResult: Validated result container, trajectory logs, and diagnostic reports.
        """
        total_steps = self.params.steps
        prefix = self.params.output_prefix
        traj_dat_path = Path(f"{prefix}_trajectory.dat")
        movie_xyz_path = Path(f"{prefix}_movie.extxyz")

        # Step 0: Reference ground-truth microstate evaluation
        sys.stdout.write(">>> [MCEngine] Evaluating initial unperturbed microstate...\n")
        sys.stdout.flush()

        current_energy = self._evaluate_energy(self.current_structure)
        # The initial quench is already an accepted state, even if no trial
        # improves its energy later. Keep its relaxed geometry with that energy.
        self.lowest_structure = self.current_structure.copy()
        lowest_energy = current_energy
        initial_energy = current_energy
        initial_temperature = self._get_scheduled_temperature(0)

        # Open real-time streaming file buffers
        from .checkpoint import RunState

        state = RunState(
            self,
            "rng current_structure lowest_structure ",
            traj_dat_path, movie_xyz_path,
        )
        f_traj, f_movie = state.streams()
        if not state.old:
            f_traj.write(
                f"# {'Step':>8} {'Temp_K':>12} {'Energy_eV':>18} {'Lowest_E_eV':>18} "
                f"{'Delta_E_eV':>16} {'Accept_Pct':>14} {'Status':>12}\n"
            )
            f_traj.flush()

        self._print_header(
            schedule_name=self.params.schedule,
            t_init=initial_temperature,
            t_final=self.params.temperature_k,
            steps=total_steps,
            swap_mode=self.params.swap_mode,
            hybrid_ratio=self.params.hybrid_ratio,
        )

        self._log_step(
            step=0,
            temp_k=initial_temperature,
            energy_ev=current_energy,
            delta_e_ev=0.0,
            accept_pct=100.0,
            status="INITIAL",
        )

        if not state.old:
            f_traj.write(
                f"{0:10d} {initial_temperature:12.3f} {current_energy:18.8f} "
                f"{lowest_energy:18.8f} {0.0:16.8f} {100.0:14.2f} {'INITIAL':>12}\n"
            )
            f_traj.flush()

            self._append_movie_frame(
                f_movie, self.current_structure, 0, initial_temperature, current_energy, "INITIAL"
            )

        # In-situ tracking records
        steps_rec: List[int] = [0]
        temp_rec: List[float] = [initial_temperature]
        energy_rec: List[float] = [current_energy]
        acc_rate_rec: List[float] = [1.0]
        sro_steps: List[int] = [0]
        sro_matrices: List[np.ndarray] = [self.compute_sro_matrix(self.current_structure)]

        n_accepted = 0
        t0_wall = time.perf_counter()
        (current_energy, lowest_energy, n_accepted, steps_rec, temp_rec, energy_rec, acc_rate_rec, sro_steps, sro_matrices) = state.recover(
            current_energy, lowest_energy, n_accepted, steps_rec, temp_rec, energy_rec, acc_rate_rec, sro_steps, sro_matrices,
        )
        if state.journal:
            total_steps = state.journal.target
        interrupted = False

        try:
            for step in range(state.step+1, total_steps + 1):
                temp_k = self._get_scheduled_temperature(step)

                # 1. Symmetric proposal selection (Scheme A: q(A -> B) == q(B -> A))
                site_a, site_b = self._select_swap_pair()

                elem_a = self.current_structure.elements[site_a]
                elem_b = self.current_structure.elements[site_b]

                # 2. Detailed Balance Preservation: Identity Move vs. Microstate Swap
                if elem_a == elem_b:
                    # Identity transition: microstate is identical, Delta E = 0.0, P_acc = 1.0.
                    # Microstate is trivially retained without invoking costly ML potentials.
                    delta_e = 0.0
                    n_accepted += 1
                    status = "ID-MOVE"
                else:
                    # Construct trial configuration
                    trial_struct = self.current_structure.copy()
                    trial_elems = list(trial_struct.elements)
                    trial_elems[site_a], trial_elems[site_b] = trial_elems[site_b], trial_elems[site_a]
                    trial_struct.elements = trial_elems

                    trial_energy = self._evaluate_energy(trial_struct)
                    delta_e = trial_energy - current_energy

                    # Standard Metropolis Acceptance Criterion (Hastings factor == 1.0)
                    if delta_e <= 0.0:
                        accept = True
                    else:
                        beta = 1.0 / max(BOLTZMANN_EV_PER_K * temp_k, 1e-12)
                        p_acc = math.exp(-delta_e * beta)
                        accept = self.rng.random() < p_acc

                    if accept:
                        self.current_structure = trial_struct
                        current_energy = trial_energy
                        n_accepted += 1
                        status = "ACCEPTED"

                        # Track global minimal potential energy microstate
                        if current_energy < lowest_energy:
                            lowest_energy = current_energy
                            self.lowest_structure = trial_struct.copy()
                            status = "LOWEST *"
                    else:
                        status = "REJECTED"

                acc_ratio = n_accepted / step
                acc_pct = acc_ratio * 100.0

                # 3. Live stream trajectory row to disk
                if step % self.params.sample_interval == 0 or step == total_steps:
                    steps_rec.append(step)
                    temp_rec.append(temp_k)
                    energy_rec.append(current_energy)
                    acc_rate_rec.append(acc_ratio)

                    f_traj.write(
                        f"{step:10d} {temp_k:12.3f} {current_energy:18.8f} {lowest_energy:18.8f} "
                        f"{delta_e:16.8f} {acc_pct:14.2f} {status:>12}\n"
                    )
                    f_traj.flush()

                # 4. Stream movie snapshot to ExtXYZ
                if step % self.params.trajectory_interval == 0 or step == total_steps:
                    self._append_movie_frame(f_movie, self.current_structure, step, temp_k, current_energy, status)

                # 5. Track Warren-Cowley SRO matrix
                if step % self.params.sro_interval == 0 or step == total_steps:
                    sro_steps.append(step)
                    sro_matrices.append(self.compute_sro_matrix(self.current_structure))

                # 6. Strict 80-column console output
                if step % self.params.log_interval == 0 or step == total_steps or "LOWEST" in status:
                    self._log_step(
                        step=step,
                        temp_k=temp_k,
                        energy_ev=current_energy,
                        delta_e_ev=delta_e,
                        accept_pct=acc_pct,
                        status=status,
                    )

                state.save(step, current_energy, lowest_energy, n_accepted, steps_rec, temp_rec, energy_rec, acc_rate_rec, sro_steps, sro_matrices,
                           streams=(f_traj, f_movie), final=step == total_steps)

        except KeyboardInterrupt:
            interrupted = True
            sys.stdout.write("\n\n>>> [MCEngine] Simulation interrupted by user (Ctrl+C)!\n")
            sys.stdout.write(">>> [MCEngine] Finalizing recorded states and dumping artifacts...\n")
            sys.stdout.flush()

        finally:
            f_traj.close()
            f_movie.close()

        w = 80
        sep = "=" * w
        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        # Finalize terminal Warren-Cowley SRO state
        final_sro = self.compute_sro_matrix(self.current_structure)
        if sro_steps[-1] != steps_rec[-1]:
            sro_steps.append(steps_rec[-1])
            sro_matrices.append(final_sro)

        elapsed_time = time.perf_counter() - t0_wall
        executed_steps = steps_rec[-1]
        throughput = executed_steps / max(elapsed_time, 1e-6)

        # Assemble authenticated result contract
        result = MCResult(
            steps=np.array(steps_rec, dtype=np.int64),
            temperatures=np.array(temp_rec, dtype=np.float64),
            energies=np.array(energy_rec, dtype=np.float64),
            acceptance_rates=np.array(acc_rate_rec, dtype=np.float64),
            sro_steps=np.array(sro_steps, dtype=np.int64),
            sro_matrices=np.array(sro_matrices, dtype=np.float64),
            species=self.species,
            concentrations=self.concentrations,
            initial_structure=self.initial_structure,
            final_structure=self.current_structure,
            lowest_structure=self.lowest_structure,
            initial_energy=initial_energy,
            final_energy=current_energy,
            lowest_energy=lowest_energy,
            elapsed_time=elapsed_time,
            throughput=throughput,
            params=self.params,
        )

        # Export standard simulation deliverables
        out_txt = f"{prefix}_summary.txt"
        out_plot = f"{prefix}_diagnostics.pdf"
        out_pos = f"{prefix}_lowest.vasp"

        result.save_report_txt(out_txt)
        result.save_lowest_structure(out_pos)
        if self._auto_plot:
            result.plot(out_plot)

        sys.stdout.write(
            f">>> [MCEngine] Annealing finished ({'Interrupted' if interrupted else 'Complete'}):\n"
            f"    - Live Trajectory Log  : {traj_dat_path}\n"
            f"    - ExtXYZ Movie Frames  : {movie_xyz_path}\n"
            f"    - Numerical Summary    : {out_txt}\n"
            f"    - Lowest Energy POSCAR : {out_pos}\n"
            f"    - Diagnostic Plots     : {out_plot}\n\n"
        )
        sys.stdout.flush()
        return result


def run_mc_workflow(struct, potential, params):
    """Route declarative parameters to the existing MC workflow engines."""
    from canvas.mc.genetic import GeneticAlgorithm
    from canvas.mc.kmc import KMCEngine
    from canvas.mc.schema import resolve_mc_params
    from canvas.mc.sgcmc import SGCMCEngine
    from canvas.mc.tempering import ParallelTempering
    from canvas.mc.wang_landau import WangLandauMC

    struct = Structure.coerce(struct)
    config = resolve_mc_params(params)
    mode = config.mc_mode
    if config.auto_convergence:
        from .statistics import run_monitored

        raw = params if isinstance(params, dict) else {}
        keys = ("cpu_threads", "num_workers", "inference_batch")
        return run_monitored(struct, potential, config, raw.get("resume_calc", False),
                             {k: raw[k] for k in keys if k in raw})
    if mode in ('vcsgc', 'gibbs', 'npt'):
        from .sampling import run_ensemble

        resume = isinstance(params, dict) and params.get('resume_calc', False)
        return run_ensemble(struct, potential, config, resume)
    if mode == 'gcmc':
        from canvas.mc.gcmc import GCMCEngine
        resume = isinstance(params, dict) and params.get('resume_calc', False)
        engine = GCMCEngine(struct, potential, config)
        if isinstance(params, dict):
            engine.resources = params
        return engine.run(resume=resume)
    from .checkpoint import Journal

    resume = isinstance(params, dict) and params.get('resume_calc', False)
    if mode == 'canonical':
        config.cooling_schedule = 'isothermal'
    if mode in ('sa', 'ga', 'wang_landau') and config.extend_steps:
        raise ValueError("Cannot extend adaptive or scheduled runs as fixed chains")
    journal = Journal([struct], potential, config, resume, "lattice-v1")

    def execute(engine, **kwargs):
        engine._journal = journal
        if mode in ("kmc", "pt"):
            from canvas.core.execution import energy_evaluator, resolve_execution_params

            resources = resolve_execution_params(params if isinstance(params, dict) else {})
            if max(resources["num_workers"], resources["inference_batch"]) > 1:
                if mode == "pt" and config.relax_substeps:
                    raise ValueError("PT relaxation requires serial evaluation")
                with energy_evaluator(potential, resources) as evaluate:
                    engine._energy_map = evaluate
                    try:
                        return engine.run(**kwargs)
                    finally:
                        del engine._energy_map
        return engine.run(**kwargs)

    if mode in ('sa', 'canonical'):
        return execute(MCEngine(struct=struct, potential=potential, params=config))
    if mode == 'kmc':
        return execute(KMCEngine(struct=struct, potential=potential, params=config),
                       total_steps=journal.target, max_time_s=config.max_time_s)
    if mode == 'sgcmc':
        engine = SGCMCEngine(
            struct=struct, potential=potential,
            temperature_k=config.temperature_k,
            chemical_potentials=config.chemical_potentials,
            enable_vacancy_hopping=config.enable_vacancy_hopping,
            neighbor_cutoff=config.neighbor_cutoff,
            output_prefix=config.output_prefix, seed=config.random_seed,
        )
        return execute(engine, steps=journal.target,
                          log_interval=config.print_interval)
    if mode == 'pt':
        return execute(ParallelTempering(
            struct=struct, potential=potential, params=config,
        ))
    if mode == 'ga':
        return execute(GeneticAlgorithm(
            struct=struct, potential=potential, params=config,
        ))
    if mode == 'wang_landau':
        if config.wl_energy_bounds is None:
            raise ValueError('wl_energy_bounds is required for Wang-Landau MC')
        lower, upper = config.wl_energy_bounds
        return execute(WangLandauMC(struct=struct, potential=potential, params={
            'energy_min': lower, 'energy_max': upper,
            'bin_width': (upper - lower) / config.wl_bins,
            'flatness_criterion': config.wl_flatness,
            'f_final': config.wl_f_final, 'max_steps': config.total_steps,
            'log_interval': config.print_interval,
            'output_prefix': config.output_prefix, 'seed': config.random_seed,
        }))
    raise ValueError(f'Unsupported mc_mode: {mode!r}')
