"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.tempering
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL HIGHLIGHTS:
================================================================================
1. Parallel Tempering (Replica Exchange Monte Carlo, REMC):
   - Establishes an ensemble of M non-interacting canonical replicas across
     a geometric temperature ladder spanning [T_min, T_max].
   - Assigns statistically independent pseudo-random number generator (RNG)
     streams to each individual replica to eliminate cross-thread correlation.
   - Preserves exact microscopic reversibility within each replica by enforcing
     symmetric proposal kinetics (Scheme A Kawasaki / Global exchanges).

2. Generalized Detailed Balance Replica Exchanges:
   - Proposes adjacent replica configuration swaps at periodic intervals:
         Delta_{ij} = (beta_i - beta_j) * (E_i - E_j)
         P_acc(swap) = min(1.0, exp(Delta_{ij}))
   - Alternates even-odd pairing parity (0-1, 2-3 vs 1-2, 3-4) to eliminate
     directional diffusion bias across the thermal ladder.

3. Rigorous Ergodicity Diagnostics (Walker Round-Trip Tracking):
   - Implements persistent Walker ID tracking to monitor the spatial diffusion
     of configurations across temperature space.
   - Measures complete round-trip traversals (T_min -> T_max -> T_min) for each
     walker to diagnose thermal bottlenecking or configuration freeze-out.

4. Resilient Trajectory Streaming & Fault Tolerance:
   - Traps SIGINT / KeyboardInterrupt gracefully and serializes complete
     replica histories, exchange matrices, and optimal structures into MCResult.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN as BOLTZMANN_EV_PER_K
from canvas.core.structure import Structure
from canvas.mc.engine import MCEngine
from canvas.mc.result import MCResult
from canvas.mc.schema import MCParams, resolve_mc_params
from canvas.potentials.base import BasePotential


class ParallelTempering:
    """
    Industrial-grade Parallel Tempering (REMC) coordinator featuring independent
    RNG streams, symmetric proposal kinetics, and walker round-trip diagnostics.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Union[Dict[str, Any], MCParams]] = None,
    ) -> None:
        """
        Initializes the Parallel Tempering coordinator engine.

        Args:
            struct (Structure): Reference atomic structure.
            potential (BasePotential): Potential energy calculator.
            params (Optional[Union[Dict[str, Any], MCParams]]): Configuration parameters.
        """
        self.base_structure: Structure = struct.copy()
        self.potential: BasePotential = potential
        self.params: MCParams = resolve_mc_params(params)

        self.num_replicas: int = max(2, self.params.tempering_replicas)
        self.swap_interval: int = max(1, self.params.tempering_swap_interval)
        self.temperatures: np.ndarray = self._initialize_temperature_ladder()

        master_seed = self.params.seed if self.params.seed is not None else int(time.time())
        self.master_rng: np.random.Generator = np.random.default_rng(master_seed)

        # Allocate independent RNG stream to each temperature replica
        self.replica_rngs: List[np.random.Generator] = [
            np.random.default_rng(master_seed + 1000 + i) for i in range(self.num_replicas)
        ]

        # Base worker engine for energy evaluations and topology
        self._worker_engine = MCEngine(struct, potential, self.params)
        self.neighbor_pairs: List[Tuple[int, int]] = self._worker_engine.neighbor_pairs
        self.num_atoms: int = struct.num_atoms

        # Initialize replica state tracking
        self.structures: List[Structure] = [struct.copy() for _ in range(self.num_replicas)]
        self.energies: np.ndarray = np.zeros(self.num_replicas, dtype=np.float64)

        for i in range(self.num_replicas):
            self.energies[i] = self._worker_engine._evaluate_energy(self.structures[i])

        self.global_lowest_structure: Structure = self.structures[0].copy()
        self.global_lowest_energy: float = float(np.min(self.energies))
        self.initial_energy: float = float(self.energies[0])
        self.global_lowest_temperature: float = float(
            self.temperatures[int(np.argmin(self.energies))]
        )

        # Walker round-trip ergodicity tracking
        # walker_ids[node_idx] stores the unique walker ID currently residing at temperature node
        self.walker_ids: List[int] = list(range(self.num_replicas))
        # Walker state: 0 has not visited T_min; +1 heads to T_max;
        # -1 returns to T_min after an observed cold-to-hot traversal.
        self.walker_direction: List[int] = [1 if i == 0 else 0 for i in range(self.num_replicas)]
        self.walker_round_trips: np.ndarray = np.zeros(self.num_replicas, dtype=np.int64)

        # Per-interface exchange tracking (between level i and i + 1)
        self.interface_proposed: np.ndarray = np.zeros(self.num_replicas - 1, dtype=np.int64)
        self.interface_accepted: np.ndarray = np.zeros(self.num_replicas - 1, dtype=np.int64)

    def _initialize_temperature_ladder(self) -> np.ndarray:
        """Constructs geometric temperature ladder between T_final and T_init."""
        if self.params.tempering_temperatures and len(self.params.tempering_temperatures) >= 2:
            temps = sorted(list(self.params.tempering_temperatures))
            self.num_replicas = len(temps)
            return np.array(temps, dtype=np.float64)

        t_min = min(self.params.temperature_k, self.params.initial_temperature_k)
        t_max = max(self.params.temperature_k, self.params.initial_temperature_k)
        if t_min <= 0.0:
            t_min = 100.0

        return np.geomspace(t_min, t_max, num=self.num_replicas)

    def _select_replica_swap_pair(self, r_idx: int) -> Tuple[int, int]:
        """
        Selects two site indices using Scheme A (symmetric proposal) via the replica's
        dedicated independent RNG stream.
        """
        rng = self.replica_rngs[r_idx]
        is_global = False

        if self.params.swap_mode == "random":
            is_global = True
        elif self.params.swap_mode == "hybrid":
            is_global = bool(rng.random() < self.params.hybrid_ratio)
        elif self.params.swap_mode == "neighbor":
            is_global = False

        if not is_global and len(self.neighbor_pairs) > 0:
            pair_idx = rng.integers(0, len(self.neighbor_pairs))
            return self.neighbor_pairs[pair_idx]

        idx_a, idx_b = rng.choice(self.num_atoms, size=2, replace=False)
        return int(idx_a), int(idx_b)

    def _attempt_replica_swap(self, i: int, j: int) -> bool:
        """
        Attempts Metropolis replica exchange between temperature levels i and j:
            Delta = (beta_i - beta_j) * (E_i - E_j)
            P_acc = min(1.0, exp(Delta))
        """
        self.interface_proposed[i] += 1
        beta_i = 1.0 / (BOLTZMANN_EV_PER_K * self.temperatures[i])
        beta_j = 1.0 / (BOLTZMANN_EV_PER_K * self.temperatures[j])
        delta = (beta_i - beta_j) * (self.energies[i] - self.energies[j])

        if delta >= 0.0 or self.master_rng.random() < math.exp(delta):
            # Accept exchange: swap configurations, energies, and walker IDs
            self.structures[i], self.structures[j] = self.structures[j], self.structures[i]
            self.energies[i], self.energies[j] = self.energies[j], self.energies[i]
            self.walker_ids[i], self.walker_ids[j] = self.walker_ids[j], self.walker_ids[i]

            self.interface_accepted[i] += 1
            self._update_walker_round_trips(i, j)
            return True
        return False

    def _update_walker_round_trips(self, node_i: int, node_j: int) -> None:
        """Updates traversal state machines and detects completed round trips."""
        for node in (node_i, node_j):
            w_id = self.walker_ids[node]
            if node == 0:
                # Walker returned to lowest temperature
                if self.walker_direction[w_id] == -1:
                    self.walker_round_trips[w_id] += 1
                self.walker_direction[w_id] = 1
            elif node == self.num_replicas - 1:
                # Walker reached highest temperature
                if self.walker_direction[w_id] == 1:
                    self.walker_direction[w_id] = -1

    def run(self) -> MCResult:
        """Executes the Parallel Tempering coordination loop."""
        total_steps = self.params.steps
        prefix = self.params.output_prefix
        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        sys.stdout.write(f"\n{sep_double}\n")
        sys.stdout.write(
            f"  CANVAS PARALLEL TEMPERING (REPLICA EXCHANGE MCMC)\n"
            f"  Replicas (M)          : {self.num_replicas} temperature nodes\n"
            f"  Temperature Range     : {self.temperatures[0]:.1f} K -> {self.temperatures[-1]:.1f} K\n"
            f"  Exchange Interval     : Every {self.swap_interval} MC steps\n"
            f"  RNG Stream Isolation  : Independent RNG instance per replica\n"
            f"  Kinetic Move Strategy : Scheme A Symmetric Proposal (Detailed Balance Preserved)\n"
        )
        sys.stdout.write(f"{sep_double}\n")
        header = (
            f"{'Step':^8} | {'Lowest E (eV)':^15} | {'Swaps Prop':^11} | "
            f"{'Swaps Acc':^11} | {'Rate (%)':^10} | {'RoundTrips':^10}"
        )
        sys.stdout.write(f"{header}\n")
        sys.stdout.write(f"{sep_single}\n")
        sys.stdout.flush()

        t0 = time.perf_counter()
        interrupted = False

        steps_rec: List[int] = [0]
        energies_rec: List[float] = [self.global_lowest_energy]
        # Tag each running minimum with its discovery bath temperature.
        temperatures_rec: List[float] = [self.global_lowest_temperature]
        acceptance_rec: List[float] = [1.0]
        local_proposed = 0
        local_accepted = 0

        from .checkpoint import RunState

        state = RunState(
            self,
            "master_rng replica_rngs structures energies "
            "global_lowest_structure global_lowest_energy "
            "global_lowest_temperature walker_ids walker_direction "
            "walker_round_trips interface_proposed interface_accepted ",
        )
        (local_proposed, local_accepted, steps_rec, energies_rec, temperatures_rec, acceptance_rec) = state.recover(
            local_proposed, local_accepted, steps_rec, energies_rec, temperatures_rec, acceptance_rec,
        )
        if state.journal:
            total_steps = state.journal.target
        try:
            for step in range(state.step+1, total_steps + 1):
                # Each replica owns a random stream. Form all proposals before
                # evaluation, then commit in temperature order at the barrier.
                trials = []
                for i, current in enumerate(self.structures):
                    a, b = self._select_replica_swap_pair(i)
                    local_proposed += 1
                    names = list(current.elements)
                    if names[a] == names[b]:
                        local_accepted += 1
                        continue
                    trial = current.copy()
                    names[a], names[b] = names[b], names[a]
                    trial.elements = names
                    trials.append((i, trial))

                if hasattr(self, "_energy_map"):
                    from .occupancy import physical_atoms
                    energies = self._energy_map(physical_atoms(s) for _, s in trials)
                else:
                    energies = (self._worker_engine._evaluate_energy(s) for _, s in trials)
                for (i, trial), energy in zip(trials, energies, strict=True):
                    temp = self.temperatures[i]
                    delta = energy-self.energies[i]
                    beta = 1.0/(BOLTZMANN_EV_PER_K * temp)
                    if delta <= 0 or self.replica_rngs[i].random() < math.exp(-delta*beta):
                        local_accepted += 1
                        self.structures[i] = trial
                        self.energies[i] = energy
                        if energy < self.global_lowest_energy:
                            self.global_lowest_energy = energy
                            self.global_lowest_structure = trial.copy()
                            self.global_lowest_temperature = float(temp)

                # 2. Attempt adjacent replica exchanges at scheduled intervals
                if step % self.swap_interval == 0:
                    parity = (step // self.swap_interval) % 2
                    for i in range(parity, self.num_replicas - 1, 2):
                        self._attempt_replica_swap(i, i + 1)

                # 3. Telemetry recording
                if step % self.params.sample_interval == 0 or step == total_steps:
                    steps_rec.append(step)
                    energies_rec.append(self.global_lowest_energy)
                    temperatures_rec.append(self.global_lowest_temperature)
                    acceptance_rec.append(local_accepted / local_proposed)

                # 4. Console progress reporting
                if step % self.params.log_interval == 0 or step == total_steps:
                    total_prop = int(np.sum(self.interface_proposed))
                    total_acc = int(np.sum(self.interface_accepted))
                    total_rt = int(np.sum(self.walker_round_trips))
                    rate = (total_acc / max(1, total_prop)) * 100.0

                    row = (
                        f"{step:8d} | {self.global_lowest_energy:15.6f} | "
                        f"{total_prop:11d} | {total_acc:11d} | {rate:9.2f} % | {total_rt:^10d}"
                    )
                    sys.stdout.write(f"{row}\n")
                    sys.stdout.flush()

                state.save(step, local_proposed, local_accepted, steps_rec, energies_rec, temperatures_rec, acceptance_rec,
                           final=step == total_steps)

        except KeyboardInterrupt:
            interrupted = True
            sys.stdout.write("\n\n>>> [ParallelTempering] Interrupted by user (Ctrl+C)!\n")
            sys.stdout.flush()

        sys.stdout.write(f"{sep_double}\n\n")
        elapsed = time.perf_counter() - t0

        total_prop = int(np.sum(self.interface_proposed))
        total_acc = int(np.sum(self.interface_accepted))
        total_rt = int(np.sum(self.walker_round_trips))
        overall_rate = (total_acc / max(1, total_prop)) * 100.0

        # Ergodicity bottleneck diagnostic warning
        if total_rt == 0 and not interrupted:
            sys.stdout.write(
                ">>> [WARNING] Zero walker round-trips detected! Replicas did not diffuse\n"
                "    completely between T_min and T_max. Consider increasing total steps,\n"
                "    shortening swap_interval, or adding intermediate temperature nodes.\n\n"
            )
            sys.stdout.flush()

        out_pos = f"{prefix}_pt_lowest.vasp"
        self.global_lowest_structure.to_file(out_pos, fmt="vasp")

        sys.stdout.write(
            f">>> [ParallelTempering] Finished ({'Interrupted' if interrupted else 'Complete'}) in {elapsed:.2f} s:\n"
            f"    - Global Lowest Energy : {self.global_lowest_energy:.6f} eV\n"
            f"    - Total Round-Trips    : {total_rt} completed full cycles\n"
            f"    - Overall Exchange Rate: {overall_rate:.2f} %\n"
            f"    - Optimal POSCAR Saved : {out_pos}\n\n"
        )
        sys.stdout.flush()

        # Build interface acceptance rates vector
        interface_rates = np.zeros(self.num_replicas - 1, dtype=np.float64)
        for k in range(self.num_replicas - 1):
            if self.interface_proposed[k] > 0:
                interface_rates[k] = self.interface_accepted[k] / self.interface_proposed[k]

        return MCResult(
            steps=np.array(steps_rec, dtype=np.int64),
            temperatures=np.array(temperatures_rec, dtype=np.float64),
            energies=np.array(energies_rec, dtype=np.float64),
            acceptance_rates=np.array(acceptance_rec, dtype=np.float64),
            sro_steps=np.array([total_steps]),
            sro_matrices=np.array([self._worker_engine.compute_sro_matrix(self.global_lowest_structure)]),
            species=self._worker_engine.species,
            concentrations=self._worker_engine.concentrations,
            initial_structure=self.base_structure,
            final_structure=self.structures[0],
            lowest_structure=self.global_lowest_structure,
            initial_energy=float(self.initial_energy),
            final_energy=float(self.energies[0]),
            lowest_energy=self.global_lowest_energy,
            elapsed_time=elapsed,
            throughput=(total_steps * self.num_replicas) / max(elapsed, 1e-6),
            params=self.params,
            regime="Parallel Tempering (REMC)",
            pt_round_trips=total_rt,
            pt_exchange_matrix=interface_rates,
            pt_temperature_ladder=self.temperatures,
        )

class GrandCanonicalExchange:
    """Replica configurations move between fixed (T, log z) slots.

    For a swap i <-> j the configurational factorials cancel. The
    log ratio is (beta_i-beta_j)(U_i-U_j) + (log z_i-log z_j).(N_j-N_i).
    Potential and cell are shared. Velocities are refreshed on each HMC
    proposal, so there are no carried momenta to scale.
    """

    def __init__(self, engine):
        from dataclasses import replace

        p = engine.p
        self.slots = [engine]
        self.history = []
        for i, t in enumerate(p.tempering_temperatures[1:], 1):
            seed = None if p.random_seed is None else p.random_seed+i
            settings = replace(p, temperature_k=t, replica_exchange=False,
                               random_seed=seed, widom_trials=0)
            other = type(engine)(engine.original, engine.potential, settings)
            self.slots.append(other)
        # Each walker owns a disjoint subsequence of newly inserted IDs.
        # Swap the cursor with the structure to avoid reusing an ID at a
        # different temperature after configurations change slots.
        self.walkers = list(range(len(self.slots)))
        for i, r in enumerate(self.slots):
            r.next_id += i
            r.id_stride = len(self.slots)

    @staticmethod
    def ratio(a, b):
        from collections import Counter

        na = Counter(g[1] for g in a.guests)
        nb = Counter(g[1] for g in b.guests)
        return ((1/a.kt-1/b.kt)*(a.energy-b.energy)
                + sum((a.logz[k]-b.logz[k])*(nb[k]-na[k]) for k in a.names))

    def advance(self, step):
        p = self.slots[0].p
        for r in self.slots[1:]:
            r.attempt()
            if p.md_steps and step % p.md_interval == 0:
                r.hybrid()
        interval = p.tempering_swap_interval
        if step % interval:
            return
        start = (step//interval-1) % 2 if len(self.slots) > 2 else 0
        for i in range(start, len(self.slots)-1, 2):
            a, b = self.slots[i:i+2]
            ratio = self.ratio(a, b)
            if not np.isfinite(ratio):
                raise FloatingPointError("Invalid replica exchange ratio")
            accept = bool(np.log1p(-a.rng.random()) < min(0., ratio))
            if accept:
                for attr in ("energy", "host", "guests", "next_id"):
                    x = getattr(a, attr)
                    setattr(a, attr, getattr(b, attr))
                    setattr(b, attr, x)
                w = self.walkers
                w[i], w[i+1] = w[i+1], w[i]
            self.history.append([step, i, float(ratio), accept, self.walkers.copy()])

    def state(self):
        return dict(walkers=self.walkers, history=self.history, replicas=[
            dict(energy=r.energy, host=r.host.tolist(), next_id=r.next_id,
                 guests=[(u, k, x.tolist()) for u, k, x in r.guests],
                 rng=r.rng.bit_generator.state, calls=r.calls, events=dict(r.events))
            for r in self.slots[1:]
        ])

    def restore(self, state):
        self.walkers = state["walkers"]
        self.history = state["history"]
        for r, row in zip(self.slots[1:], state["replicas"], strict=True):
            r.guests = [(u, k, np.asarray(x)) for u, k, x in row["guests"]]
            r.host = np.asarray(row["host"]).reshape(-1, 3)
            r.calls, r.energy = row["calls"], row["energy"]
            r.next_id = row["next_id"]
            # Counters hold cumulative trial counts. A restore replaces them.
            r.events.clear()
            r.events.update(row["events"])
            r.rng.bit_generator.state = row["rng"]

    def diagnostics(self):
        """Track adjacent exchange bottlenecks and cold-hot-cold visits."""
        n = len(self.slots)
        attempts = [0]*(n-1)
        accepts = [0]*(n-1)
        trips = [0]*n
        stages = [1]+[0]*(n-1)
        for _, i, _, accepted, walkers in self.history:
            attempts[i] += 1
            accepts[i] += int(accepted)
            cold, hot = walkers[0], walkers[-1]
            if stages[cold] == 2:
                trips[cold] += 1
            stages[cold] = 1
            if stages[hot] == 1:
                stages[hot] = 2
        return dict(temperatures_k=[r.p.temperature_k for r in self.slots],
                    attempts=attempts, accepted=accepts, round_trips=trips)
