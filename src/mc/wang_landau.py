"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.wang_landau
Author: CANVAS Core Development Team

================================================================================
THEORETICAL FOUNDATIONS & COMPUTATIONAL MECHANICS:
================================================================================
1. Flat-Histogram Wang-Landau Monte Carlo Sampling:
   - The Wang-Landau algorithm computes the microcanonical configurational
     Density of States (DOS) g(E), or equivalently the microcanonical entropy
     S(E) = ln g(E), directly across a specified energy range [E_min, E_max].
   - Unlike canonical Metropolis sampling which spends excessive time trapped in
     deep potential energy funnels, the random walk in energy space is governed
     by the microcanonical acceptance criterion:
         P(E_A -> E_B) = min( 1.0, g(E_A) / g(E_B) )
                       = min( 1.0, exp( S(E_A) - S(E_B) ) )

2. Histogram Flattening & Factor Decay Dynamics:
   - Whenever an energy bin k (where E in [E_k, E_{k+1})) is visited, its accumulated
     entropy is systematically penalized to encourage exploration of under-sampled states:
         S(E_k) <- S(E_k) + ln(f)
         H(E_k) <- H(E_k) + 1
   - Once the energy histogram H(E) satisfies the flatness criterion across all
     active energy bins:
         min(H(E)) >= flatness_threshold * mean(H(E))
     the modification factor is refined via square-root decay:
         ln(f) <- 0.5 * ln(f)
     and the histogram is cleared: H(E) <- 0.
   - The procedure iterates until ln(f) drops below the convergence criterion f_final.

3. Canonical Thermodynamics from g(E):
   - Once ln g(E) converges, all canonical thermodynamic observables (Helmholtz
     free energy F(T), internal energy <E>(T), entropy S(T), and heat capacity C_v(T))
     can be calculated at arbitrary temperatures via the partition function:
         Z(T) = sum_k g(E_k) * exp( - E_k / (k_B * T) )
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential

# Boltzmann constant in eV / K (CODATA 2018)
BOLTZMANN_CONSTANT_EV_K: float = 8.617333262145e-5


@dataclass
class WangLandauResult:
    """
    Encapsulates results from a Wang-Landau flat-histogram density of states calculation.
    """
    total_steps: int
    energy_bins: np.ndarray
    log_dos: np.ndarray
    histogram: np.ndarray
    f_history: List[float]
    converged: bool
    wall_time: float
    initial_energy: float
    final_energy: float
    params: Dict[str, Any] = field(default_factory=dict)

    def get_canonical_energy(self, temperatures_k: Sequence[float]) -> np.ndarray:
        """
        Computes canonical ensemble expectation energy <E>(T) across target temperatures.
        """
        t_arr = np.maximum(np.array(temperatures_k, dtype=np.float64), 1e-6)
        e_centers = self.energy_bins
        s_vals = self.log_dos - np.max(self.log_dos)  # Numerical stabilization

        avg_energies = []
        for t in t_arr:
            beta = 1.0 / (BOLTZMANN_CONSTANT_EV_K * t)
            # <E> = sum(E_i exp(log(g_i) - beta E_i)) / Z. Subtract
            # the largest full exponent so the ratio is independent of the
            # energy zero and remains finite at low temperature (E_i in eV).
            log_weights = s_vals - beta * e_centers
            weights = np.exp(log_weights - np.max(log_weights))
            z = np.sum(weights)
            if z > 0:
                avg_energies.append(float(np.sum(e_centers * weights) / z))
            else:
                avg_energies.append(float(np.mean(e_centers)))
        return np.array(avg_energies)


class WangLandauEngine:
    """
    High-performance Flat-Histogram Wang-Landau Density of States (DOS) Sampling Engine.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes the Wang-Landau sampling engine.

        Args:
            struct (Structure): Starting crystal structure configuration.
            potential (BasePotential): Potential energy evaluator (MACE, ASE, etc.).
            params (Optional[Dict[str, Any]]): Configuration dictionary controlling WL dynamics.
        """
        self.struct: Structure = struct.copy()
        self.potential: BasePotential = potential

        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self.params: Dict[str, Any] = merged_params

        # Simulation boundaries and histogram parameters
        self.bin_width: float = float(self.params.get("bin_width", 0.25))
        self.flatness: float = float(self.params.get("flatness_criterion", 0.80))
        self.f_final: float = float(self.params.get("f_final", 1e-3))
        self.max_steps: int = int(self.params.get("max_steps", 1000))
        self.log_interval: int = int(self.params.get("log_interval", 100))
        self.output_prefix: str = str(self.params.get("output_prefix", "wl"))

        seed = self.params.get("seed", None)
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Baseline energy evaluation
        self.current_energy: float = self._evaluate_energy(self.struct)
        self.initial_energy: float = self.current_energy

        # Dynamic energy window allocation centered around initial state
        raw_e_min = self.params.get("energy_min")
        raw_e_max = self.params.get("energy_max")

        if raw_e_min is not None and raw_e_max is not None:
            self.e_min: float = float(raw_e_min)
            self.e_max: float = float(raw_e_max)
            # Guard against starting configuration falling outside prescribed window
            if self.current_energy < self.e_min:
                self.e_min = self.current_energy - 5.0 * self.bin_width
            if self.current_energy >= self.e_max:
                self.e_max = self.current_energy + 5.0 * self.bin_width
        else:
            # Default auto-window: span +- 15 eV around initial energy
            span = 15.0
            self.e_min = self.current_energy - span
            self.e_max = self.current_energy + span

        # Discretize energy bins
        self.num_bins: int = max(2, int(math.ceil((self.e_max - self.e_min) / self.bin_width)))
        self.bin_centers: np.ndarray = self.e_min + (np.arange(self.num_bins) + 0.5) * self.bin_width

        # Entropy S(E) and sampling histogram H(E)
        self.log_dos: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)
        self.histogram: np.ndarray = np.zeros(self.num_bins, dtype=np.float64)

        # Active species for Kawasaki coordination exchange (strictly excludes vacancies)
        self.species_pool: List[str] = sorted(
            list({el for el in self.struct.elements if el != "Vac"})
        )

    def _evaluate_energy(self, structure: Structure) -> float:
        """Evaluates potential energy of structure in eV."""
        if hasattr(self.potential, "compute"):
            res = self.potential.compute(structure)
            return float(res[0]) if isinstance(res, (tuple, list)) else float(res)
        if hasattr(self.potential, "calculate"):
            res = self.potential.calculate(structure)
            return float(res["energy"])
        raise AttributeError("[WangLandauEngine] Potential lacks compute() or calculate() interface.")

    def _energy_to_bin(self, energy: float) -> Optional[int]:
        """Maps continuous energy scalar to discrete histogram bin index."""
        if energy < self.e_min or energy >= self.e_max:
            return None
        idx = int((energy - self.e_min) / self.bin_width)
        return min(max(0, idx), self.num_bins - 1)

    def _propose_kawasaki_swap(self) -> Tuple[bool, Structure, float]:
        """Proposes a stochastic Kawasaki atom swap between two distinct chemical species."""
        elements = self.struct.elements
        n_atoms = len(elements)
        if len(self.species_pool) < 2 or n_atoms < 2:
            return False, self.struct, self.current_energy

        # Pick two distinct lattice sites with distinct species
        idx_a = int(self.rng.integers(0, n_atoms))
        sp_a = elements[idx_a]

        # Locate candidates of distinct element
        candidates = [i for i, el in enumerate(elements) if el != sp_a and el != "Vac"]
        if not candidates:
            return False, self.struct, self.current_energy

        idx_b = int(self.rng.choice(candidates))

        # Synthesize swapped candidate
        trial_struct = self.struct.copy()
        trial_elements = list(trial_struct.elements)
        trial_elements[idx_a], trial_elements[idx_b] = trial_elements[idx_b], trial_elements[idx_a]
        trial_struct.elements = trial_elements

        trial_energy = self._evaluate_energy(trial_struct)
        return True, trial_struct, trial_energy

    def run(self) -> WangLandauResult:
        """Executes the Wang-Landau flat-histogram sampling sequence."""
        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        print(sep_double)
        print(f"{'CANVAS FLAT-HISTOGRAM WANG-LANDAU DOS ENGINE':^{w}}")
        print(f"  Energy Range          : [{self.e_min:.2f}, {self.e_max:.2f}] eV (Bin width: {self.bin_width:.3f} eV)")
        print(f"  Total Energy Bins     : {self.num_bins}")
        print(f"  Flatness Threshold    : {self.flatness * 100.0:.1f} %")
        print(f"  Final ln(f) Cutoff    : {self.f_final:.2e}")
        print(f"  Step Upper Bound      : {self.max_steps}")
        print(sep_double)
        header = f"{'Step':^8} | {'ln(f)':^10} | {'Visited':^9} | {'Min(H)':^8} | {'Mean(H)':^9} | {'Flatness':^10}"
        print(header)
        print(sep_single)
        sys.stdout.flush()

        ln_f: float = 1.0
        f_history: List[float] = [ln_f]
        current_bin = self._energy_to_bin(self.current_energy)
        if current_bin is None:
            current_bin = max(0, min(self.num_bins - 1, int(self.num_bins / 2)))

        t_start = time.perf_counter()
        step = 0
        converged = False

        from .checkpoint import RunState

        state = RunState(
            self,
            "rng struct current_energy histogram log_dos ",
        )
        (ln_f, current_bin, converged, f_history) = state.recover(
            ln_f, current_bin, converged, f_history,
        )
        step = state.step
        while step < self.max_steps and ln_f >= self.f_final:
            step += 1

            # Propose candidate configuration
            valid, trial_struct, trial_energy = self._propose_kawasaki_swap()
            if valid:
                trial_bin = self._energy_to_bin(trial_energy)
                if trial_bin is not None:
                    # Wang-Landau acceptance probability: min(1, g(old) / g(new))
                    delta_s = self.log_dos[current_bin] - self.log_dos[trial_bin]
                    p_acc = 1.0 if delta_s >= 0.0 else math.exp(delta_s)

                    if self.rng.random() < p_acc:
                        self.struct = trial_struct
                        self.current_energy = trial_energy
                        current_bin = trial_bin

            # Accumulate entropy and histogram at visited bin
            self.log_dos[current_bin] += ln_f
            self.histogram[current_bin] += 1.0

            # Periodically audit histogram flatness
            if step % 20 == 0:
                active_mask = self.histogram > 0
                visited_count = int(np.sum(active_mask))
                complete = (visited_count == self.num_bins
                            or not getattr(self, "_strict_window", False))
                if complete and visited_count > 1:
                    h_min = float(np.min(self.histogram[active_mask]))
                    h_mean = float(np.mean(self.histogram[active_mask]))
                    current_flatness = h_min / max(h_mean, 1e-9)

                    # Check if histogram is flat across visited phase space
                    if current_flatness >= self.flatness:
                        ln_f *= 0.5
                        f_history.append(ln_f)
                        self.histogram[:] = 0.0  # Reset histogram for next refinement stage
                        if ln_f < self.f_final:
                            converged = True

            state.save(step, ln_f, current_bin, converged, f_history,
                       final=converged or step == self.max_steps)
            if converged:
                break
            if step % self.log_interval == 0 or step == self.max_steps:
                active_mask = self.histogram > 0
                visited_count = int(np.sum(active_mask))
                h_min = float(np.min(self.histogram[active_mask])) if visited_count > 0 else 0.0
                h_mean = float(np.mean(self.histogram[active_mask])) if visited_count > 0 else 0.0
                flat_pct = (h_min / max(h_mean, 1e-9)) * 100.0 if visited_count > 0 else 0.0

                line = f"{step:8d} | {ln_f:10.4e} | {visited_count:4d}/{self.num_bins:<4d} | {h_min:8.1f} | {h_mean:9.1f} | {flat_pct:8.2f} %"
                print(line)
                sys.stdout.flush()

        elapsed = time.perf_counter() - t_start
        print(sep_double)

        status_str = "CONVERGED" if converged else "TERMINATED (Step Limit)"
        print(f">>> [WangLandauEngine] Execution {status_str} in {step} steps ({elapsed:.2f} s).")

        return WangLandauResult(
            total_steps=step,
            energy_bins=self.bin_centers,
            log_dos=self.log_dos,
            histogram=self.histogram,
            f_history=f_history,
            converged=converged,
            wall_time=elapsed,
            initial_energy=self.initial_energy,
            final_energy=self.current_energy,
            params=self.params,
        )


# Comprehensive compatibility aliases ensuring canvas/mc/__init__.py works seamlessly
WangLandauMC = WangLandauEngine
WangLandau = WangLandauEngine
WangLandauSampler = WangLandauEngine

__all__ = [
    "WangLandauEngine",
    "WangLandauMC",
    "WangLandau",
    "WangLandauSampler",
    "WangLandauResult",
]