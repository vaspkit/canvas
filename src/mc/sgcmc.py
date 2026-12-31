"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.sgcmc
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & THEORETICAL FOUNDATION:
================================================================================
1. Semi-Grand Canonical Monte Carlo (SGCMC) Open Ensemble:
   - Simulates compositional transformation and phase coexistence at fixed
     total lattice sites N, volume V, temperature T, and chemical potential
     differences Delta mu = mu_B - mu_A.
   - The genuine thermodynamic driving potential governing this ensemble is the
     Semi-Grand Free Energy (Landau Potential Psi):
         Psi = E - sum_{alpha} mu_{alpha} * N_{alpha}
   - For a candidate chemical transmutation from species A to species B:
         Delta E   = E_trial - E_current
         Delta mu  = mu_B - mu_A
         Delta Psi = Delta E - Delta mu
   - The microscopic transition satisfies detailed balance via Metropolis-Hastings:
         P_acc(A -> B) = min(1.0, exp(-beta * Delta Psi))
         where beta = 1 / (k_B * T).

2. Rigorous Ground-State & Optimal Configuration Auditing:
   - In open ensembles, comparing raw potential energy E leads to severe
     pathological artifacts due to unequal intrinsic atomic reference states
     in MLIP and DFT formalisms.
   - This engine strictly audits the Semi-Grand potential Psi:
         Psi_lowest = min_{t} [ E(t) - sum_alpha mu_alpha * N_alpha(t) ]
   - Any configuration accepted with a lower Psi updates self.lowest_structure,
     guaranteeing that exported POSCAR geometries reflect true thermodynamic
     equilibrium rather than the unmutated parent structure.

3. Explicit Vacancy-Mediated Lattice Hopping:
   - Models physical atom-vacancy exchange on the discrete connectivity graph
     governed by neighbor_cutoff under the Minimum Image Convention.
   - For vacancy hops, total stoichiometry is invariant (Delta mu = 0),
     collapsing Delta Psi strictly to Delta E.

4. Defensive SRO Integration & Output Integrity:
   - Filters out non-chemical species ('Vac') prior to passing structures into
     MultiShellSROAnalyzer, preventing KeyError exceptions.
   - Serializes both the minimal-Landau state ('sgcmc_lowest.vasp') and
     the final simulation endpoint ('sgcmc_final.vasp').
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.mc.neighbors import site_edges
from canvas.mc.occupancy import physical_atoms
from canvas.core.structure import Structure
from canvas.mc.result import MCResult
from canvas.mc.sro import MultiShellSROAnalyzer
from canvas.potentials.base import BasePotential

# Boltzmann constant in eV / K (CODATA 2018)
BOLTZMANN_CONSTANT_EV_K: float = 8.617333262145e-5


class SGCMCEngine:
    """
    High-performance Semi-Grand Canonical and Vacancy-Mediated Monte Carlo Engine.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        temperature_k: float = 300.0,
        chemical_potentials: Optional[Dict[str, float]] = None,
        species: Optional[Sequence[str]] = None,
        enable_vacancy_hopping: bool = False,
        neighbor_cutoff: float = 3.2,
        output_prefix: str = "sgcmc",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initializes the Semi-Grand Canonical Monte Carlo simulation engine.

        Args:
            struct (Structure): Initial crystal structure supercell.
            potential (BasePotential): Potential evaluator (e.g., MACE, pair potential).
            temperature_k (float): Thermal bath temperature in Kelvin.
            chemical_potentials (Optional[Dict[str, float]]): Mapping of element symbols
                to chemical potentials in eV (e.g., {'Cu': 0.0, 'Zn': 2.28}).
            species (Optional[Sequence[str]]): Target active chemical elements permitted
                for stochastic transmutations. Defaults to unique non-vacancy elements.
            enable_vacancy_hopping (bool): If True, activates physical atom-vacancy exchanges.
            neighbor_cutoff (float): Radial distance threshold (in Å) defining nearest-neighbor
                coordination for vacancy jump proposals.
            output_prefix (str): Prefix used for exported structures and logs.
            seed (Optional[int]): Pseudo-random number generator seed.
        """
        self.potential: BasePotential = potential
        self.temperature_k: float = max(float(temperature_k), 1e-6)
        self.beta: float = 1.0 / (BOLTZMANN_CONSTANT_EV_K * self.temperature_k)
        self.output_prefix: str = output_prefix
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Store baseline structures
        self.initial_structure: Structure = struct.copy()
        self.current_structure: Structure = struct.copy()

        # Resolve transmutable chemical species (strictly exclude 'Vac')
        if species is not None:
            self.transmutable_species: List[str] = [str(s) for s in species if str(s) != "Vac"]
        else:
            self.transmutable_species = sorted(
                list({el for el in self.current_structure.elements if el != "Vac"}
            ))

        # Resolve chemical potentials dictionary
        self.chem_potentials: Dict[str, float] = {}
        if chemical_potentials is not None:
            self.chem_potentials = {k: float(v) for k, v in chemical_potentials.items()}
        for sp in self.transmutable_species:
            if sp not in self.chem_potentials:
                self.chem_potentials[sp] = 0.0

        # Vacancy-hopping configuration
        self.enable_vacancy_hopping: bool = bool(enable_vacancy_hopping)
        self.neighbor_cutoff: float = float(neighbor_cutoff)

        # Baseline energy and Semi-Grand potential Psi evaluation
        self.current_energy: float = self._evaluate_energy(self.current_structure)
        self.initial_energy: float = self.current_energy
        self.current_psi: float = self._compute_semi_grand_potential(
            self.current_structure, self.current_energy
        )

        # Ground-state tracking rigorously anchored to the Semi-Grand potential Psi
        self.lowest_psi: float = self.current_psi
        self.lowest_energy: float = self.current_energy
        self.lowest_structure: Structure = self.current_structure.copy()

    # --------------------------------------------------------------------------
    # Potential & Energy Evaluation Helpers
    # --------------------------------------------------------------------------

    def _evaluate_energy(self, struct: Structure) -> float:
        """
        Evaluates potential energy of structure in eV via compute() or calculate() APIs.
        """
        struct = physical_atoms(struct)
        if struct.num_atoms == 0:
            return 0.0

        if hasattr(self.potential, "compute"):
            res = self.potential.compute(struct)
            return float(res[0]) if isinstance(res, (tuple, list)) else float(res)
        if hasattr(self.potential, "calculate"):
            res = self.potential.calculate(struct)
            return float(res["energy"])
        raise AttributeError("[SGCMCEngine] Potential lacks compute() or calculate() interface.")

    def _compute_semi_grand_potential(self, struct: Structure, potential_energy: float) -> float:
        """
        Computes the Semi-Grand Free Energy (Landau Potential):
            Psi = E - sum_{i=1}^{N} mu(species_i)
        """
        chem_offset = sum(
            self.chem_potentials.get(el, 0.0)
            for el in struct.elements
            if el != "Vac"
        )
        return float(potential_energy - chem_offset)

    # --------------------------------------------------------------------------
    # Neighborhood Graph for Vacancy Hopping
    # --------------------------------------------------------------------------

    def _get_neighbors_within_cutoff(self, center_idx: int, struct: Structure) -> List[int]:
        """
        Identifies lattice site indices within neighbor_cutoff using the Minimum
        Image Convention (MIC) across periodic boundaries.
        """
        # Vacancy hops only exchange labels. Snapshot geometry by value so
        # in-place edits and checkpoint restores invalidate stale adjacency.
        frac = struct.frac_coords
        cell = struct.lattice
        flags = tuple(struct.pbc)
        cutoff = self.neighbor_cutoff
        cache = getattr(self, "_site_cache", None)
        if (cache is None or cache[0] != cutoff or cache[1] != flags
                or not np.array_equal(cache[2], cell)
                or not np.array_equal(cache[3], frac)):
            pairs, _, distances = site_edges(struct, flags, cutoff)
            adjacency = [[] for _ in range(len(frac))]
            for i, j in pairs[(distances > 1e-3) & (distances <= cutoff)].tolist():
                adjacency[i].append(j)
                adjacency[j].append(i)
            self._site_cache = (cutoff, flags, cell.copy(), frac.copy(), adjacency)
        return self._site_cache[-1][center_idx].copy()

    # --------------------------------------------------------------------------
    # Elementary Trial Moves
    # --------------------------------------------------------------------------

    def _propose_transmutation(self) -> Tuple[bool, Structure, float, float]:
        """
        Proposes a random single-site chemical transmutation move:
            Atom on site i with species A -> species B.

        Returns:
            Tuple[bool, Structure, float, float]:
                - valid_move (bool): False if no valid candidate exists.
                - trial_struct (Structure): Modified candidate structure.
                - delta_e (float): Internal potential energy change E_new - E_old.
                - delta_psi (float): Semi-Grand potential change Delta E - Delta mu.
        """
        self._log_proposal_ratio = 0.0
        candidate_indices = [
            i for i, el in enumerate(self.current_structure.elements) if el != "Vac"
        ]
        if not candidate_indices or len(self.transmutable_species) < 2:
            return False, self.current_structure, 0.0, 0.0

        target_idx = int(self.rng.choice(candidate_indices))
        old_species = self.current_structure.elements[target_idx]

        alternative_species = [s for s in self.transmutable_species if s != old_species]
        if not alternative_species:
            return False, self.current_structure, 0.0, 0.0
        new_species = str(self.rng.choice(alternative_species))

        # Clone and mutate atomic species list
        trial_struct = self.current_structure.copy()
        trial_elements = list(trial_struct.elements)
        trial_elements[target_idx] = new_species
        trial_struct.elements = trial_elements

        trial_energy = self._evaluate_energy(trial_struct)
        delta_e = trial_energy - self.current_energy

        # Delta mu = mu(new) - mu(old)
        delta_mu = self.chem_potentials.get(new_species, 0.0) - self.chem_potentials.get(old_species, 0.0)
        delta_psi = delta_e - delta_mu

        return True, trial_struct, delta_e, delta_psi

    def _propose_vacancy_hop(self) -> Tuple[bool, Structure, float, float]:
        """
        Proposes a physical exchange move between an explicit vacancy site ('Vac')
        and one of its physical nearest neighbors within the coordination sphere.

        Returns:
            Tuple[bool, Structure, float, float]:
                - valid_move (bool): False if no vacancy or neighbor exists.
                - trial_struct (Structure): Modified candidate structure.
                - delta_e (float): Internal energy change.
                - delta_psi (float): Semi-Grand potential change (Delta Psi == Delta E).
        """
        vac_indices = [
            i for i, el in enumerate(self.current_structure.elements) if el == "Vac"
        ]
        if not vac_indices:
            return False, self.current_structure, 0.0, 0.0

        vac_idx = int(self.rng.choice(vac_indices))
        neighbors = self._get_neighbors_within_cutoff(vac_idx, self.current_structure)
        atom_neighbors = [idx for idx in neighbors if self.current_structure.elements[idx] != "Vac"]

        if not atom_neighbors:
            return False, self.current_structure, 0.0, 0.0

        partner_idx = int(self.rng.choice(atom_neighbors))

        # Swap atomic site identities
        trial_struct = self.current_structure.copy()
        trial_elements = list(trial_struct.elements)
        trial_elements[vac_idx], trial_elements[partner_idx] = (
            trial_elements[partner_idx],
            trial_elements[vac_idx],
        )
        trial_struct.elements = trial_elements

        reverse_neighbors = self._get_neighbors_within_cutoff(partner_idx, trial_struct)
        reverse_count = sum(
            trial_struct.elements[i] != "Vac" for i in reverse_neighbors
        )
        if reverse_count == 0:
            return False, self.current_structure, 0.0, 0.0
        self._log_proposal_ratio = math.log(len(atom_neighbors) / reverse_count)
        trial_energy = self._evaluate_energy(trial_struct)
        delta_e = trial_energy - self.current_energy
        # Stoichiometry is strictly conserved during vacancy hops -> Delta mu = 0
        delta_psi = delta_e

        return True, trial_struct, delta_e, delta_psi

    # --------------------------------------------------------------------------
    # Main Simulation Workflow
    # --------------------------------------------------------------------------

    def run(
        self,
        steps: int = 1000,
        transmutation_ratio: float = 0.5,
        log_interval: int = 100,
    ) -> MCResult:
        """
        Executes the Semi-Grand Canonical Monte Carlo sampling trajectory.

        Args:
            steps (int): Total number of attempted Monte Carlo sweeps.
            transmutation_ratio (float): Relative probability [0.0, 1.0] of proposing
                a chemical transmutation move versus a vacancy hop move.
            log_interval (int): Frequency of logging diagnostic metrics to stdout.

        Returns:
            MCResult: Validated data container encapsulating thermodynamic history,
                Short-Range Order parameters, and structural endpoints.
        """
        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        print(sep_double)
        print(f"{'CANVAS SEMI-GRAND CANONICAL & VACANCY MC ENGINE':^{w}}")
        print(f"  Bath Temperature (T)  : {self.temperature_k:.1f} K")
        print(f"  Vacancy Hopping Mode  : {'ENABLED' if self.enable_vacancy_hopping else 'DISABLED'}")
        print(f"  Transmutable Species  : {', '.join(self.transmutable_species)}")
        print(f"  Chemical Potentials   : {self.chem_potentials}")
        print(f"  Total Steps           : {steps}")
        print(sep_double)
        header = f"{'Step':^8} | {'Energy (eV)':^16} | {'Accept (%)':^12} | {'Active Species Fractions':^32}"
        print(header)
        print(sep_single)
        sys.stdout.flush()

        steps_rec: List[int] = []
        energies_rec: List[float] = []
        rates_rec: List[float] = []
        accepted_count: int = 0

        t_start = time.perf_counter()

        from .checkpoint import RunState

        state = RunState(
            self,
            "rng current_structure lowest_structure current_energy "
            "lowest_energy lowest_psi current_psi ",
        )
        (accepted_count, steps_rec, energies_rec, rates_rec) = state.recover(
            accepted_count, steps_rec, energies_rec, rates_rec,
        )
        for step in range(state.step+1, steps + 1):
            do_transmute = True
            if self.enable_vacancy_hopping:
                has_vacancies = "Vac" in self.current_structure.elements
                if has_vacancies:
                    do_transmute = bool(self.rng.random() < transmutation_ratio)

            if do_transmute:
                valid, trial_struct, delta_e, delta_psi = self._propose_transmutation()
            else:
                valid, trial_struct, delta_e, delta_psi = self._propose_vacancy_hop()

            if valid:
                log_acceptance = -delta_psi * self.beta + getattr(
                    self, "_log_proposal_ratio", 0.0
                )
                accept_prob = math.exp(min(0.0, log_acceptance))

                if self.rng.random() < accept_prob:
                    self.current_structure = trial_struct
                    self.current_energy += delta_e
                    self.current_psi += delta_psi
                    accepted_count += 1

                    # Fundamental Fix: Track ground state via Semi-Grand Landau potential Psi
                    if self.current_psi < self.lowest_psi:
                        self.lowest_psi = self.current_psi
                        self.lowest_energy = self.current_energy
                        self.lowest_structure = trial_struct.copy()

            if step % log_interval == 0 or step == steps:
                acc_rate = (accepted_count / step) * 100.0
                steps_rec.append(step)
                energies_rec.append(self.current_energy)
                # MCResult stores a fraction; acc_rate is only a console percent.
                rates_rec.append(accepted_count / step)

                total_atoms = self.current_structure.num_atoms
                counts: Dict[str, int] = {}
                for el in self.current_structure.elements:
                    counts[el] = counts.get(el, 0) + 1
                frac_str = ", ".join(
                    f"{el}: {counts.get(el, 0) / total_atoms:.2f}"
                    for el in self.transmutable_species
                )

                line = f"{step:8d} | {self.current_energy:16.6f} | {acc_rate:10.2f} % | {frac_str:<32}"
                print(line)
                sys.stdout.flush()

            state.save(step, accepted_count, steps_rec, energies_rec, rates_rec, final=step == steps)

        elapsed = time.perf_counter() - t_start
        print(sep_double)

        # Final active elemental concentrations
        final_concs: Dict[str, float] = {}
        for sp in self.transmutable_species:
            final_concs[sp] = self.current_structure.elements.count(sp) / self.current_structure.num_atoms

        # Warren-Cowley SRO evaluation with vacancy filtering
        try:
            sro_struct = self.current_structure
            if "Vac" in sro_struct.elements:
                valid_idx = [i for i, el in enumerate(sro_struct.elements) if el != "Vac"]
                sro_struct = Structure._from_native(
                    lattice=sro_struct.lattice.copy(),
                    frac_coords=sro_struct.frac_coords[valid_idx].copy(),
                    elements=[sro_struct.elements[i] for i in valid_idx],
                    pbc_dimension=sro_struct.pbc_dimension,
                )

            analyzer = MultiShellSROAnalyzer(
                struct=sro_struct,
                cutoffs=[self.neighbor_cutoff],
                species=self.transmutable_species,
            )
            sro_tensor = analyzer.compute()
        except Exception as err:
            print(f">>> [WARNING] SRO tensor calculation bypassed: {err}")
            sro_tensor = np.zeros((1, len(self.transmutable_species), len(self.transmutable_species)))

        # Serialize optimal and terminal supercell geometries to VASP POSCAR format
        out_lowest = f"{self.output_prefix}_lowest.vasp"
        out_final = f"{self.output_prefix}_final.vasp"
        try:
            self.lowest_structure.to_file(out_lowest, fmt="vasp")
            self.current_structure.to_file(out_final, fmt="vasp")
            print(f">>> [SGCMCEngine] Lowest Landau potential state exported to : '{out_lowest}'")
            print(f">>> [SGCMCEngine] Final trajectory state exported to          : '{out_final}'")
        except Exception as io_err:
            print(f">>> [WARNING] Failed to write structural output files: {io_err}")

        return MCResult(
            steps=np.array(steps_rec, dtype=np.int64),
            temperatures=np.full(len(steps_rec), self.temperature_k, dtype=np.float64),
            energies=np.array(energies_rec, dtype=np.float64),
            acceptance_rates=np.array(rates_rec, dtype=np.float64),
            sro_steps=np.array([steps], dtype=np.int64),
            sro_matrices=sro_tensor,
            species=self.transmutable_species,
            concentrations=final_concs,
            initial_structure=self.initial_structure,
            final_structure=self.current_structure,
            lowest_structure=self.lowest_structure,
            initial_energy=float(self.initial_energy),
            final_energy=float(self.current_energy),
            lowest_energy=float(self.lowest_energy),
            elapsed_time=elapsed,
            throughput=steps / max(elapsed, 1e-6),
            regime="Semi-Grand Canonical (SGCMC) Open Ensemble",
        )


__all__ = ["SGCMCEngine"]
