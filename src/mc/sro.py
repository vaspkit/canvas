"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.sro
Author: CANVAS Core Development Team

================================================================================
THEORETICAL FOUNDATIONS & MATHEMATICAL FORMULATION:
================================================================================
1. Warren-Cowley Short-Range Order (WC-SRO) Parameter:
   For a multicomponent crystalline alloy or solid solution, the spatial
   correlation between chemical species i and j in the m-th coordination shell
   is quantified by the Cowley short-range order parameter:
       alpha_{ij}^{(m)} = 1 - ( P_{ij}^{(m)} / c_j )
   where:
       - c_j is the global atomic fraction (concentration) of species j within
         the active alloy lattice.
       - P_{ij}^{(m)} is the conditional probability of finding an atom of
         species j in the m-th coordination shell around a central atom of species i.

2. Microscopic Pair Counting & Normalization:
   Let N_i be the number of atoms of species i, and let n_{k, j}^{(m)} be the
   number of neighbors of species j in shell m surrounding central atom k (with k in i).
   The conditional probability is rigorously evaluated as:
       P_{ij}^{(m)} = ( sum_{k in i} n_{k, j}^{(m)} ) / ( sum_{k in i} Z_k^{(m)} )
   where Z_k^{(m)} = sum_j n_{k, j}^{(m)} is the total coordination number of
   active lattice sites in shell m around site k.

3. Physical Interpretation:
   - alpha_{ij}^{(m)} < 0 : Chemical ordering / preferential affinity (attractive i-j pairs).
   - alpha_{ij}^{(m)} = 0 : Complete stochastic disorder / ideal random solid solution.
   - alpha_{ij}^{(m)} > 0 : Clustering / phase segregation / chemical repulsion.

4. Robust Filtering of Vacancies and Passive Sites:
   - In vacancy-mediated kinetics or partial-sublattice models, explicit vacant
     sites ('Vac') or non-participating host atoms must NOT corrupt the chemical
     composition c_j or trigger indexing errors.
   - Unlisted species are safely mapped to index -1 and excluded from all
     conditional probability accumulators.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.mc.neighbors import site_edges


class MultiShellSROAnalyzer:
    """
    High-performance multicomponent Warren-Cowley Short-Range Order (WC-SRO)
    tensor evaluator supporting arbitrary radial coordination shells and
    graceful vacancy/passive-site filtering.
    """

    def __init__(
        self,
        struct: Structure,
        cutoffs: Sequence[float],
        species: Optional[Sequence[str]] = None,
        lower_cutoffs: Optional[Sequence[float]] = None,
    ) -> None:
        """
        Initializes the Multi-Shell SRO Analyzer.

        Args:
            struct (Structure): Atomic crystal structure conforming to CANVAS Structure.
            cutoffs (Sequence[float]): Outer radial cutoff radii (in Å) for each shell
                m = 1, 2, ..., M. If lower_cutoffs is None, shell m spans
                (cutoffs[m-1], cutoffs[m]] with cutoffs[-1] implicitly 0.0.
            species (Optional[Sequence[str]]): Target chemical species to analyze.
                If None, automatically identified from non-vacancy elements in struct.
            lower_cutoffs (Optional[Sequence[float]]): Explicit lower distance bounds
                (in Å) for each coordination shell. Must match length of cutoffs.
        """
        self.structure: Structure = struct.copy()
        self.num_atoms: int = struct.num_atoms

        # Resolve target species pool (strictly excludes explicit vacancies 'Vac')
        if species is not None:
            self.species: List[str] = [str(s) for s in species if str(s) != "Vac"]
        else:
            self.species = sorted(
                list({el for el in self.structure.elements if el != "Vac"}
            ))

        self.num_species: int = len(self.species)
        self.species_to_idx: Dict[str, int] = {
            sp: i for i, sp in enumerate(self.species)
        }

        # Resolve shell radial boundaries
        self.upper_cutoffs: np.ndarray = np.array(cutoffs, dtype=np.float64)
        self.num_shells: int = len(self.upper_cutoffs)

        if lower_cutoffs is not None:
            self.lower_cutoffs: np.ndarray = np.array(lower_cutoffs, dtype=np.float64)
            if len(self.lower_cutoffs) != self.num_shells:
                raise ValueError("[MultiShellSROAnalyzer] lower_cutoffs length must match cutoffs.")
        else:
            # Automatic contiguous shell assignment: [0, r1], (r1, r2], (r2, r3], ...
            lows = np.zeros(self.num_shells, dtype=np.float64)
            if self.num_shells > 1:
                lows[1:] = self.upper_cutoffs[:-1]
            self.lower_cutoffs = lows

        # Enforce inner physical threshold to exclude self-interaction (r > 1e-3 A)
        self.lower_cutoffs = np.maximum(self.lower_cutoffs, 1e-3)

    def _compute_active_concentrations(
        self, atom_species_idx: np.ndarray
    ) -> np.ndarray:
        """
        Calculates global atomic concentrations c_j normalized strictly over the
        active chemical species ensemble (ignoring vacancies or passive sites).

        Args:
            atom_species_idx (np.ndarray): Integer species indices (-1 for non-active).

        Returns:
            np.ndarray: 1D array of length num_species containing fractional abundances.
        """
        counts = np.zeros(self.num_species, dtype=np.float64)
        for idx in atom_species_idx:
            if idx >= 0:
                counts[idx] += 1.0

        total_active = np.sum(counts)
        if total_active <= 0.0:
            return np.full(self.num_species, 1.0 / max(1, self.num_species))

        return counts / total_active

    def compute_distance_matrix(self) -> np.ndarray:
        """
        Computes pairwise Cartesian Euclidean distance matrix under periodic
        boundary conditions applying the Minimum Image Convention (MIC).

        Returns:
            np.ndarray: Symmetric (N, N) distance array in Angstroms.
        """
        frac = self.structure.frac_coords
        lattice = self.structure.lattice

        # Vectorized fractional pairwise displacement: delta_ij = frac_i - frac_j
        delta_frac = frac[:, np.newaxis, :] - frac[np.newaxis, :, :]

        # Minimum Image Convention in fractional coordinates
        delta_frac = minimum_image(
            delta_frac @ self.structure.lattice,
            self.structure.lattice,
            self.structure.pbc,
        ) @ np.linalg.inv(self.structure.lattice)

        # Transform to Cartesian coordinates (N, N, 3)
        cart_disp = delta_frac @ lattice

        # Euclidean norm
        return np.linalg.norm(cart_disp, axis=-1)

    def compute(self) -> np.ndarray:
        """
        Computes the complete Warren-Cowley Short-Range Order tensor across all
        prescribed coordination shells.

        Returns:
            np.ndarray: SRO tensor of shape (M, num_species, num_species), where
                tensor[m, i, j] represents alpha_{ij} in shell m.
        """
        if self.num_species < 2:
            return np.zeros((self.num_shells, self.num_species, self.num_species), dtype=np.float64)

        # Safe mapping: unlisted elements or 'Vac' map cleanly to -1
        atom_species_idx = np.array(
            [self.species_to_idx.get(el, -1) for el in self.structure.elements],
            dtype=np.int32,
        )

        concentrations = self._compute_active_concentrations(atom_species_idx)
        # One search for all shells, including overlapping custom intervals.
        pairs, _, distances = site_edges(
            self.structure, self.structure.pbc, np.max(self.upper_cutoffs, initial=0.)
        )
        left, right = atom_species_idx[pairs.T]
        active = (left >= 0) & (right >= 0)

        sro_tensor = np.zeros(
            (self.num_shells, self.num_species, self.num_species), dtype=np.float64
        )

        for m in range(self.num_shells):
            r_min = self.lower_cutoffs[m]
            r_max = self.upper_cutoffs[m]

            mask = active & (distances > r_min) & (distances <= r_max)
            # Count both directions, including two contributions for like species.
            codes = left[mask].astype(np.int64) * self.num_species + right[mask]
            counts = np.bincount(codes, minlength=self.num_species**2)
            counts = counts.reshape(self.num_species, self.num_species)
            pair_counts = (counts + counts.T).astype(np.float64)
            total_shell_neighbors = pair_counts.sum(axis=1)

            # Evaluate conditional probabilities P_{ij} and Warren-Cowley alpha
            for i in range(self.num_species):
                z_i = total_shell_neighbors[i]
                for j in range(self.num_species):
                    c_j = concentrations[j]
                    if z_i > 0.0 and c_j > 1e-12:
                        p_ij = pair_counts[i, j] / z_i
                        sro_tensor[m, i, j] = 1.0 - (p_ij / c_j)
                    else:
                        sro_tensor[m, i, j] = 0.0

        return sro_tensor

    def get_summary_dict(self) -> Dict[str, Any]:
        """
        Returns structured dictionary containing species metadata, shell boundaries,
        and evaluated WC-SRO tensors.
        """
        tensor = self.compute()
        return {
            "species": list(self.species),
            "num_shells": self.num_shells,
            "shell_cutoffs": [
                {"shell": m + 1, "r_min": float(self.lower_cutoffs[m]), "r_max": float(self.upper_cutoffs[m])}
                for m in range(self.num_shells)
            ],
            "sro_tensor": tensor,
        }


def compute_multishell_sro(
    struct: Structure,
    cutoffs: Sequence[float],
    species: Optional[Sequence[str]] = None,
    lower_cutoffs: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Convenience functional interface to evaluate the Warren-Cowley Short-Range
    Order (WC-SRO) tensor for a structure across multiple radial coordination shells.

    Args:
        struct (Structure): Atomic crystal structure.
        cutoffs (Sequence[float]): Radial cutoffs (in Å) defining coordination shells.
        species (Optional[Sequence[str]]): Target chemical species.
        lower_cutoffs (Optional[Sequence[float]]): Lower radial bounds (in Å).

    Returns:
        np.ndarray: SRO tensor of shape (num_shells, num_species, num_species).
    """
    analyzer = MultiShellSROAnalyzer(
        struct=struct,
        cutoffs=cutoffs,
        species=species,
        lower_cutoffs=lower_cutoffs,
    )
    return analyzer.compute()


__all__ = ["MultiShellSROAnalyzer", "compute_multishell_sro"]
