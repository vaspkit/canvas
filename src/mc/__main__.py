"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.__main__
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. Standalone CLI Entry Point:
   - Provides direct command-line execution for MCMC, Simulated Annealing,
     SGCMC, Wang-Landau, Parallel Tempering, Genetic Algorithm, and KMC:
     `python -m canvas.mc [options]`.

2. Dynamic Potential Resolution & Self-Contained Fallback:
   - Locates pre-trained ML potential models (e.g., MACE .model checkpoints).
   - Features a built-in analytical Lennard-Jones alloy potential for zero-dependency CI.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, List, Optional
import numpy as np

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from canvas.mc import (
    MCEngine,
    KMCEngine,
    ParallelTempering,
    GeneticAlgorithm,
    SGCMCEngine,
    WangLandauMC,
    resolve_mc_params,
)


class AnalyticalMockAlloyPotential(BasePotential):
    """Lightweight analytical Lennard-Jones alloy potential for verification."""

    def __init__(self) -> None:
        super().__init__()
        self.sigma = 2.50
        self.epsilon_matrix = {
            ("Fe", "Fe"): 0.30,
            ("Ni", "Ni"): 0.30,
            ("Cr", "Cr"): 0.30,
            ("Fe", "Ni"): 0.45,
            ("Fe", "Cr"): 0.40,
            ("Ni", "Cr"): 0.50,
        }

    def compute(
        self,
        struct: Structure,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> tuple[float, Optional[np.ndarray], None]:
        """Return exchange energies for this fixed-lattice demonstration.

        The legacy zero forces are placeholders, unsuitable for dynamics or
        geometry optimization. No stress tensor is available for this demo.
        """
        result = self.calculate(struct)
        return result["energy"], result["forces"] if compute_forces else None, None

    def calculate(self, struct: Structure) -> dict[str, Any]:
        frac = struct.frac_coords
        lattice = struct.lattice
        elements = struct.elements
        n = len(elements)

        delta_frac = frac[:, np.newaxis, :] - frac[np.newaxis, :, :]
        from canvas.core.geometry import minimum_image

        delta_cart = minimum_image(delta_frac @ lattice, lattice, struct.pbc)
        dist_mat = np.linalg.norm(delta_cart, axis=-1)

        total_energy = 0.0
        rcut = 6.0

        for i in range(n):
            for j in range(i + 1, n):
                r = dist_mat[i, j]
                if 1e-3 < r < rcut:
                    pair = tuple(sorted([elements[i], elements[j]]))
                    # The table retains its published key order. Cr sorts
                    # before Fe and Ni, so check the reverse key as well.
                    eps = self.epsilon_matrix.get(pair)
                    if eps is None:
                        eps = self.epsilon_matrix.get(pair[::-1], 0.35)
                    sr6 = (self.sigma / r) ** 6
                    total_energy += 4.0 * eps * (sr6**2 - sr6)

        return {"energy": total_energy, "forces": np.zeros((n, 3), dtype=np.float64)}


def build_synthetic_fcc_hea(size: tuple[int, int, int] = (3, 3, 3)) -> Structure:
    a = 3.58
    lattice_prim = np.array([
        [0.0, a / 2, a / 2],
        [a / 2, 0.0, a / 2],
        [a / 2, a / 2, 0.0],
    ], dtype=np.float64)

    prim = Structure._from_native(
        lattice=lattice_prim,
        frac_coords=np.array([[0.0, 0.0, 0.0]]),
        elements=["Fe"],
        pbc_dimension=3,
    )
    supercell = prim.make_supercell(list(size))
    species_pool = ["Fe", "Ni", "Cr"]
    elements = [species_pool[i % len(species_pool)] for i in range(supercell.num_atoms)]
    rng = np.random.default_rng(42)
    rng.shuffle(elements)

    # For KMC demonstrations, inject a single lattice vacancy 'Vac' at site 0
    elements[0] = "Vac"

    supercell.elements = elements
    supercell.comment = f"Synthetic FCC FeNiCr {size[0]}x{size[1]}x{size[2]} Disordered Supercell with Vacancy"
    return supercell


def main() -> None:
    tokens = sys.argv[1:]
    modes = {"gcmc", "vcsgc", "npt", "gibbs"}
    flags = {"--mode="+mode for mode in modes}
    if flags.intersection(tokens) or any(
        key == "--mode" and val in modes for key, val in zip(tokens, tokens[1:])
    ):
        from canvas.cli import main as dispatch

        # The new mode uses canonical flags and native registry defaults.
        tokens = [t.replace("--mode", "--mc-mode", 1)
                  if t in flags or t == "--mode" else t for t in tokens]
        raise SystemExit(dispatch(["--task", "mc", *tokens]))
    handled = handle_module_cli('mc', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.mc",
        description="CANVAS Monte Carlo, Simulated Annealing, SGCMC, KMC & Genetic Algorithm Suite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Execution Mode Selection
    parser.add_argument(
        "--mode",
        type=str,
        default="sa",
        choices=["sa", "canonical", "sgcmc", "gcmc", "wang_landau", "wl", "pt", "ga", "kmc"],
        help="Simulation paradigm: 'sa', 'kmc', 'sgcmc', 'wang_landau', 'pt', or 'ga'.",
    )

    # Structure & Model
    parser.add_argument("-s", "--structure", type=str, default=None, help="Input structure file (POSCAR / CIF).")
    parser.add_argument("-m", "--model", type=str, default=None, help="ML model checkpoint path (.model).")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"], help="Hardware device.")

    # Core Annealing / Timing Controls
    parser.add_argument("--steps", type=int, default=1000, help="Total trial steps or KMC transition events.")
    parser.add_argument("--t-init", type=float, default=1500.0, help="Initial temperature in Kelvin (for SA).")
    parser.add_argument("--t-final", type=float, default=300.0, help="Simulation/Final temperature in Kelvin.")
    parser.add_argument("--schedule", type=str, default="exponential", choices=["exponential", "linear", "isothermal"])

    # Swap Strategy & Micro-Relaxation
    parser.add_argument("--swap-mode", type=str, default="hybrid", choices=["random", "neighbor", "hybrid"])
    parser.add_argument("--neighbor-cutoff", type=float, default=3.2, help="Coordination cutoff in Å.")
    parser.add_argument("--relax-substeps", type=int, default=0, help="Clamped-cell ionic relaxation steps.")

    # KMC Parameters
    parser.add_argument("--kmc-mode", type=str, default="vacancy", choices=["vacancy", "exchange"], help="KMC migration mode.")
    parser.add_argument("--attempt-freq", type=float, default=1e13, help="KMC attempt frequency nu_0 in s^-1.")
    parser.add_argument("--base-barrier", type=float, default=0.65, help="KMC baseline migration barrier E_0 in eV.")
    parser.add_argument("--bep-alpha", type=float, default=0.50, help="KMC Bell-Evans-Polanyi alpha coefficient.")
    parser.add_argument("--max-time", type=float, default=None, help="KMC maximum physical simulated time in seconds.")

    # Advanced Extensions (SGCMC / Vacancy / WL / MultiShell)
    parser.add_argument("--chem-pot", type=str, default=None, help="Chemical potentials for SGCMC (e.g. \"{'Ni': -0.15}\").")
    parser.add_argument("--vac-hopping", action="store_true", help="Enable explicit vacancy-mediated hopping in SGCMC.")
    parser.add_argument("--wl-bounds", type=str, default=None, help="Energy window for Wang-Landau: 'E_min,E_max'.")
    parser.add_argument("--sro-cutoffs", type=str, default=None, help="Multi-shell radial cutoffs: '3.0,4.2,5.5'.")

    # Logging & I/O
    parser.add_argument("-o", "--output-prefix", type=str, default="mc", help="Prefix for output artifacts.")
    parser.add_argument("--seed", type=int, default=42, help="Random number generator seed.")

    add_json_cli_options(parser, 'mc')
    args = parser.parse_args()

    for value, label in ((args.structure, 'Structure'), (args.model, 'Model')):
        if value and not Path(value).is_file():
            sys.stderr.write(f'[Error] {label} file not found: {value}\n')
            raise SystemExit(1)

    # 1. Structure Initialization
    if args.structure and Path(args.structure).is_file():
        structure = Structure.from_file(args.structure, backend=None)
    else:
        structure = build_synthetic_fcc_hea((3, 3, 3))

    # 2. Potential Instantiation
    if args.model and Path(args.model).is_file():
        from canvas.potentials.mlip.mace import MACEPotential
        potential = MACEPotential(model_path=args.model, device=args.device, dtype="float64")
    else:
        potential = AnalyticalMockAlloyPotential()

    # 3. Parameters Packaging
    user_dict: dict[str, Any] = {
        "steps": args.steps,
        "initial_temperature_k": args.t_init,
        "temperature_k": args.t_final,
        "schedule": args.schedule,
        "swap_mode": args.swap_mode,
        "neighbor_cutoff": args.neighbor_cutoff,
        "relax_substeps": args.relax_substeps,
        "output_prefix": args.output_prefix,
        "seed": args.seed,
        "log_interval": max(1, args.steps // 10),
        "enable_vacancy_hopping": args.vac_hopping,
        "chemical_potentials": args.chem_pot,
        "wl_energy_bounds": args.wl_bounds,
        "sro_cutoffs": args.sro_cutoffs,
        "kmc_mode": args.kmc_mode,
        "attempt_frequency": args.attempt_freq,
        "base_barrier": args.base_barrier,
        "bep_alpha": args.bep_alpha,
        "max_time_s": args.max_time,
    }
    params = resolve_mc_params(user_dict)

    # 4. Dispatch Paradigm Execution
    mode = args.mode.lower()
    if mode == "kmc":
        kmc_engine = KMCEngine(struct=structure, potential=potential, params=params)
        res = kmc_engine.run(total_steps=params.total_steps, max_time_s=params.max_time_s)
        print(res.summary())

    elif mode == "sgcmc":
        sg_engine = SGCMCEngine(
            struct=structure,
            potential=potential,
            temperature_k=params.temperature_k,
            chemical_potentials=params.chemical_potentials,
            enable_vacancy_hopping=params.enable_vacancy_hopping,
            seed=params.seed,
        )
        res = sg_engine.run(steps=params.steps)
        print(res.summary())

    elif mode in ("wang_landau", "wl"):
        bounds = tuple(params.wl_energy_bounds or (-120.0, -80.0))
        wl_engine = WangLandauMC(
            struct=structure,
            potential=potential,
            params={
                "energy_min": bounds[0],
                "energy_max": bounds[1],
                "bin_width": 0.25,
                "flatness_criterion": params.wl_flatness,
                "f_final": params.wl_f_final,
                "max_steps": params.steps,
                "seed": params.seed,
            },
        )
        wl_res = wl_engine.run()
        t_grid = np.linspace(100.0, 1500.0, 100)
        e_canon = wl_res.get_canonical_energy(t_grid)
        print(f">>> [WL-MC] Canonical energy range across [100 K, 1500 K]: [{e_canon[0]:.2f} eV, {e_canon[-1]:.2f} eV]")

    elif mode == "pt":
        pt_engine = ParallelTempering(struct=structure, potential=potential, params=params)
        res = pt_engine.run()
        print(res.summary())

    elif mode == "ga":
        ga_engine = GeneticAlgorithm(struct=structure, potential=potential, params=params)
        res = ga_engine.run()
        print(res.summary())

    else:
        mc_engine = MCEngine(struct=structure, potential=potential, params=params)
        res = mc_engine.run()
        print(res.summary())


if __name__ == "__main__":
    main()
