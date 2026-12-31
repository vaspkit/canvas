"""mc_FeNi: input calculation example.

The CONFIG dictionary is the Python API parameter template. It is equivalent
to the accompanying task.in and JSON deck. Use --check before launching;
use --compare to execute all three formats in isolated directories.
"""

from __future__ import annotations

from pathlib import Path
import sys

EXAMPLES_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "_common.py").is_file()
)
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _common import main

CONFIG = {
    "example_version": "1.0",
    "jobs": [
        {
            "id": "canonical",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "mc",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "3D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "dataset_type": "omat_pbe",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                },
                "mc": {
                    "mc_mode": "canonical",
                    "total_steps": 40,
                    "temperature_k": 800.0,
                    "initial_temperature_k": 800.0,
                    "random_seed": 42,
                    "neighbor_cutoff": 3.0,
                    "relax_substeps": 0,
                    "print_interval": 10,
                    "output_prefix": "../../benchmark/example_outputs/mc_FeNi/canonical",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "sgcmc",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "mc",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "3D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "dataset_type": "omat_pbe",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                },
                "mc": {
                    "mc_mode": "sgcmc",
                    "total_steps": 40,
                    "temperature_k": 800.0,
                    "initial_temperature_k": 800.0,
                    "random_seed": 42,
                    "neighbor_cutoff": 3.0,
                    "relax_substeps": 0,
                    "print_interval": 10,
                    "chemical_potentials": {"Fe": 0.0, "Ni": 0.0},
                    "output_prefix": "../../benchmark/example_outputs/mc_FeNi/sgcmc",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "pt",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "mc",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "3D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "dataset_type": "omat_pbe",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                },
                "mc": {
                    "mc_mode": "pt",
                    "total_steps": 40,
                    "temperature_k": 800.0,
                    "initial_temperature_k": 800.0,
                    "random_seed": 42,
                    "neighbor_cutoff": 3.0,
                    "relax_substeps": 0,
                    "print_interval": 10,
                    "tempering_replicas": 3,
                    "tempering_temperatures": [400.0, 800.0, 1200.0],
                    "tempering_swap_interval": 5,
                    "output_prefix": "../../benchmark/example_outputs/mc_FeNi/pt",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "ga",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "mc",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "3D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "dataset_type": "omat_pbe",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                },
                "mc": {
                    "mc_mode": "ga",
                    "total_steps": 40,
                    "temperature_k": 800.0,
                    "initial_temperature_k": 800.0,
                    "random_seed": 42,
                    "neighbor_cutoff": 3.0,
                    "relax_substeps": 0,
                    "print_interval": 10,
                    "population_size": 6,
                    "total_generations": 5,
                    "elite_count": 1,
                    "tournament_size": 2,
                    "output_prefix": "../../benchmark/example_outputs/mc_FeNi/ga",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "kmc",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "mc",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "3D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "dataset_type": "omat_pbe",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                },
                "mc": {
                    "mc_mode": "kmc",
                    "total_steps": 40,
                    "temperature_k": 800.0,
                    "initial_temperature_k": 800.0,
                    "random_seed": 42,
                    "neighbor_cutoff": 3.0,
                    "relax_substeps": 0,
                    "print_interval": 10,
                    "kmc_mode": "exchange",
                    "attempt_frequency": 10000000000000.0,
                    "base_barrier": 0.65,
                    "bep_alpha": 0.5,
                    "output_prefix": "../../benchmark/example_outputs/mc_FeNi/kmc",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
    ],
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "mc_FeNi" / "run.py",
            stem="input",
        )
    )
