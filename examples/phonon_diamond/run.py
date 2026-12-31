"""phonon_diamond: input calculation example.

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
            "id": "fd",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "phonon",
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
                "phonon": {
                    "phonon_method": "fd",
                    "supercell_matrix": [2, 2, 2],
                    "qpoint_mesh": [8, 8, 8],
                    "auto_relax": False,
                    "finite_disp": 0.01,
                    "calculate_velocity": False,
                    "hermitian_tol": 0.05,
                    "output_prefix": "../../benchmark/example_outputs/phonon_diamond/fd",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "tdep_stochastic",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "phonon",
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
                "phonon": {
                    "phonon_method": "tdep",
                    "tdep_mode": "stochastic",
                    "temperature_k": 300.0,
                    "tdep_samples": 40,
                    "tdep_md_steps": 400,
                    "tdep_equilibration_steps": 100,
                    "tdep_stride": 5,
                    "tdep_timestep_fs": 0.5,
                    "tdep_random_seed": 42,
                    "tdep_ridge_alpha": 0.0001,
                    "supercell_matrix": [2, 2, 2],
                    "qpoint_mesh": [8, 8, 8],
                    "auto_relax": False,
                    "finite_disp": 0.01,
                    "calculate_velocity": False,
                    "hermitian_tol": 0.05,
                    "output_prefix": "../../benchmark/example_outputs/phonon_diamond/tdep_stochastic",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "tdep_md",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "phonon",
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
                "phonon": {
                    "phonon_method": "tdep",
                    "tdep_mode": "md",
                    "temperature_k": 300.0,
                    "tdep_samples": 40,
                    "tdep_md_steps": 400,
                    "tdep_equilibration_steps": 100,
                    "tdep_stride": 5,
                    "tdep_timestep_fs": 0.5,
                    "tdep_random_seed": 42,
                    "tdep_ridge_alpha": 0.0001,
                    "supercell_matrix": [2, 2, 2],
                    "qpoint_mesh": [8, 8, 8],
                    "auto_relax": False,
                    "finite_disp": 0.01,
                    "calculate_velocity": False,
                    "hermitian_tol": 0.05,
                    "output_prefix": "../../benchmark/example_outputs/phonon_diamond/tdep_md",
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
            EXAMPLES_ROOT / "phonon_diamond" / "run.py",
            stem="input",
        )
    )
