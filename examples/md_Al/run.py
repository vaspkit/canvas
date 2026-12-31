"""md_Al: input calculation example.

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
            "id": "nvt_bussi",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "md",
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
                "md": {
                    "ensemble_type": "nvt_bussi",
                    "cell_mode": "isotropic",
                    "total_steps": 200,
                    "timestep_fs": 0.5,
                    "temperature_k": 300.0,
                    "pressure_gpa": 0.0,
                    "random_seed": 42,
                    "print_interval": 50,
                    "traj_interval": 5,
                    "auto_plot": True,
                    "output_prefix": "../../benchmark/example_outputs/md_Al/nvt_bussi",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "nvt_nhc",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "md",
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
                "md": {
                    "ensemble_type": "nvt_nhc",
                    "cell_mode": "isotropic",
                    "total_steps": 200,
                    "timestep_fs": 0.5,
                    "temperature_k": 300.0,
                    "pressure_gpa": 0.0,
                    "random_seed": 42,
                    "print_interval": 50,
                    "traj_interval": 5,
                    "auto_plot": True,
                    "output_prefix": "../../benchmark/example_outputs/md_Al/nvt_nhc",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "nvt_langevin",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "md",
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
                "md": {
                    "ensemble_type": "nvt_langevin",
                    "cell_mode": "isotropic",
                    "total_steps": 200,
                    "timestep_fs": 0.5,
                    "temperature_k": 300.0,
                    "pressure_gpa": 0.0,
                    "random_seed": 42,
                    "print_interval": 50,
                    "traj_interval": 5,
                    "auto_plot": True,
                    "output_prefix": "../../benchmark/example_outputs/md_Al/nvt_langevin",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "npt_isotropic",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "md",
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
                "md": {
                    "ensemble_type": "npt_mtk",
                    "cell_mode": "isotropic",
                    "total_steps": 200,
                    "timestep_fs": 0.5,
                    "temperature_k": 300.0,
                    "pressure_gpa": 0.0,
                    "random_seed": 42,
                    "print_interval": 50,
                    "traj_interval": 5,
                    "auto_plot": True,
                    "output_prefix": "../../benchmark/example_outputs/md_Al/npt_isotropic",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "npt_anisotropic",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "md",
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
                "md": {
                    "ensemble_type": "npt_mtk",
                    "cell_mode": "anisotropic",
                    "total_steps": 200,
                    "timestep_fs": 0.5,
                    "temperature_k": 300.0,
                    "pressure_gpa": 0.0,
                    "random_seed": 42,
                    "print_interval": 50,
                    "traj_interval": 5,
                    "auto_plot": True,
                    "output_prefix": "../../benchmark/example_outputs/md_Al/npt_anisotropic",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "nph_flexible",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "md",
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
                "md": {
                    "ensemble_type": "nph_pr",
                    "cell_mode": "flexible",
                    "total_steps": 200,
                    "timestep_fs": 0.5,
                    "temperature_k": 300.0,
                    "pressure_gpa": 0.0,
                    "random_seed": 42,
                    "print_interval": 50,
                    "traj_interval": 5,
                    "auto_plot": True,
                    "output_prefix": "../../benchmark/example_outputs/md_Al/nph_flexible",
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
            EXAMPLES_ROOT / "md_Al" / "run.py",
            stem="input",
        )
    )
