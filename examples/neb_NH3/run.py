"""neb_NH3: input calculation example.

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
            "id": "initial_relax",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "relax",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "0D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                    "dataset_type": "omol",
                },
                "relax": {
                    "relax_mode": "positions",
                    "force_tol": 0.01,
                    "relax_steps": 150,
                    "output_prefix": "../../benchmark/example_outputs/neb_NH3/initial_relax",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "final_relax",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "relax",
                    "input_structure": "final.POSCAR",
                    "lattice_dim": "0D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                    "dataset_type": "omol",
                },
                "relax": {
                    "relax_mode": "positions",
                    "force_tol": 0.01,
                    "relax_steps": 150,
                    "output_prefix": "../../benchmark/example_outputs/neb_NH3/final_relax",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "neb",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "neb",
                    "input_structure": "initial.POSCAR",
                    "lattice_dim": "0D",
                    "resume_calc": False,
                },
                "potential": {
                    "potential_type": "mace",
                    "potential_file": "../../models/mace_model.model",
                    "compute_device": "cpu",
                    "tensor_dtype": "float64",
                    "dataset_type": "omol",
                },
                "neb": {
                    "final_structure": "final.POSCAR",
                    "image_count": 5,
                    "climb_image": True,
                    "spring_constant": 3.0,
                    "interp_method": "idpp",
                    "force_tol": 0.02,
                    "max_iters": 250,
                    "optimizer_type": "fire",
                    "print_interval": 5,
                    "use_mic": False,
                    "output_prefix": "../../benchmark/example_outputs/neb_NH3/neb",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
            "structure_from": "initial_relax",
            "final_from": "final_relax",
        },
    ],
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "neb_NH3" / "run.py",
            stem="input",
        )
    )
