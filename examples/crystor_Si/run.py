"""crystor_Si: input calculation example.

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
    "schema_version": "1.0",
    "system": {
        "task_type": "crystor",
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
    "crystor": {
        "target_formula": "Si",
        "formula_units": "8",
        "symmetry_groups": "227",
        "target_phases": 1,
        "max_trials": 5,
        "random_seed": 42,
        "relax_atoms": True,
        "relax_cell": True,
        "relax_method": "fire_lbfgs",
        "relax_steps": 200,
        "output_directory": "../../benchmark/example_outputs/crystor_Si/structures",
        "output_prefix": "../../benchmark/example_outputs/crystor_Si/crystor",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "crystor_Si" / "run.py",
            stem="input",
        )
    )
