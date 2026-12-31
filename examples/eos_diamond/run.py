"""eos_diamond: input calculation example.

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
        "task_type": "eos",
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
    "eos": {
        "eos_model": "vinet",
        "strain_range": 0.1,
        "num_points": 11,
        "relax_atoms": True,
        "force_tol": 0.001,
        "max_iters": 100,
        "pressure_eval_gpa": [0.0, 5.0, 10.0, 20.0],
        "output_prefix": "../../benchmark/example_outputs/eos_diamond/eos",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "eos_diamond" / "run.py",
            stem="input",
        )
    )
