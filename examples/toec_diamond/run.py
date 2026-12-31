"""toec_diamond: input calculation example.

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
        "task_type": "toec",
        "input_structure": "initial.POSCAR",
        "lattice_dim": "3D",
        "resume_calc": False,
    },
    "potential": {
        "potential_type": "mace",
        "potential_file": "../../models/mace_model.model",
        "compute_device": "cpu",
        "tensor_dtype": "float64",
        "dataset_type": "omat_pbe",
    },
    "toec": {
        "toec_method": "stress",
        "strain_range": 0.02,
        "num_points": 7,
        "relax_atoms": True,
        "auto_relax": True,
        "force_tol": 0.0001,
        "output_prefix": "../../benchmark/example_outputs/toec_diamond/calculation",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "toec_diamond" / "run.py",
            stem="input",
        )
    )
