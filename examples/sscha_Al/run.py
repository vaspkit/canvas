"""sscha_Al: input calculation example.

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
        "task_type": "sscha",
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
    "sscha": {
        "supercell_matrix": [2, 2, 2],
        "temperature_k": 300.0,
        "num_samples": 32,
        "max_iters": 5,
        "seed": 42,
        "extract_fc3": False,
        "calculate_scattering": False,
        "relax_positions": False,
        "output_prefix": "../../benchmark/example_outputs/sscha_Al/sscha",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "sscha_Al" / "run.py",
            stem="input",
        )
    )
