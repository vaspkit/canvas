"""qha_Al: input calculation example.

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
        "task_type": "qha",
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
    "qha": {
        "eos_model": "bm3",
        "strain_range": 0.07,
        "num_volumes": 9,
        "relax_atoms": True,
        "force_tol": 0.001,
        "finite_disp": 0.01,
        "supercell_matrix": [4, 4, 4],
        "qpoint_mesh": [16, 16, 16],
        "temp_min": 0.0,
        "temp_max": 800.0,
        "temp_step": 10.0,
        "output_prefix": "../../benchmark/example_outputs/qha_Al/qha",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "qha_Al" / "run.py",
            stem="input",
        )
    )
