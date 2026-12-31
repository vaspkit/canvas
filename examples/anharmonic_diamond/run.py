"""anharmonic_diamond: input calculation example.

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
        "task_type": "anharmonic",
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
    "anharmonic": {
        "supercell_matrix": [2, 2, 2],
        "pair_cutoff": 2.0,
        "disp_step": 0.01,
        "sparse_threshold": 1e-06,
        "asr_mode": "iterative",
        "asr_iters": 15,
        "asr_tol": 1e-06,
        "calculate_scattering": True,
        "ifc2_supercell": [2, 2, 2],
        "ifc2_disp": 0.01,
        "qpoint_mesh": [6, 6, 6],
        "temperatures": [300.0, 600.0, 1000.0],
        "reference_temperature": 300.0,
        "smearing_width": 0.15,
        "freq_cutoff_thz": 0.1,
        "output_prefix": "../../benchmark/example_outputs/anharmonic_diamond/calculation",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "anharmonic_diamond" / "run.py",
            stem="input",
        )
    )
