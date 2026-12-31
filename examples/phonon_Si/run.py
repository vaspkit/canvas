"""phonon_Si: input calculation example.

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
            "id": "relax",
            "config": {
                "schema_version": "1.0",
                "system": {
                    "task_type": "relax",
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
                "relax": {
                    "relax_mode": "both",
                    "force_tol": 0.0001,
                    "stress_tol": 0.01,
                    "relax_steps": 150,
                    "output_prefix": "../../benchmark/example_outputs/phonon_Si/relax",
                },
                "execution": {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            },
        },
        {
            "id": "phonon",
            "structure_from": "relax",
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
                    "supercell_matrix": [3, 3, 3],
                    "finite_disp": 0.01,
                    "asr_type": "simple",
                    "qpoint_mesh": [16, 16, 16],
                    "smearing_method": "tetrahedron",
                    "auto_relax": False,
                    "hermitian_tol": 0.05,
                    "qpath_spacing": 0.02,
                    "calculate_velocity": False,
                    "output_prefix": "../../benchmark/example_outputs/phonon_Si/phonon",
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
            EXAMPLES_ROOT / "phonon_Si" / "run.py",
            stem="input",
        )
    )
