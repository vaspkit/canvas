"""unfolding_graphene: input calculation example.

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
        "task_type": "unfolding",
        "input_structure": "initial.POSCAR",
        "lattice_dim": "2D",
        "resume_calc": False,
    },
    "potential": {
        "potential_type": "mace",
        "potential_file": "../../models/mace-mh-1.model",
        "compute_device": "cpu",
        "tensor_dtype": "float64",
        "dataset_type": "omat_pbe",
    },
    "unfolding": {
        "unfold_supercell": [3, 3, 1],
        "ifc_supercell": [3, 3, 1],
        "auto_relax": True,
        "relax_mode": "full",
        "force_tol": 1e-6,
        "asr_type": "stress_free",
        "displacement_symmetry": True,
        "unfold_localization": True,
        "finite_disp": 0.01,
        "qpoint_mesh": [12, 12, 1],
        "calculate_dos": True,
        "qpath_spacing": 0.02,
        "omega_points": 2001,
        "dos_method": "tetrahedron",
        "smear_width": 0.035,
        "output_prefix": "../../benchmark/example_outputs/unfolding_graphene/calculation",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "unfolding_graphene" / "run.py",
            stem="input",
        )
    )
