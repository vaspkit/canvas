"""unfolding_Al: input calculation example.

The CONFIG dictionary is the Python API parameter template. It is equivalent
to the accompanying task.in and JSON deck. Use --check before launching;
use --compare to execute all three formats in isolated directories.
"""

from __future__ import annotations

from pathlib import Path
import sys

EXAMPLES_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / '_common.py').is_file()
)
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _common import main


CONFIG = {'schema_version': '1.0',
 'system': {'task_type': 'unfolding',
            'input_structure': 'initial.POSCAR',
            'lattice_dim': '3D',
            'resume_calc': False},
 'potential': {'potential_type': 'mace',
               'potential_file': '../../models/mace-mh-1.model',
               'dataset_type': 'omat_pbe',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'unfolding': {'unfold_supercell': [2, 1, 1],
               'ifc_supercell': [2, 2, 2],
               'auto_relax': False,
               'finite_disp': 0.004,
               'calculate_dos': False,
               'qpath_spacing': 0.08,
               'omega_points': 140,
               'smear_width': 0.08,
               'output_prefix': '../../benchmark/example_outputs/unfolding_Al/unfolding',
               'auto_kpath': False,
               'qpath_segments': [['GAMMA',
                                   [0.0, 0.0, 0.0],
                                   'X',
                                   [0.5, 0.0, 0.5],
                                   13],
                                  ['X', [0.5, 0.0, 0.5], 'W', [0.5, 0.25, 0.75], 7],
                                  ['W',
                                   [0.5, 0.25, 0.75],
                                   'K',
                                   [0.375, 0.375, 0.75],
                                   5],
                                  ['K',
                                   [0.375, 0.375, 0.75],
                                   'GAMMA',
                                   [0.0, 0.0, 0.0],
                                   13],
                                  ['GAMMA',
                                   [0.0, 0.0, 0.0],
                                   'L',
                                   [0.5, 0.5, 0.5],
                                   11]]},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'unfolding_Al' / 'run.py',
        stem='input',
    ))
