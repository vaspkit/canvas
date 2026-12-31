"""eos_Al: input calculation example.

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
 'system': {'task_type': 'eos',
            'input_structure': 'initial.POSCAR',
            'lattice_dim': '3D',
            'resume_calc': False},
 'potential': {'potential_type': 'mace',
               'potential_file': '../../models/mace-mh-1.model',
               'dataset_type': 'omat_pbe',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'eos': {'eos_model': 'bm3',
         'strain_range': 0.045,
         'num_points': 9,
         'relax_atoms': False,
         'pressure_eval_gpa': [0.0, 2.0],
         'output_prefix': '../../benchmark/example_outputs/eos_Al/eos'},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'eos_Al' / 'run.py',
        stem='input',
    ))
