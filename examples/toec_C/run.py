"""toec_C: input calculation example.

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
 'system': {'task_type': 'toec',
            'input_structure': 'initial.POSCAR',
            'lattice_dim': '1D',
            'resume_calc': False},
 'potential': {'potential_type': 'mace',
               'potential_file': '../../models/mace-mh-1.model',
               'dataset_type': 'omat_pbe',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'toec': {'periodic_axis': 'x',
          'toec_method': 'energy',
          'strain_range': 0.012,
          'num_points': 8,
          'relax_atoms': False,
          'auto_relax': False,
          'output_prefix': '../../benchmark/example_outputs/toec_C/toec'},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'toec_C' / 'run.py',
        stem='input',
    ))
