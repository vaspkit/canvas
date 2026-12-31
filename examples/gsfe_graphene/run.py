"""gsfe_graphene: input calculation example.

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
 'system': {'task_type': 'gsfe',
            'input_structure': 'initial.POSCAR',
            'lattice_dim': '2D',
            'resume_calc': False},
 'potential': {'potential_type': 'mace',
               'potential_file': '../../models/mace-mh-1.model',
               'dataset_type': 'omat_pbe',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'gsfe': {'grid_mesh': [3, 3],
          'normal_axis': 'z',
          'relax_mode': 'rigid',
          'calibrate_aa': False,
          'calc_shear_stress': False,
          'fft_interpolate': False,
          'export_ground_state': False,
          'calc_corrugation': False,
          'output_prefix': '../../benchmark/example_outputs/gsfe_graphene/gsfe'},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'gsfe_graphene' / 'run.py',
        stem='input',
    ))
