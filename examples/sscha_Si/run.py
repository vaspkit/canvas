"""sscha_Si: input calculation example.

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
 'system': {'task_type': 'sscha',
            'input_structure': 'initial.POSCAR',
            'lattice_dim': '3D',
            'resume_calc': False},
 'potential': {'potential_type': 'mace',
               'potential_file': '../../models/mace-mh-1.model',
               'dataset_type': 'omat_pbe',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'sscha': {'supercell_matrix': [1, 1, 1],
           'auto_relax': False,
           'temperature_k': 100.0,
           'init_disp_delta': 0.004,
           'seed': 42,
           'num_samples': 10,
           'max_iters': 1,
           'freq_conv_tol': 0.1,
           'relax_positions': False,
           'extract_fc3': False,
           'calculate_scattering': False,
           'output_prefix': '../../benchmark/example_outputs/sscha_Si/sscha'},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'sscha_Si' / 'run.py',
        stem='input',
    ))
