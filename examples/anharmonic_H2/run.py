"""anharmonic_H2: input calculation example.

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
 'system': {'task_type': 'anharmonic',
            'input_structure': 'initial.POSCAR',
            'lattice_dim': '0D',
            'resume_calc': False},
 'potential': {'potential_type': 'mace',
               'potential_file': '../../models/mace-mh-1.model',
               'dataset_type': 'omol',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'anharmonic': {'auto_relax': False,
                'supercell_matrix': [1, 1, 1],
                'pair_cutoff': 1.5,
                'triplet_cutoff': 1.5,
                'disp_step': 0.004,
                'asr_mode': 'none',
                'calculate_scattering': False,
                'output_prefix': '../../benchmark/example_outputs/anharmonic_H2/anharmonic'},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'anharmonic_H2' / 'run.py',
        stem='input',
    ))
