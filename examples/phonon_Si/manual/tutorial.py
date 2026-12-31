from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'phonon',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 3,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'dataset_type': 'omat_pbe',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64'},
    phonon={'supercell_matrix': [3, 3, 3],
     'finite_disp': 0.01,
     'asr_type': 'simple',
     'qpoint_mesh': [16, 16, 16],
     'smearing_method': 'tetrahedron',
     'auto_relax': False,
     'hermitian_tol': 0.05,
     'qpath_spacing': 0.02,
     'calculate_velocity': False,
     'output_prefix': 'phonon'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
