from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'qha',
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
    qha={'eos_model': 'bm3',
     'strain_range': 0.07,
     'num_volumes': 9,
     'relax_atoms': True,
     'force_tol': 0.001,
     'finite_disp': 0.01,
     'supercell_matrix': [4, 4, 4],
     'qpoint_mesh': [16, 16, 16],
     'temp_min': 0.0,
     'temp_max': 800.0,
     'temp_step': 10.0,
     'output_prefix': 'qha'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
