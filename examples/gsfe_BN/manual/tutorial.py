from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'gsfe',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 3,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omat_pbe'},
    gsfe={'grid_mesh': [9, 9],
     'normal_axis': 'z',
     'relax_mode': 'relax_z',
     'force_tol': 0.0001,
     'max_iters': 100,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
