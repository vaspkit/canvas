from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'eos',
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
    eos={'eos_model': 'vinet',
     'strain_range': 0.1,
     'num_points': 11,
     'relax_atoms': True,
     'force_tol': 0.001,
     'max_iters': 100,
     'pressure_eval_gpa': [0.0, 5.0, 10.0, 20.0],
     'output_prefix': 'eos'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
