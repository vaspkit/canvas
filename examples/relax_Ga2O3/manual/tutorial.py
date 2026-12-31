from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'relax',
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
    relax={'relax_mode': 'both',
     'relax_axes': 'xyz',
     'force_tol': 0.001,
     'stress_tol': 0.01,
     'relax_steps': 200,
     'relax_method': 'fire_lbfgs',
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
