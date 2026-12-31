from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'crystor',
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
    crystor={'target_formula': 'Si',
     'lattice_dim': '3D',
     'formula_units': '8',
     'symmetry_groups': '227',
     'target_phases': 1,
     'max_trials': 5,
     'random_seed': 42,
     'relax_atoms': True,
     'relax_cell': True,
     'relax_method': 'fire_lbfgs',
     'relax_steps': 200,
     'output_directory': 'results',
     'output_prefix': 'crystor'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
