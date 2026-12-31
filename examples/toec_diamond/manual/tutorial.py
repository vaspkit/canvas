from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'toec',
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
    toec={'lattice_dim': '3d',
     'toec_method': 'stress',
     'strain_range': 0.02,
     'num_points': 7,
     'relax_atoms': True,
     'auto_relax': True,
     'force_tol': 0.0001,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
