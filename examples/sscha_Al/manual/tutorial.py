from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'sscha',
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
    sscha={'supercell_matrix': [2, 2, 2],
     'temperature_k': 300.0,
     'num_samples': 32,
     'max_iters': 5,
     'seed': 42,
     'extract_fc3': False,
     'calculate_scattering': False,
     'relax_positions': False,
     'output_prefix': 'sscha'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
