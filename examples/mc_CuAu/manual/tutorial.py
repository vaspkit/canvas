from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'mc',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 3,
     'resume_calc': False,
     'traj_interval': 100},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omat_pbe'},
    mc={'mc_mode': 'sa',
     'total_steps': 120,
     'cooling_schedule': 'exponential',
     'initial_temperature_k': 1200.0,
     'temperature_k': 100.0,
     'random_seed': 42,
     'relax_substeps': 0,
     'neighbor_cutoff': 3.2,
     'print_interval': 30,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
