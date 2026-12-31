from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'md',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 3,
     'resume_calc': False},
    potential={'potential_type': 'lj',
     'lj_epsilon': 0.01032,
     'lj_sigma': 3.405,
     'lj_cutoff': 5.5},
    md={'ensemble_type': 'nve',
     'total_steps': 200,
     'timestep_fs': 1.0,
     'temperature_k': 30.0,
     'random_seed': 7,
     'print_interval': 50,
     'traj_interval': 5,
     'output_prefix': 'calculation',
     'auto_plot': True},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
