from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'coexistence',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': '../initial.POSCAR', 'pbc_dimension': 3},
    potential={'potential_type': 'lj',
     'lj_epsilon': 0.01032,
     'lj_sigma': 3.405,
     'lj_cutoff': 8.5125},
    coexistence={'temperature_grid_k': [65, 90],
     'melting_prepare_temperature_k': 500,
     'timestep_fs': 8.0,
     'taut_fs': 800.0,
     'taup_fs': 1800.0,
     'solid_equil_steps': 350,
     'melt_steps': 650,
     'cool_steps': 120,
     'settle_steps': 100,
     'production_steps': 1000,
     'trajectory_interval': 20,
     'site_cutoff': 4.8,
     'fit_window_ps': [1.6, 8.0],
     'replicas': 3,
     'output_directory': 'results'},
    execution={'cpu_threads': 1},
)
print(result["status"])
