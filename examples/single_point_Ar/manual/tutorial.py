from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'single_point',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': '../initial.POSCAR', 'output_prefix': 'run'},
    potential={'potential_type': 'lj',
     'lj_epsilon': 0.01032,
     'lj_sigma': 3.405,
     'lj_cutoff': 5.5},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
)
print(result["status"])
