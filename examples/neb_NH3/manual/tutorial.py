from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'neb',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 0,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omol'},
    neb={'final_structure': 'final.POSCAR',
     'image_count': 5,
     'climb_image': True,
     'spring_constant': 3.0,
     'interp_method': 'idpp',
     'force_tol': 0.02,
     'max_iters': 250,
     'optimizer_type': 'fire',
     'print_interval': 5,
     'use_mic': False,
     'output_prefix': 'neb'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
