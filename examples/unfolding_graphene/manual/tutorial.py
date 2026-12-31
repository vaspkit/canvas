from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'unfolding',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 2,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omat_pbe'},
    unfolding={'unfold_supercell': [3, 3, 1],
     'ifc_supercell': [3, 3, 1],
     'auto_relax': False,
     'finite_disp': 0.01,
     'qpoint_mesh': [12, 12, 1],
     'calculate_dos': True,
     'qpath_spacing': 0.02,
     'omega_points': 500,
     'smear_width': 0.035,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
