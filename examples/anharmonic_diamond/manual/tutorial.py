from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'anharmonic',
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
    anharmonic={'supercell_matrix': [2, 2, 2],
     'pair_cutoff': 2.0,
     'disp_step': 0.01,
     'sparse_threshold': 1e-06,
     'asr_mode': 'iterative',
     'asr_iters': 15,
     'asr_tol': 1e-06,
     'calculate_scattering': True,
     'ifc2_supercell': [2, 2, 2],
     'ifc2_disp': 0.01,
     'qpoint_mesh': [6, 6, 6],
     'temperatures': [300.0, 600.0, 1000.0],
     'reference_temperature': 300.0,
     'smearing_width': 0.15,
     'freq_cutoff_thz': 0.1,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
