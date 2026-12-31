from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'tensile',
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
    tensile={'lattice_dim': '3d',
     'deformation_mode': 'z',
     'max_strain': 0.4,
     'strain_step': 0.01,
     'relax_transverse': True,
     'force_tol': 0.0001,
     'max_iters': 200,
     'noise_amplitude': 0.0,
     'random_seed': 42,
     'output_prefix': 'calculation',
     'effective_modulus': 80.0,
     'max_trans_cycles': 80},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
