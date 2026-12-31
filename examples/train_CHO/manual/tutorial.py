import json
from pathlib import Path

from canvas.cli import run_task

with open('task.json', encoding="utf-8") as stream:
    document = json.load(stream)

result = run_task(
    'train',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    potential={'potential_type': 'mace',
     'compute_device': 'cpu',
     'tensor_dtype': 'float32',
     'potential_path': None},
    train=document['train'],
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
