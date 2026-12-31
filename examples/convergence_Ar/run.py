"""Execute the convergence example from this directory."""

import json
from pathlib import Path

from canvas.cli import run_task

config = json.loads(Path("task.json").read_text())
config.pop("schema_version")
task = config["system"].pop("task_type")
result = run_task(task, **config)
if result["status"] != "succeeded":
    raise RuntimeError(result)
