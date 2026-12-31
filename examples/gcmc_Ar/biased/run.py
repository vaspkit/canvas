"""Run from a fresh copy of this example folder."""
import json
from pathlib import Path

from canvas.cli import run_task

here = Path(__file__).resolve().parent
data = json.loads((here / "task.json").read_text())
data.pop("schema_version")
task = data["system"].pop("task_type")
run_task(task, base_dir=here, **data)
