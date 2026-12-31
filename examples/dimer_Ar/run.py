"""Run this example from a writable copy of its directory."""
import json
from pathlib import Path

from canvas.cli import run_task

folder = Path(__file__).resolve().parent
request = json.loads((folder / "task.json").read_text())
request.pop("schema_version")
task = request["system"].pop("task_type")
run_task(task, base_dir=folder, **request)
