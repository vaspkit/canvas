"""Execute this example in its own directory with the CANVAS Python API."""

import json
from pathlib import Path

from canvas.cli import run_task

if __name__ == "__main__":
    request = json.loads(Path("task.json").read_text())
    request.pop("schema_version")
    task = request["system"].pop("task_type")
    run_task(task, **request, result_data="full", result_file="result.json")
