"""Run the same graph as the JSON and INI versions."""

import json
from pathlib import Path

from canvas.cli import run_task


if __name__ == "__main__":
    spec = json.loads(Path("task.json").read_text())
    spec.pop("workflow_version")
    run_task("workflow", result_file="receipt.json", **spec)
