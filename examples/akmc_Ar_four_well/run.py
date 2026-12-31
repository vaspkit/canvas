"""Run the example with the shared Python task API."""

import json
from pathlib import Path

from canvas.cli import run_task


def main():
    folder = Path(__file__).resolve().parent
    request = json.loads((folder / "task.json").read_text())
    request.pop("schema_version")
    task = request["system"].pop("task_type")
    return run_task(task, base_dir=folder, **request)


if __name__ == "__main__":
    main()
