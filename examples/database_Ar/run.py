"""Query an archived scalar without evaluating a force model."""

import json
from pathlib import Path

from canvas.cli import run_task


if __name__ == "__main__":
    data = json.loads(Path("task.json").read_text())
    run_task("database", database=data["database"])
