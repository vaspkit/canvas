"""Run the archived input from this directory without a force calculation."""

import json
from pathlib import Path

from canvas.cli import run_task


if __name__ == "__main__":
    request = json.loads(Path("task.json").read_text(encoding="utf-8"))
    name = request.pop("analysis")
    request.pop("md_analysis_version")
    run_task(f"md.{name}", result_file="receipt.json", **request)
