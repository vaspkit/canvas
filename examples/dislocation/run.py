"""Run the supplied dislocation example with the installed CANVAS package."""
import json
from pathlib import Path

from canvas.dislocation import run_dislocation


if __name__ == "__main__":
    task = json.loads(Path(__file__).with_name("task.json").read_text())
    print(json.dumps(run_dislocation(task["dislocation"]), indent=2))
