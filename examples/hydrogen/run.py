"""Run the supplied hydrogen example with the installed CANVAS package."""
import json
from pathlib import Path

from canvas.hydrogen import run_hydrogen


if __name__ == "__main__":
    task = json.loads(Path(__file__).with_name("task.json").read_text())
    print(json.dumps(run_hydrogen(task["hydrogen"]), indent=2))
