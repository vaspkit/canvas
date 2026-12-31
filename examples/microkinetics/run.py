"""Run the bundled table from Python."""
import json
from pathlib import Path

from canvas.microkinetics import run_microkinetics


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("task.json").read_text())
    print(run_microkinetics(data["microkinetics"]))
