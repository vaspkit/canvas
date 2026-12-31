"""Run the supplied cluster_expansion example with the installed CANVAS package."""
import json
from pathlib import Path

from canvas.cluster_expansion import run_cluster_expansion


if __name__ == "__main__":
    task = json.loads(Path(__file__).with_name("task.json").read_text())
    print(json.dumps(run_cluster_expansion(task["cluster_expansion"]), indent=2))
