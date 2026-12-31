"""Run the same Ar phonon calculation as task.in or task.json."""

import json
from pathlib import Path

from canvas.cli import run_task

if __name__ == "__main__":
    deck = json.loads(Path("task.json").read_text())
    deck.pop("schema_version")
    task = deck["system"].pop("task_type")
    receipt = run_task(task, **deck)
    if receipt["status"] != "succeeded":
        raise RuntimeError(receipt)
