"""Run the single-update ZnO example with the public CANVAS Python API."""

import json
from pathlib import Path

from canvas import TrainEngine


def main():
    """Use the same train/validation labels and checkpoint as task.in."""
    root = Path(__file__).resolve().parent
    deck = json.loads((root / "task.json").read_text())
    options = {**deck["potential"], **deck["train"], **deck["execution"]}
    for key in ("potential_path", "train_file", "valid_file", "output_dir"):
        options[key] = str(root / options[key])
    result = TrainEngine(options).run()
    print("Selected epoch", result.metadata["best_epoch"])
    print("Validation RMSE (C/m2)", result.metrics["e0_rmse"])


if __name__ == "__main__":
    main()
