"""Run the transfer example with the public CANVAS training API."""

import json
from pathlib import Path

from canvas import TrainEngine


def main():
    """Resolve both direct and nested input paths from this directory."""
    base = Path(__file__).resolve().parent
    request = json.loads((base / "task.json").read_text())
    options = {**request["potential"], **request["train"], **request["execution"]}
    for key in tuple(options):
        if key.endswith("_file") or key in ("output_dir", "potential_path"):
            options[key] = str(base / options[key])
    for head in options["additional_heads"].values():
        for name, filename in head.items():
            head[name] = str(base / filename)
    result = TrainEngine(options).run()
    print("Selected epoch", result.metadata["best_epoch"])
    print("Validation RMSE and MAE", result.metrics)


if __name__ == "__main__":
    main()
