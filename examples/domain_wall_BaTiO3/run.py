"""Evaluate a zero-field domain wall with the public CANVAS API."""

import json
from pathlib import Path
import sys

from canvas import Structure, run_ferroelectricity
from canvas.potentials.factory import build_potential


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "task.json")
    request = json.loads(path.read_text())
    system = request["system"]
    bulk = Structure.from_file(system["input_structure"], backend=None)
    model = build_potential(request["potential"])
    params = dict(request["ferroelectricity"], output_prefix=system["output_prefix"])
    result = run_ferroelectricity(bulk, model, params)
    print(result["status"])
    for row in result["cases"]:
        print(row["centers_a"], row.get("mean_mj_m2"))
