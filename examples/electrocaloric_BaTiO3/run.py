"""Analyze the included thermal grid with the CANVAS Python API."""

import json
from pathlib import Path

from canvas import Structure, run_ferroelectricity

if __name__ == "__main__":
    request = json.loads(Path("task.json").read_text())
    system = request["system"]
    cell = Structure.from_file(system["input_structure"], backend=None)
    options = dict(request["ferroelectricity"], output_prefix=system["output_prefix"])
    result = run_ferroelectricity(cell, None, options)
    print(result["status"], result.get("reasons", result.get("delta_t")))
