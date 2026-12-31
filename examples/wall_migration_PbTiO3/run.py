"""Run the neutral PbTiO3 twin pair with the public CANVAS Python API."""

import json
from pathlib import Path

from canvas import Structure, run_ferroelectricity
from canvas.potentials.factory import build_potential


if __name__ == "__main__":
    deck = json.loads(Path("task.json").read_text())
    system = deck["system"]
    bulk = Structure.from_file(system["input_structure"], backend=None)
    model = build_potential(deck["potential"])
    options = dict(
        deck["ferroelectricity"],
        output_prefix=system["output_prefix"],
        resume_calc=system.get("resume_calc", False),
    )
    result = run_ferroelectricity(bulk, model, options)
    print(result["status"])
    for tag, data in result["stability"]["states"].items():
        print(tag, data["minimum_frequency_thz"], "THz")
    for direction in ("forward", "reverse"):
        print(direction, result["migration"][direction + "_mj_m2"], "mJ/m^2")
