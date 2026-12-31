"""Read the local archive through the validation API."""

import json
from pathlib import Path

from canvas.core.structure import read_extxyz
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.validation import run_validation

request = json.loads(Path("task.json").read_text())
pot = request["potential"]
result = run_validation(
    read_extxyz(request["system"]["input_structure"]),
    LennardJonesPotential(pot["lj_epsilon"], pot["lj_sigma"], pot["lj_cutoff"]),
    request["validation"],
)
print(result["automation"]["properties"]["activation_energy"]["mean"])
