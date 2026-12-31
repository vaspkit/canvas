"""Generate a shared reference frame and fourteen perturbations."""

import json
from pathlib import Path

from canvas.core.structure import read_extxyz
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.validation import run_validation

request = json.loads(Path("task.json").read_text())
potential = request["potential"]
result = run_validation(
    read_extxyz(request["system"]["input_structure"]),
    LennardJonesPotential(
        potential["lj_epsilon"], potential["lj_sigma"], potential["lj_cutoff"]
    ),
    dict(request["validation"], **potential),
)
print(result["automation"]["status"])
