"""Reproduce each short integration fixture with the public Python API."""
import json
from pathlib import Path

from canvas.core.structure import Structure
from canvas.mc import run_mc_workflow
from canvas.potentials.lennard_jones import LennardJonesPotential


def main():
    for mode in ("vcsgc", "npt", "gibbs"):
        doc = json.loads(Path(mode + ".json").read_text())
        p = doc["potential"]
        potential = LennardJonesPotential(
            epsilon=p["lj_epsilon"], sigma=p["lj_sigma"], cutoff=p["lj_cutoff"]
        )
        cell = Structure.from_file(doc["system"]["input_structure"])
        result = run_mc_workflow(cell, potential, doc["mc"])
        print(mode, result.columns, result.samples[-1])


if __name__ == "__main__":
    main()
