"""Run this input with the CANVAS Python API from the example directory."""

import json
from pathlib import Path

from canvas import Structure, run_ferroelectricity
from canvas.potentials import get_potential


def main():
    """Use the same physical parameters as task.in and task.json."""
    deck = json.loads(Path("task.json").read_text())
    system, model = deck["system"], deck["potential"]
    structure = Structure.from_file(
        system["input_structure"], backend=None,
        pbc_dimension=int(system["lattice_dim"][0]),
    )
    potential = get_potential(
        model["potential_type"], model_path=model["potential_file"],
        device=model["compute_device"], dtype=model["tensor_dtype"],
        dataset_type=model["dataset_type"],
    )
    controls = dict(deck[system["task_type"]], output_prefix=system["output_prefix"])
    result = run_ferroelectricity(structure, potential, controls)
    print(result.get("temperatures", result["diagnostics"]))


if __name__ == "__main__":
    main()
