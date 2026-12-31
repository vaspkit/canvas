"""Run this example from its own directory with the public CANVAS API."""

import json
from pathlib import Path

from canvas import Structure, run_ferroelectricity
from canvas.potentials import get_potential


def main():
    """Read exactly the same input structure, model head and controls as the CLI."""
    deck = json.loads(Path("task.json").read_text())
    system, model = deck["system"], deck["potential"]
    structure = Structure.from_file(
        system["input_structure"],
        backend=None,
        pbc_dimension=int(system["lattice_dim"][0]),
    )
    potential = get_potential(
        model["potential_type"],
        model_path=model["potential_file"],
        dataset_type=model["dataset_type"],
        dtype=model["tensor_dtype"],
    )
    controls = dict(deck["ferroelectricity"], output_prefix=system["output_prefix"])
    result = run_ferroelectricity(structure, potential, controls)
    for state in result["states"]:
        print("Field (V/Å)", state["field_v_a"])
        if result["fe_mode"] == "sliding":
            print(
                "Forward / reverse (meV/cell)",
                state["forward_mev_cell"],
                state["reverse_mev_cell"],
            )
        else:
            print("Polarization", state["polarization"], result["polarization_unit"])


if __name__ == "__main__":
    main()
