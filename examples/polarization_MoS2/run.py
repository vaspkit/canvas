"""Run the same fixed geometry and MACE-Field settings as task.json."""

import json
from pathlib import Path

from canvas import run_polarization, Structure
from canvas.potentials import get_potential

CONFIG = json.loads(Path(__file__).with_name("task.json").read_text())


def main():
    """Launch from this example directory."""
    system = CONFIG["system"]
    model = CONFIG["potential"]
    struct = Structure.from_file(
        system["input_structure"],
        backend=None,
        pbc_dimension=int(system["lattice_dim"][0]),
    )
    pot = get_potential(
        model["potential_type"],
        model_path=model["potential_file"],
        dataset_type=model["dataset_type"],
        dtype=model["tensor_dtype"],
    )
    params = dict(CONFIG["polarization"], output_prefix=system["output_prefix"])
    result = run_polarization(struct, pot, params)
    print(result["delta_p_pc_m"], "pC/m")


if __name__ == "__main__":
    main()
