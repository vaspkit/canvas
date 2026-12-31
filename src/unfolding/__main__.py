"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Phonon Unfolding Standalone CLI Runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.io.config import read_input
from canvas.core.structure import read_poscar
from canvas.potentials.mlip.mace import MACEPotential
from canvas.unfolding.workflow import run_unfolding, unfolding_disabled


def main() -> None:
    handled = handle_module_cli('unfolding', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.unfolding",
        description="CANVAS Phonon Band Unfolding Standalone CLI",
    )
    parser.add_argument("-i", "--input", type=str, default="task.in", help="Input parameters file")
    parser.add_argument("-p", "--poscar", type=str, default=None, help="Structure file path")
    parser.add_argument("-m", "--model", type=str, default=None, help="Potential model path")
    parser.add_argument("-d", "--device", type=str, default=None, choices=["cpu", "cuda"], help="Compute device")
    add_json_cli_options(parser, 'unfolding')
    args = parser.parse_args()

    input_file = Path(args.input)
    raw_params = read_input(str(input_file)) if input_file.is_file() else {}
    if unfolding_disabled("unfolding", raw_params):
        return

    struct_path = args.poscar or raw_params.get("input_structure", "POSCAR")
    model_path = args.model or raw_params.get("potential_file", "mace_model.model")
    device = args.device or raw_params.get("compute_device", "cpu")

    if not Path(struct_path).is_file():
        sys.stderr.write(f"\n[Error] Structure file '{struct_path}' not found.\n")
        sys.exit(1)

    struct = read_poscar(struct_path)
    if "pbc_dimension" in raw_params:
        struct.pbc_dimension = int(raw_params["pbc_dimension"])
    potential = MACEPotential(
        model_path=model_path, device=device, dtype=raw_params.get("tensor_dtype", "float64"),
        dataset_type=raw_params.get("dataset_type"),
    )
    run_unfolding(struct, potential, raw_params, standalone=True)


if __name__ == "__main__":
    main()
