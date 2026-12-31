"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Third-Order Elastic Constants (TOEC) Standalone CLI Runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.io.config import read_input
from canvas.core.structure import read_poscar
from canvas.potentials.mlip.mace import MACEPotential
from canvas.toec.engine import TOECEngine
from canvas.toec.schema import resolve_toec_params


def main() -> None:
    """Standalone CLI entry point: python -m canvas.toec"""
    handled = handle_module_cli('toec', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.toec",
        description="CANVAS Third-Order Elastic Constants (TOEC) Non-Linear Mechanics Engine",
    )
    parser.add_argument("-i", "--input", type=str, default="task.in", help="Input manifest configuration path")
    parser.add_argument("-p", "--poscar", type=str, default=None, help="Structure file path override (POSCAR)")
    parser.add_argument("-m", "--model", type=str, default=None, help="Potential model path override")
    parser.add_argument("-d", "--device", type=str, default=None, choices=["cpu", "cuda"], help="Compute device")
    add_json_cli_options(parser, 'toec')
    args = parser.parse_args()

    input_file = Path(args.input)
    raw_params = read_input(str(input_file)) if input_file.is_file() else {}

    struct_path = args.poscar or raw_params.get("input_structure", "POSCAR")
    model_path = args.model or raw_params.get("potential_file", "mace_model.model")
    device = args.device or raw_params.get("compute_device", "cpu")

    if not Path(struct_path).is_file():
        sys.stderr.write(f"\n[Error] Structure file '{struct_path}' not found.\n")
        sys.exit(1)

    struct = read_poscar(struct_path)
    potential = MACEPotential(model_path=model_path, device=device, dtype="float64")
    toec_params = resolve_toec_params(raw_params)

    engine = TOECEngine(struct=struct, potential=potential, params=toec_params)
    engine.run()


if __name__ == "__main__":
    main()