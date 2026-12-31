"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Equation of State (EOS) Standalone CLI Runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.eos.engine import EOSEngine
from canvas.eos.schema import resolve_eos_params
from canvas.io.config import read_input
from canvas.core.structure import read_poscar
from canvas.potentials.mlip.mace import MACEPotential


# One definition also supplies the configuration-mode override parser.
OVERRIDE_OPTIONS = (
    (("-p", "--poscar"), "system", "input_structure",
     {"dest": "poscar", "help": "Structure file path override"}),
    (("-m", "--model"), "potential", "potential_file",
     {"dest": "model", "help": "Potential model path override"}),
    (("-d", "--device"), "potential", "compute_device",
     {"dest": "device", "choices": ("cpu", "cuda", "mps"), "help": "Compute device"}),
    (("--eos-model",), "eos", "eos_model",
     {"dest": "eos_model", "help": "Target EOS model"}),
    (("--points",), "eos", "num_points",
     {"dest": "points", "type": int, "help": "Number of volume samples"}),
    (("--strain",), "eos", "strain_range",
     {"dest": "strain", "type": float, "help": "Maximum fractional volume change"}),
    (("--no-relax",), "eos", "relax_atoms",
     {"dest": "relax_atoms", "action": "store_false", "help": "Fix internal coordinates"}),
)


def main() -> None:
    handled = handle_module_cli('eos', override_options=OVERRIDE_OPTIONS)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.eos",
        description="CANVAS Equation of State (EOS) Standalone CLI",
    )
    parser.add_argument("-i", "--input", type=str, default="task.in", help="Input manifest path")
    for flags, _, _, options in OVERRIDE_OPTIONS:
        parser.add_argument(*flags, default=None, **options)
    add_json_cli_options(parser, 'eos')
    args = parser.parse_args()

    input_file = Path(args.input)
    raw_params = read_input(str(input_file)) if input_file.is_file() else {}

    struct_path = args.poscar or raw_params.get("input_structure", "POSCAR")
    model_path = args.model or raw_params.get("potential_file", "mace_model.model")
    device = args.device or raw_params.get("compute_device", "cpu")

    if not Path(struct_path).is_file():
        sys.stderr.write(f"\n[Error] Structure file '{struct_path}' not found.\n")
        sys.exit(1)

    # CLI parameter overrides
    if args.eos_model is not None:
        raw_params["eos_model"] = args.eos_model
    if args.points is not None:
        raw_params["num_points"] = args.points
    if args.strain is not None:
        raw_params["strain_range"] = args.strain
    if args.relax_atoms is not None:
        raw_params["relax_atoms"] = args.relax_atoms

    struct = read_poscar(struct_path)
    potential = MACEPotential(model_path=model_path, device=device, dtype="float64")
    eos_params = resolve_eos_params(raw_params)

    engine = EOSEngine(struct=struct, potential=potential, params=eos_params)
    engine.run()


if __name__ == "__main__":
    main()
