"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Geometry Optimization and Structural Relaxation Standalone CLI Runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.core.structure import read_poscar
from canvas.io.config import read_input
from canvas.potentials.mlip.mace import MACEPotential
from canvas.relax.engine import RelaxEngine
from canvas.relax.schema import generate_template, resolve_relax_params


def main() -> None:
    handled = handle_module_cli('relax', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.relax",
        description="CANVAS Structural Relaxation and Geometry Optimization Standalone CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", type=str, default="task.in", help="Input manifest path.")
    parser.add_argument("-p", "--poscar", type=str, default=None, help="Structure file path override.")
    parser.add_argument("-m", "--model", type=str, default=None, help="Potential model path override.")
    parser.add_argument("-d", "--device", type=str, default=None, choices=["cpu", "cuda", "mps"], help="Compute device.")

    # Direct CLI Overrides for Rapid Workflows
    parser.add_argument("--template", type=str, nargs="?", const="task.in", default=None, help="Generate self-documenting task.in template and exit.")
    parser.add_argument("--solver", type=str, default=None, choices=["lbfgs", "cg", "sd", "fire", "quickmin", "precon_fire"], help="Optimizer algorithm override.")
    parser.add_argument("--mode", type=str, default=None, choices=["both", "positions", "cell"], help="Relaxation degree-of-freedom mode.")
    parser.add_argument("--axes", type=str, default=None, choices=["xyz", "xy", "z", "x", "y"], help="Active cell deformation axes.")
    parser.add_argument("--filter", type=str, default=None, choices=["frechet", "direct"], help="Cell strain filter ('frechet' 6-DOF or 'direct' 9-DOF).")
    parser.add_argument("--fmax", type=float, default=None, help="Force convergence tolerance (eV/A).")
    parser.add_argument("--stress-tol", type=float, default=None, help="Stress convergence tolerance (GPa).")
    parser.add_argument("--pressure", type=float, default=None, help="Target hydrostatic pressure (GPa).")
    parser.add_argument("--symm", action="store_true", help="Enable space-group symmetry preservation during relaxation.")
    parser.add_argument("--fix-volume", action="store_true", help="Constrain unit cell volume to remain constant (isochoric).")

    add_json_cli_options(parser, 'relax')
    args = parser.parse_args()

    if args.template is not None:
        out_tpl = generate_template(args.template)
        sys.stdout.write(f">>> [CANVAS Relax] Configuration template written to: '{out_tpl}'\n")
        sys.exit(0)

    input_file = Path(args.input)
    raw_params: Dict[str, Any] = read_input(str(input_file)) if input_file.is_file() else {}

    # Apply CLI overrides if explicitly specified
    if args.solver is not None:
        raw_params["optimizer_type"] = args.solver
    if args.mode is not None:
        raw_params["relax_mode"] = args.mode
    if args.axes is not None:
        raw_params["relax_axes"] = args.axes
    if args.filter is not None:
        raw_params["cell_filter"] = args.filter
    if args.fmax is not None:
        raw_params["force_tol"] = args.fmax
    if args.stress_tol is not None:
        raw_params["stress_tol"] = args.stress_tol
    if args.pressure is not None:
        raw_params["target_pressure"] = args.pressure
    if args.symm:
        raw_params["preserve_symmetry"] = True
    if args.fix_volume:
        raw_params["fix_volume"] = True

    struct_path = args.poscar or raw_params.get("input_structure", "POSCAR")
    model_path = args.model or raw_params.get("potential_file", "mace_model.model")
    device = args.device or raw_params.get("compute_device", "cpu")

    if not Path(struct_path).is_file():
        sys.stderr.write(f"\n[Error] Structure file '{struct_path}' not found.\n")
        sys.exit(1)

    struct = read_poscar(struct_path)
    potential = MACEPotential(model_path=model_path, device=device, dtype="float64")
    relax_params = resolve_relax_params(raw_params)

    engine = RelaxEngine(struct=struct, potential=potential, params=relax_params)
    engine.run()


if __name__ == "__main__":
    main()