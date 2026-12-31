"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.__main__
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Advanced CLI Parameter Parsing:
   - Supports endpoint loading, model selection, compute devices, and dynamic image counts.
   - Exposes comprehensive AtomSelector criteria (--select-atoms, --select-z-range, etc.).
   - Exposes kinematically critical --max-step (displacement truncation), --resume, and --no-mic switches.

2. Automated Post-Saddle Kinetics Workflow (--freq):
   - Automatically executes finite-difference vibrational normal-mode analysis on the identified TS.
   - Verifies the single imaginary frequency saddle-point condition, projects out rigid acoustic
     translational drift modes, and outputs Eyring-HTST rate constants.

3. Multi-Modal Serialization:
   - Saves MEP plots, 3D animated ExtXYZ movies (with forces), ASCII MEP data tables,
     diagnostic text reports, and VASP 5 transition state POSCAR geometries.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.core.structure import read_poscar
from canvas.neb.analysis import TSVibrationalAnalyzer
from canvas.neb.engine import NEBEngine
from canvas.neb.plotter import NEBPlotter
from canvas.neb.schema import AUTO_SPECS
from canvas.potentials.mlip.mace import MACEPotential


def build_parser() -> argparse.ArgumentParser:
    """Constructs the comprehensive command-line argument parser for the NEB module."""
    parser = argparse.ArgumentParser(
        prog="python -m canvas.neb",
        description="CANVAS: Machine-Learning Nudged Elastic Band (CI-NEB / IDPP) Module",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Mandatory and primary structural flags
    parser.add_argument(
        "-i",
        "--initial",
        dest="initial_structure",
        type=str,
        default="POSCAR_IS",
        help="Path to initial ground-state POSCAR / Structure file (IS).",
    )
    parser.add_argument(
        "-f",
        "--final",
        dest="final_structure",
        type=str,
        default="POSCAR_FS",
        help="Path to final ground-state POSCAR / Structure file (FS).",
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="potential_model",
        type=str,
        required=True,
        help="Path to machine learning interatomic potential weights or identifier.",
    )
    parser.add_argument(
        "-d",
        "--device",
        dest="device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda", "mps"],
        help="Compute hardware accelerator target.",
    )

    for spec in AUTO_SPECS:
        options = {"action": "store_true"} if spec.type is bool else {"type": spec.type}
        if spec.type is list:
            options = {"nargs": "+", "type": float}
        parser.add_argument("--" + spec.name.replace("_", "-"),
                            default=spec.default, help=spec.description, **options)

    # NEB path topology arguments
    parser.add_argument(
        "-n",
        "--images",
        dest="image_count",
        type=int,
        default=7,
        help="Number of intermediate images between initial and final states.",
    )
    parser.add_argument(
        "-k",
        "--k-spring",
        dest="spring_constant",
        type=float,
        default=5.0,
        help="Inter-image spring force constant in eV/Å².",
    )
    parser.add_argument(
        "--linear",
        dest="use_linear",
        action="store_true",
        help="Use linear fractional interpolation instead of IDPP.",
    )
    parser.add_argument(
        "--no-ci",
        dest="no_climbing_image",
        action="store_true",
        help="Disable Climbing Image mode (CI-NEB).",
    )
    parser.add_argument(
        "--no-mic",
        dest="no_mic",
        action="store_true",
        help="Disable Minimum Image Convention (MIC) unwrapping for periodic cells.",
    )

    # Optimization parameters
    parser.add_argument(
        "--tol",
        "--fmax",
        dest="force_tol",
        type=float,
        default=0.03,
        help="Maximum perpendicular physical force convergence threshold in eV/Å.",
    )
    parser.add_argument(
        "--max-step",
        dest="max_step",
        type=float,
        default=0.10,
        help="Maximum spatial displacement cap per atom per optimizer step in Å.",
    )
    parser.add_argument(
        "--max-iters",
        dest="max_iters",
        type=int,
        default=300,
        help="Maximum number of relaxation optimization iterations.",
    )
    parser.add_argument(
        "--optimizer",
        dest="optimizer_type",
        type=str,
        default="fire",
        choices=["fire", "quickmin", "fire2", "lbfgs"],
        help="Mathematical optimization algorithm for coupled path images.",
    )

    # Declarative AtomSelector constraints
    selector_group = parser.add_argument_group("Declarative AtomSelector Constraints")
    selector_group.add_argument(
        "--select-atoms",
        dest="select_atoms",
        type=str,
        default=None,
        help="Active atoms expression (e.g., '1-24', 'C, O').",
    )
    selector_group.add_argument(
        "--select-species",
        dest="select_species",
        type=str,
        default=None,
        help="Active chemical species (e.g., 'Li').",
    )
    selector_group.add_argument(
        "--select-z-range",
        dest="select_z_range",
        type=str,
        default=None,
        help="Active Cartesian Z coordinate interval 'z_min, z_max' in Å.",
    )

    # Checkpoint and post-processing
    parser.add_argument(
        "--resume",
        dest="resume_calc",
        action="store_true",
        help="Resume interrupted NEB calculation from local checkpoint.json.",
    )
    parser.add_argument(
        "--freq",
        "--vibrational",
        dest="run_vibrational",
        action="store_true",
        help="Execute finite-difference normal-mode analysis on TS to confirm imaginary frequency.",
    )
    parser.add_argument(
        "--spline",
        dest="spline_method",
        type=str,
        default="hermite",
        choices=["hermite", "pchip"],
        help="Spline interpolation method for MEP visualization.",
    )

    # I/O serialization
    parser.add_argument(
        "-o",
        "--prefix",
        dest="output_prefix",
        type=str,
        default="neb",
        help="Prefix prepended to all output tables, trajectories, reports, and figures.",
    )
    parser.add_argument(
        "--print-interval",
        dest="print_interval",
        type=int,
        default=1,
        help="Console diagnostic printing interval.",
    )

    return parser


def main() -> None:
    """CLI execution orchestrator for CANVAS NEB calculations."""
    handled = handle_module_cli('neb', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = build_parser()
    add_json_cli_options(parser, 'neb')
    args = parser.parse_args()

    is_path = Path(args.initial_structure)
    fs_path = Path(args.final_structure)

    if not is_path.is_file():
        sys.stderr.write(f"Error: Initial state file '{is_path}' does not exist.\n")
        sys.exit(1)
    if not fs_path.is_file():
        sys.stderr.write(f"Error: Final state file '{fs_path}' does not exist.\n")
        sys.exit(1)

    print(f">>> [CANVAS-NEB] Reading initial structure from: '{is_path}'")
    init_struct = read_poscar(str(is_path))

    print(f">>> [CANVAS-NEB] Loading interatomic potential '{args.potential_model}' on {args.device.upper()}...")
    potential = MACEPotential(model_path=args.potential_model, device=args.device)

    params = {
        "final_structure": str(fs_path),
        "image_count": args.image_count,
        **{spec.name: getattr(args, spec.name) for spec in AUTO_SPECS},
        "climb_image": not args.no_climbing_image,
        "spring_constant": args.spring_constant,
        "interp_method": "linear" if args.use_linear else "idpp",
        "use_mic": not args.no_mic,
        "force_tol": args.force_tol,
        "max_step": args.max_step,
        "max_iters": args.max_iters,
        "optimizer_type": args.optimizer_type,
        "select_atoms": args.select_atoms,
        "select_species": args.select_species,
        "select_z_range": args.select_z_range,
        "resume_calc": args.resume_calc,
        "run_vibrational": args.run_vibrational,
        "spline_method": args.spline_method,
        "output_prefix": args.output_prefix,
        "print_interval": args.print_interval,
    }

    # Execute NEB Engine
    engine = NEBEngine(struct=init_struct, potential=potential, params=params)
    result = engine.run()

    # Final summary banner
    w = 80
    sys.stdout.write("=" * w + "\n")
    sys.stdout.write(f"{'CANVAS NEB CALCULATION COMPLETE':^{w}}\n")
    sys.stdout.write("-" * w + "\n")
    sys.stdout.write(f"  Forward Energy Barrier (E_a^f)  : {result.forward_barrier:10.4f} eV\n")
    sys.stdout.write(f"  Reverse Energy Barrier (E_a^r)  : {result.reverse_barrier:10.4f} eV\n")
    sys.stdout.write(f"  Total Reaction Energy (dE_rxn)  : {result.reaction_energy:10.4f} eV\n")
    sys.stdout.write(f"  Transition State Image Index    : Image #{result.climbing_index}\n")
    sys.stdout.write(f"  Transition State POSCAR Saved   : '{args.output_prefix}_ts_poscar.vasp'\n")
    sys.stdout.write(f"  Continuous Reaction Path ExtXYZ : '{args.output_prefix}_trajectory.extxyz'\n")
    sys.stdout.write(f"  ASCII MEP Data Table            : '{args.output_prefix}_mep.dat'\n")
    sys.stdout.write(f"  Diagnostic Text Report          : '{args.output_prefix}_report.txt'\n")
    sys.stdout.write(f"  Publication MEP Diagram Saved   : '{args.output_prefix}_mep.pdf'\n")
    sys.stdout.write(f"  Summary Diagnostic Plot Saved   : '{args.output_prefix}_summary.pdf'\n")
    sys.stdout.write("=" * w + "\n\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
