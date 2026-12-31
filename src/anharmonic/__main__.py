"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic.__main__
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Command-Line Interface (CLI) Reciprocal & Finite-Difference Launcher:
   - Enables direct execution via `python -m canvas.anharmonic -i POSCAR -m model.pt`.
   - Parses supercell dimensions, pair cutoff radius, finite-displacement step,
     Monkhorst-Pack q-mesh, temperature grids, and ASE/MACE calculator backends.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.anharmonic.engine import AnharmonicEngine
from canvas.core.structure import Structure
from canvas.potentials.mlip.mace import MACEPotential


def main() -> None:
    handled = handle_module_cli('anharmonic', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        description="CANVAS Anharmonic Lattice Dynamics & 3-Phonon Scattering Engine"
    )
    parser.add_argument(
        "-i", "--input", type=str, required=True, help="Path to input crystal structure (e.g., POSCAR)"
    )
    parser.add_argument(
        "-m", "--model", type=str, required=True, help="Path to MACE neural network potential file (.model)"
    )
    parser.add_argument(
        "--supercell", type=str, default="2,2,2", help="Supercell scaling matrix (e.g., 2,2,2 or 2x2x2)"
    )
    parser.add_argument(
        "--cutoff", type=float, default=4.5, help="Real-space pair cutoff radius R_cut in Angstroms"
    )
    parser.add_argument(
        "--disp", type=float, default=0.03, help="Finite displacement step h in Angstroms"
    )
    parser.add_argument(
        "--mesh", type=str, default="8,8,8", help="Monkhorst-Pack q-mesh for 3-phonon scattering"
    )
    parser.add_argument(
        "--prefix", type=str, default="anharmonic", help="Output artifact file prefix"
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Computational device ('cpu' or 'cuda')"
    )
    parser.add_argument(
        "--no-scattering", action="store_true", help="Skip 3-phonon scattering and compute IFC3 only"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume calculation from checkpoint.json"
    )

    add_json_cli_options(parser, 'anharmonic')
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    if not input_path.is_file():
        sys.stderr.write(f"[Error] Input structure file not found: '{input_path}'\n")
        sys.exit(1)
    if not model_path.is_file():
        sys.stderr.write(f"[Error] MACE potential model not found: '{model_path}'\n")
        sys.exit(1)

    sys.stdout.write(f">>> [CLI] Loading structure from: '{input_path.name}'\n")
    struct = Structure.from_file(str(input_path), backend=None)

    sys.stdout.write(f">>> [CLI] Loading MACE potential from: '{model_path.name}'\n")
    potential = MACEPotential(model_path=str(model_path), device=args.device, dtype="float64")

    # Parse supercell and q-mesh strings
    sc_list = [int(x.strip()) for x in args.supercell.replace("x", ",").replace("X", ",").split(",") if x.strip()]
    mesh_list = [int(x.strip()) for x in args.mesh.replace("x", ",").replace("X", ",").split(",") if x.strip()]

    params = {
        "supercell_matrix": sc_list,
        "pair_cutoff": args.cutoff,
        "disp_step": args.disp,
        "q_mesh": mesh_list,
        "calculate_scattering": not args.no_scattering,
        "output_prefix": args.prefix,
        "resume_calc": args.resume,
    }

    engine = AnharmonicEngine(struct=struct, potential=potential, params=params)
    _ = engine.run()
    sys.stdout.write(">>> [CLI] Anharmonic calculation completed successfully!\n")


if __name__ == "__main__":
    main()