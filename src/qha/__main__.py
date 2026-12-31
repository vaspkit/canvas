"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.qha.__main__
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Standalone Quasi-Harmonic Approximation (QHA) Command-Line Interface:
   - Provides native CLI entry point executable directly via 'python -m canvas.qha'.
   - Ingests structured simulation parameters from task.in or YAML input manifests.
2. Granular CLI Parameter Overrides:
   - Overrides reference crystal structure (-p/--poscar), MLIP potential weights (-m/--model),
     and hardware compute devices (-d/--device: 'cpu', 'cuda', 'mps').
   - Overrides volumetric strain range (--strain), volume sample count (--volumes),
     and internal atomic coordinate relaxation (--no-relax).
   - Overrides finite-temperature integration limits (--tmin, --tmax, --tstep)
     and Brillouin-zone sampling parameters (--supercell, --qmesh).
3. Automated Engine Orchestration & Pipeline Execution:
   - Instantiates potential calculator and validates configuration against canonical schema.
   - Dispatches QHAEngine to assemble F(V, T) surfaces, invert zero-pressure EOS,
     and serialize thermodynamic data tables and publication-grade summary PDF figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.io.config import read_input
from canvas.core.structure import read_poscar
from canvas.potentials.mlip.mace import MACEPotential
from canvas.qha.engine import QHAEngine
from canvas.qha.schema import resolve_qha_params


def main() -> None:
    """
    Parses command-line arguments, merges manifest configurations,
    and runs the standalone Quasi-Harmonic Approximation (QHA) workflow.
    """
    handled = handle_module_cli('qha', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.qha",
        description="CANVAS Quasi-Harmonic Approximation (QHA) Standalone CLI",
    )
    # Master inputs and hardware acceleration overrides
    parser.add_argument("-i", "--input", type=str, default="task.in", help="Input manifest configuration path")
    parser.add_argument("-p", "--poscar", type=str, default=None, help="Reference equilibrium structure path override")
    parser.add_argument("-m", "--model", type=str, default=None, help="Potential model weight file path override")
    parser.add_argument("-d", "--device", type=str, default=None, choices=["cpu", "cuda", "mps"], help="Hardware compute device")

    # Volumetric deformation and EOS overrides
    parser.add_argument("--eos-model", type=str, default=None, help="Analytical EOS model ('bm3', 'vinet', 'murnaghan', etc.)")
    parser.add_argument("--volumes", type=int, default=None, help="Number of volumetric strain states to sample")
    parser.add_argument(
        '--strain', type=float, default=None,
        help='Maximum volumetric strain range (e.g. 0.06 for +/-6%%)',
    )
    parser.add_argument("--no-relax", action="store_true", help="Disable internal coordinate relaxation during volume sweep")

    # Temperature grid and phonon integration overrides
    parser.add_argument("--tmin", type=float, default=None, help="Minimum temperature in Kelvin (default: 0.0 K)")
    parser.add_argument("--tmax", type=float, default=None, help="Maximum temperature in Kelvin (default: 1000.0 K)")
    parser.add_argument("--tstep", type=float, default=None, help="Temperature discretization step Delta T in Kelvin")
    parser.add_argument("--supercell", type=int, nargs=3, default=None, help="Supercell dimensions vector, e.g. 2 2 2")
    parser.add_argument("--qmesh", type=int, nargs=3, default=None, help="Brillouin-zone q-point integration mesh, e.g. 16 16 16")

    add_json_cli_options(parser, 'qha')
    args = parser.parse_args()

    # Load base configuration from input manifest if present
    input_file = Path(args.input)
    raw_params = read_input(str(input_file)) if input_file.is_file() else {}

    struct_path = args.poscar or raw_params.get("input_structure", "POSCAR")
    model_path = args.model or raw_params.get("potential_file", "mace_model.model")
    device = args.device or raw_params.get("compute_device", "cpu")

    if not Path(struct_path).is_file():
        sys.stderr.write(f"\n[Error] Structure file '{struct_path}' not found.\n")
        sys.exit(1)

    # Apply command-line overrides
    if args.eos_model is not None:
        raw_params["eos_model"] = args.eos_model
    if args.volumes is not None:
        raw_params["num_volumes"] = args.volumes
    if args.strain is not None:
        raw_params["strain_range"] = args.strain
    if args.no_relax:
        raw_params["relax_atoms"] = False
    if args.tmin is not None:
        raw_params["t_min"] = args.tmin
    if args.tmax is not None:
        raw_params["t_max"] = args.tmax
    if args.tstep is not None:
        raw_params["t_step"] = args.tstep
    if args.supercell is not None:
        raw_params["supercell_matrix"] = list(args.supercell)
    if args.qmesh is not None:
        raw_params["qpoint_mesh"] = list(args.qmesh)

    # Initialize structure, potential, and normalized parameter schema
    struct = read_poscar(struct_path)
    potential = MACEPotential(model_path=model_path, device=device, dtype="float64")
    qha_params = resolve_qha_params(raw_params)

    # Execute Quasi-Harmonic workflow
    engine = QHAEngine(struct=struct, potential=potential, params=qha_params)
    engine.run()


if __name__ == "__main__":
    main()
