"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.__main__
Author: CANVAS Core Development Team

Command-Line Entry Point for `python -m canvas.sscha`.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.core.structure import Structure
from canvas.potentials.mlip.mace import MACEPotential
from canvas.sscha.engine import SSCHAEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m canvas.sscha",
        description="CANVAS Self-Consistent Harmonic Approximation (SSCHA) Engine",
    )
    parser.add_argument(
        '-i', '--input', required=True,
        help='Input structure file (POSCAR/ExtXYZ).',
    )
    parser.add_argument("-m", "--model", required=True, help="Machine learning potential model path or name")
    parser.add_argument("-s", "--supercell", default="3,3,3", help="Supercell dimensions, e.g. '3,3,3'")
    parser.add_argument("-t", "--temperature", type=float, default=300.0, help="Target temperature in Kelvin")
    parser.add_argument("-n", "--num-samples", type=int, default=100, help="Quantum snapshots per iteration")
    parser.add_argument("--max-iters", type=int, default=15, help="Maximum SSCHA iterations")
    parser.add_argument("--alpha", type=float, default=0.40, help="FC2 mixing damping factor (0 < alpha <= 1)")
    parser.add_argument("--tol", type=float, default=0.02, help="RMS frequency convergence tolerance (THz)")
    parser.add_argument("--relax-positions", action="store_true", help="Enable Route B mean position updates")
    parser.add_argument("--no-fc3", action="store_true", help="Disable stochastic IFC3 extraction")
    parser.add_argument("--bte", action="store_true", help="Compute 3-phonon BTE thermal conductivity after SSCHA")
    parser.add_argument("--mesh", default="10,10,10", help="Q-mesh for BTE scattering, e.g. '10,10,10'")
    parser.add_argument("-o", "--prefix", default="sscha", help="Output file prefix")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    handled = handle_module_cli('sscha', argv)
    if handled is not None:
        return handled

    parser = build_parser()
    add_json_cli_options(parser, 'sscha')
    args = parser.parse_args(argv)

    struct = Structure.from_file(args.input, backend=None)
    potential = MACEPotential(model_path=args.model)

    params = {
        "supercell_matrix": args.supercell,
        "temperature": args.temperature,
        "num_samples": args.num_samples,
        "max_iters": args.max_iters,
        "mixing_alpha": args.alpha,
        "freq_conv_tol": args.tol,
        "relax_positions": args.relax_positions,
        "extract_fc3": not args.no_fc3,
        "calculate_scattering": args.bte,
        "q_mesh": args.mesh,
        "output_prefix": args.prefix,
    }

    engine = SSCHAEngine(struct=struct, potential=potential, params=params)
    engine.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
