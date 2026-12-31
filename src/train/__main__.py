"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train.__main__
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Isolated Command Line Interface (CLI) entry point for standalone training
and fine-tuning execution. Enables direct debugging and headless batch job
dispatching without requiring global controller invocation.

Usage:
    $ python -m canvas.train --train_file dataset.extxyz --potential_type mace
    $ python -m canvas.train --train_file dataset.extxyz --potential_path base.model --lr 1e-4
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.train.engine import TrainEngine
from canvas.train.schema import TRAIN_SPECS


def _parse_cli_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line execution parameters."""
    parser = argparse.ArgumentParser(
        prog="python -m canvas.train",
        description="CANVAS Neural Network Potential Training & Fine-Tuning CLI",
    )

    # Core Dataset & Foundation Paths
    parser.add_argument(
        "--train_file",
        "-t",
        type=str,
        required=True,
        help="Path to training dataset (.extxyz format).",
    )
    parser.add_argument(
        "--valid_file",
        "-v",
        type=str,
        default=None,
        help="Optional path to validation dataset (.extxyz format).",
    )
    parser.add_argument(
        "--potential_path",
        "-p",
        type=str,
        default=None,
        help="Path to base model checkpoint for transfer learning / fine-tuning.",
    )
    parser.add_argument(
        "--foundation_head",
        help="Source head for a multihead foundation model.",
    )
    parser.add_argument(
        "--multiheads_finetuning", action="store_true",
        help="Fit replay and downstream tasks from the selected foundation head.",
    )
    parser.add_argument(
        "--additional_heads", type=json.loads,
        help="JSON mapping of extra target names to train_file and valid_file.",
    )
    parser.add_argument("--pt_train_file", help="Local replay training ExtXYZ.")
    parser.add_argument("--pt_valid_file", help="Local replay validation ExtXYZ.")
    parser.add_argument("--huber_delta", type=float, help="Replay Huber threshold.")
    parser.add_argument(
        "--reference_energies",
        "--E0s",
        help="MACE reference energies, e.g. foundation, average, or a dictionary.",
    )
    parser.add_argument(
        "--potential_type",
        type=str,
        default="mace",
        help="Target neural network architecture ('mace', etc.).",
    )

    # Output & Directory Management
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        default="./train_output",
        help="Directory where models, tables, and plots are serialized.",
    )
    parser.add_argument(
        "--output_prefix",
        type=str,
        default="train",
        help="Prefix string for generated report files and figures.",
    )

    # Optimization Hyperparameters
    parser.add_argument(
        "--max_num_epochs",
        "-e",
        type=int,
        default=None,
        help="Maximum training epochs (defaults: 100 for finetune, 300 for scratch).",
    )
    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=4,
        help="Batch size per optimization step.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (defaults: 1e-4 for finetune, 1e-3 for scratch).",
    )
    parser.add_argument(
        "--forces_weight",
        type=float,
        default=None,
        help="Force loss weight (defaults: 1000.0 for finetune, 500.0 for scratch).",
    )

    # Hardware & Precision
    parser.add_argument(
        "--compute_device",
        type=str,
        default=None,
        help="Computation hardware ('cuda', 'cpu', or 'mps').",
    )
    parser.add_argument(
        "--tensor_dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "float64"],
        help="Floating point precision for model parameters and graph operations.",
    )

    for spec in TRAIN_SPECS:
        if spec.name.startswith(("piezo_", "born_", "dielectric_", "trend_")) or (
            spec.name in {"field_balance", "unfreeze_layers", "replay_weight"}
        ):
            parser.add_argument(
                "--" + spec.name, type=spec.type, help=spec.description
            )
    parser.add_argument("--property_targets_file")
    parser.add_argument("--adaptive_training", type=json.loads)
    parser.add_argument("--test_file")
    parser.add_argument("--loss_type")
    parser.add_argument("--snes_ranking")
    parser.add_argument("--lambda_1", type=float)
    parser.add_argument("--lambda_2", type=float)
    parser.add_argument("--scheduler")
    parser.add_argument("--lr_factor", type=float)
    parser.add_argument("--scheduler_patience", type=int)
    parser.add_argument("--early_stopping_patience", type=int)
    parser.add_argument("--optimizer_type", "--optimizer")
    parser.add_argument("--generations", type=int)
    parser.add_argument("--population_size", type=int)
    parser.add_argument("--population_batch", type=int)
    parser.add_argument("--initial_sigma", type=float)
    parser.add_argument("--cutoff", type=float, nargs=2)
    parser.add_argument("--n_max", type=int, nargs=2)
    parser.add_argument("--basis_size", type=int, nargs=2)
    parser.add_argument("--l_max", type=int, nargs=3)
    parser.add_argument("--neurons", type=int)
    parser.add_argument("--compute_stress", action="store_true", default=None)
    parser.add_argument("--resume_calc", action="store_true", default=None)
    add_json_cli_options(parser, 'train')
    return parser.parse_args(args)


def main() -> None:
    """Execution entry point."""
    handled = handle_module_cli('train', None)
    if handled is not None:
        raise SystemExit(handled)

    args = _parse_cli_args()

    # Filter out unspecified parameters so schema defaults can resolve them
    raw_params = {k: v for k, v in vars(args).items() if v is not None}

    if args.compute_device is None and args.potential_type.lower() != "nep":
        raw_params["compute_device"] = "cuda"

    sys.stdout.write("===============================================================================\n")
    sys.stdout.write("            CANVAS MACHINE LEARNING POTENTIAL TRAINING SUITE                   \n")
    sys.stdout.write("===============================================================================\n")
    sys.stdout.flush()

    try:
        engine = TrainEngine(params=raw_params)
        engine.run()
    except Exception as exc:
        sys.stderr.write(f"\n[FATAL ERROR] Training workflow failed: {exc}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
