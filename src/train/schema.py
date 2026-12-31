"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on train_file, valid_file, auto_split, valid_fraction, random_seed,
     resume_calc, total_epochs, batch_size, learning_rate, compute_stress, etc.
   - Categorizes parameters into 5 logical ML domains with explicit activation
     conditions ('Active only when ...') directly in descriptions.

3. Neural Network Interatomic Potential Training & Fine-Tuning:
   - Multi-task loss balancing across per-atom energy, Cartesian forces, and virial stresses.
   - Equivariant graph representations (spherical harmonics degree max_L, message-passing layers).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "train"
TASK_ALIASES = ('training', 'finetune', 'fine_tune')
TASK_DESCRIPTION: str = "Neural network interatomic potential fine-tuning & training"

# ==============================================================================
# Canonical ParamSpec Registry for Neural Network Training (SSOT)
# ==============================================================================

TRAIN_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Dataset Partitioning & Checkpoint Restart
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="canvas",
        type=str,
        aliases=("prefix",),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Prefix prepended to trained checkpoint models and training logs.",
        is_path=False,
    ),
    ParamSpec(
        name="train_file",
        default="dataset.extxyz",
        type=str,
        aliases=("input_structure", "structure"),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description=(
            "Training ExtXYZ. For mace_field use reference cells with trajectory_id, "
            "piezoelectric columns, per-atom born_e or bulk epsilon_inf. "
            "Piezoelectric labels require strain_amplitude and e0_unit."
        ),
        is_path=True,
    ),
    ParamSpec(
        name="valid_file",
        default="none",
        type=str,
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Explicit validation dataset (leave 'none' to enable auto_split).",
        is_path=True,
    ),
    ParamSpec(
        name="auto_split",
        default=True,
        type=bool,
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Automatically partition train_file into training and validation sets. [Active when valid_file='none'].",
    ),
    ParamSpec(
        name="valid_fraction",
        default=0.15,
        type=float,
        aliases=("split_ratio",),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Fraction of dataset reserved for validation (0.0 < f < 1.0). [Active only when auto_split=True].",
    ),
    ParamSpec(
        name="random_seed",
        default=42,
        type=int,
        aliases=("seed",),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Pseudo-random number generator seed for reproducible dataset partitioning.",
    ),
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("restart_latest", "restart", "resume"),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Resume interrupted training from the latest checkpoint model.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Optimization Schedules & Hyperparameters
    # --------------------------------------------------------------------------
    ParamSpec(
        name="total_epochs",
        default=120,
        type=int,
        aliases=("max_num_epochs", "epochs"),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description=(
            "Maximum optimization epochs. A mace_field fine-tune defaults to one epoch."
        ),
    ),
    ParamSpec(
        name="batch_size",
        default=8,
        type=int,
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Mini-batch size per optimization step.",
    ),
    ParamSpec(
        name="learning_rate",
        default=0.005,
        type=float,
        aliases=("lr",),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Peak initial learning rate for the optimizer.",
    ),
    ParamSpec(
        name="optimizer_type",
        default="adamw",
        type=str,
        choices=["adam", "adamw", "schedulefree", "snes"],
        aliases=("optimizer",),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Stochastic optimization algorithm (AdamW, Adam, schedulefree or NEP SNES).",
    ),
    ParamSpec(
        name="early_stopping_patience",
        default=25,
        type=int,
        aliases=("patience",),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Early stopping tolerance epochs on validation loss plateaus.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Multi-Task Loss Balancing Weights
    # --------------------------------------------------------------------------
    *[
        ParamSpec(
            name=f"{key}_{option}", default=None, type=float, section="TRAIN",
            category="3. Multi-Task Loss Balancing Weights",
            description=f"MACE-Field {label} " + (
                "relative loss weight. Omit for 1 on available labels, 0 disables."
                if option == "weight" else
                f"positive scale ({unit}). Default is material-balanced training RMS."
            ),
        )
        for key, label, unit in (
            ("piezo", "clamped piezoelectric", "C/m2 or pC/m"),
            ("born", "Born effective charge", "e"),
            ("dielectric", "electronic relative permittivity", "dimensionless"),
        )
        for option in ("weight", "scale")
    ],
    ParamSpec(
        "trend_weight", None, float, section="TRAIN",
        description="MACE-Field relative weight for adjacent piezoelectric slopes "
        "along background_strain in a trajectory. Omit or set 0 to disable.",
    ),
    ParamSpec(
        "trend_scale", None, float, section="TRAIN",
        description="Positive slope scale per unit strain (bulk C/m2, sheet pC/m). "
        "Default uses training targets only.",
    ),
    ParamSpec(
        "field_balance", "fixed", str, section="TRAIN",
        description="MACE-Field optimization weights: fixed or gradient. "
        "Gradient balances initial normalized gradient norms on training data only.",
    ),
    ParamSpec(
        "unfreeze_layers", "none", str, section="TRAIN",
        description="Extra MACE-Field layers to train: none, last_product, "
        "last_interaction or last_block (both). Field layers always train.",
    ),
    ParamSpec(
        "replay_weight", None, float, section="TRAIN",
        description="MACE-Field pt_head force replay weight relative to each "
        "supervised head. Default 1 when pt_train_file and pt_valid_file are set.",
    ),
    ParamSpec(
        name="energy_weight",
        default=10.0,
        type=float,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Objective loss weight for per-atom energy residuals.",
    ),
    ParamSpec(
        name="forces_weight",
        default=200.0,
        type=float,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Objective loss weight for Cartesian force residuals.",
    ),
    ParamSpec(
        name="compute_stress",
        default=False,
        type=bool,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Evaluate and fit Cauchy/virial stress tensors (False for isolated molecules).",
    ),
    ParamSpec(
        name="stress_weight",
        default=10.0,
        type=float,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Objective loss weight for virial stress residuals. [Active only when compute_stress=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Equivariant Graph Representation Geometry
    # --------------------------------------------------------------------------
    ParamSpec(
        name="cutoff_radius",
        default=5.0,
        type=float,
        aliases=("r_max", "rcut"),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Spatial graph atomic neighborhood cutoff radius in Angstroms.",
    ),
    ParamSpec(
        name="interaction_layers",
        default=2,
        type=int,
        aliases=("num_interactions", "layers"),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Number of equivariant message passing interaction layers.",
    ),
    ParamSpec(
        name="channel_width",
        default=64,
        type=int,
        aliases=("num_channels", "channels"),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Hidden equivariant node and edge feature channel width.",
    ),
    ParamSpec(
        name="max_harmonic_l",
        default=1,
        type=int,
        choices=[0, 1, 2],
        aliases=("max_L",),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Maximum spherical harmonic tensor degree (1: vectors, 2: quadrupole).",
    ),
    ParamSpec(
        name="correlation_order",
        default=2,
        type=int,
        choices=[2, 3],
        aliases=("correlation",),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Body-order expansion correlation (2: three-body, 3: four-body).",
    ),
]

# Additional public controls consumed by the existing engine.
TRAIN_SPECS.extend([
    ParamSpec(
        name='output_dir', default='./train_output', type=str,
        section='TRAIN', description='Training output directory.',
        is_path=True,
    ),
    ParamSpec(
        name='shuffle', default=True, type=bool,
        section='TRAIN', description='Shuffle dataset frames before splitting.',
    ),
    ParamSpec(
        name='energy_key', default=None, type=str,
        section='TRAIN',
        description='Optional energy property name; null uses automatic detection.',
    ),
    ParamSpec(
        name='forces_key', default=None, type=str,
        section='TRAIN',
        description='Optional force property name; null uses automatic detection.',
    ),
    ParamSpec(
        name='reference_energies', default=None, type=str,
        section='TRAIN',
        description=(
            'MACE isolated-atom energies (e.g. average or a dictionary string); '
            'required for MACE scratch training. Fine-tuning defaults to foundation E0s '
            'when the training data do not supply isolated-atom references.'
        ),
        aliases=('E0s',),
    ),
    ParamSpec(
        name='foundation_head', default=None, type=str,
        section='TRAIN', description=(
            "Source MACE head. For mace_field this selects the supervised head "
            "for electrical response fitting of the shared field layers."
        ),
    ),
    ParamSpec(
        name="multiheads_finetuning", default=False, type=bool, section="TRAIN",
        description="Fit several MACE heads. For mace_field use existing checkpoint heads.",
    ),
    ParamSpec(
        name="additional_heads", default={}, type=dict, section="TRAIN",
        description=(
            "Extra targets keyed by head name, each with train_file "
            "and valid_file. Use exact checkpoint names for MACE-Field."
        ),
    ),
    ParamSpec(
        name="pt_train_file", default=None, type=str, is_path=True, section="TRAIN",
        description="Replay ExtXYZ. MACE-Field uses zero-field REF_forces (eV/angstrom).",
    ),
    ParamSpec(
        name="pt_valid_file", default=None, type=str, is_path=True, section="TRAIN",
        description="Independent replay validation ExtXYZ for pt_head.",
    ),
    ParamSpec(
        name='ema', default=False, type=bool,
        section='TRAIN', description='Enable exponential moving averages.',
    ),
    ParamSpec(
        name='ema_decay', default=None, type=float,
        section='TRAIN', description='Optional exponential moving-average decay.',
    ),
    ParamSpec(
        name='amsgrad', default=None, type=bool,
        section='TRAIN', description='Use AMSGrad (on by default for MACE scratch Adam/AdamW).',
    ),
    ParamSpec(
        name='weight_decay', default=None, type=float,
        section='TRAIN', description='Weight decay (5e-7 for MACE scratch Adam/AdamW).',
    ),
    ParamSpec(
        name='scheduler', default=None, type=str,
        section='TRAIN', description='Optional MACE scheduler setting.',
    ),
    ParamSpec(
        name='lr_factor', default=None, type=float,
        section='TRAIN', description='Optional MACE lr factor setting.',
    ),
    ParamSpec(
        name='scheduler_patience', default=None, type=int,
        section='TRAIN', description='Optional MACE scheduler patience setting.',
    ),
    ParamSpec(
        name='eval_interval', default=None, type=int,
        section='TRAIN', description='Optional MACE eval interval setting.',
    ),
    ParamSpec(
        name='clip_grad', default=None, type=float,
        section='TRAIN', description='Gradient norm limit (10 for MACE scratch Adam/AdamW).',
    ),
    ParamSpec(
        name='huber_delta', default=None, type=float,
        section='TRAIN', description='MACE joint fine-tuning Huber threshold (default 0.01).',
    ),
    ParamSpec(
        name='valid_batch_size', default=None, type=int,
        section='TRAIN',
        description='MACE validation batch size (default 10, keep the tail).',
    ),
    ParamSpec(
        name='radial_type', default=None, type=str,
        section='TRAIN', description='Optional MACE radial type setting.',
    ),
    ParamSpec(
        name='num_radial_basis', default=None, type=int,
        section='TRAIN', description='Optional MACE num radial basis setting.',
    ),
])

NEP_ARCHITECTURE = {
    "cutoff": ([6.0, 4.0], "Radial and angular cutoff radii in angstrom."),
    "n_max": ([4, 4], "Highest radial and angular descriptor orders."),
    "basis_size": ([8, 8], "Highest radial and angular basis orders."),
    "l_max": ([4, 2, 1], "Angular degree, four-body and five-body flags."),
    "neurons": (50, "Number of hidden units per element."),
}
TRAIN_SPECS.extend(
    ParamSpec(key, None, type(default), section="TRAIN", description=description)
    for key, (default, description) in NEP_ARCHITECTURE.items()
)
TRAIN_SPECS.extend([
    ParamSpec("adaptive_training", {}, dict, section="TRAIN",
              description="MACE gradient balancing, retention and property monitoring."),
    ParamSpec("property_targets_file", None, str, is_path=True, section="TRAIN",
              description="JSON targets for EOS, stiffness, phonons, defects and barriers."),
    ParamSpec("test_file", None, str, is_path=True, section="TRAIN",
              description="Independent test set evaluated after model selection."),
    ParamSpec("loss_type", None, str, section="TRAIN",
              description="NEP objective, mse (default) or rmse (virial per atom)."),
    ParamSpec("snes_ranking", None, str, section="TRAIN",
              description="SNES ranking, global (default) or element."),
    ParamSpec("lambda_1", None, float, section="TRAIN",
              description="NEP mean absolute parameter penalty."),
    ParamSpec("lambda_2", None, float, section="TRAIN",
              description="NEP RMS parameter penalty."),
    ParamSpec("population_batch", None, int, section="TRAIN",
              description="Maximum number of simultaneous SNES candidates (default 4)."),
    ParamSpec("population_size", None, int, section="TRAIN",
              description="SNES candidates per generation (default 50)."),
    ParamSpec("generations", None, int, section="TRAIN",
              description="Total SNES updates, equivalent to total_epochs."),
    ParamSpec("initial_sigma", None, float, section="TRAIN",
              description="Initial SNES parameter deviation (default 0.05)."),
])


def _resolve_nep(params, fine):
    """Validate architecture and evolution settings before allocating tensors."""
    for name in ("lambda_1", "lambda_2"):
        value = params.get(name)
        if value is None:
            value = 0.0
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        params[name] = float(value)
    if params.get("loss_type") is None:
        params["loss_type"] = "mse"
    if params["loss_type"] not in ("mse", "rmse"):
        raise ValueError("NEP loss_type must be mse or rmse")
    if params.get("snes_ranking") is not None and params["optimizer_type"] != "snes":
        raise ValueError("snes_ranking requires SNES")
    if params["optimizer_type"] == "snes":
        if params.get("snes_ranking") is None:
            params["snes_ranking"] = "global"
        if params["snes_ranking"] not in ("global", "element"):
            raise ValueError("snes_ranking must be global or element")
    if params.get("scheduler") is not None:
        if params["scheduler"] != "plateau" or params["optimizer_type"] == "snes":
            raise ValueError("NEP scheduler=plateau requires Adam or AdamW")
        params.setdefault("lr_factor", 0.5)
        params.setdefault("scheduler_patience", 5)
        if not 0 < params["lr_factor"] < 1 or params["scheduler_patience"] < 0:
            raise ValueError("Require 0 < lr_factor < 1 and scheduler_patience >= 0")
    elif "lr_factor" in params or "scheduler_patience" in params:
        raise ValueError("Use scheduler=plateau with learning-rate controls")
    _resolve_references(params, fine)


def _resolve_test(params):
    """Keep test data separate from optimization and generated partitions."""
    if params.get("test_file") not in (None, "none", ""):
        test = Path(params["test_file"]).expanduser().resolve()
        if not test.is_file():
            raise FileNotFoundError(f"Missing test set: {test}")
        if any(test.samefile(f) for f in (params["train_file"],params["valid_file"]) if f):
            raise ValueError("Use an independent test_file")
        prefix = params["output_prefix"]
        for suffix in ("dataset_train.extxyz", "dataset_valid.extxyz",
                       "dataset_partition.json"):
            name = f"{prefix}_{suffix}" if prefix else suffix
            if params["auto_split"] and test == (params["output_dir"]/name).resolve():
                raise ValueError("test_file conflicts with the training partition")
        params["test_file"] = test
    else:
        params["test_file"] = None


def _resolve_references(params, fine):
    """Check NEP initialization and architecture."""
    if params.get("reference_energies") is not None:
        if fine:
            raise ValueError("NEP reference_energies are for scratch training only")
        refs = params["reference_energies"]
        if isinstance(refs, str):
            try:
                refs = ast.literal_eval(refs)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("Expected an element-to-energy dictionary") from exc
        if not isinstance(refs, dict) or not refs or not all(
            type(v) in (float, int) and math.isfinite(v) for v in refs.values()
        ):
            raise ValueError("Supply finite element reference energies in eV")
        params["reference_energies"] = refs
    for key, (default, _) in NEP_ARCHITECTURE.items():
        if params.get(key) is not None and fine:
            raise ValueError(f"{key} is defined by the NEP checkpoint")
        if params.get(key) is None:
            params[key] = default
        value = params[key]
        if key == "neurons":
            if type(value) is not int or value < 1:
                raise ValueError("neurons must be a positive integer")
        elif not isinstance(value, (list, tuple)) or len(value) != len(default):
            raise ValueError(f"{key} requires {len(default)} numbers")
        elif key == "cutoff":
            if not all(type(v) in (float, int) and math.isfinite(v) and v > 0
                       for v in value) or value[0] < value[1]:
                raise ValueError("Require radial cutoff >= angular cutoff > 0")
        elif not all(type(v) is int and v >= 0 for v in value):
            raise ValueError(f"{key} requires nonnegative integers")
    degree, four, five = params["l_max"]
    if not (1 <= degree <= 8 and four in (0, 2) and five in (0, 1)):
        raise ValueError("l_max requires degree 1..8, then 0/2 and 0/1")
    if params["optimizer_type"] == "snes":
        if params.get("generations") is not None:
            if type(params["generations"]) is not int or params["generations"] < 1:
                raise ValueError("generations must be a positive integer")
            params["total_epochs"] = params["generations"]
        if params.get("population_batch") is None:
            params["population_batch"] = 4
        if type(params["population_batch"]) is not int or params["population_batch"] < 1:
            raise ValueError("population_batch must be a positive integer")
        if params.get("population_size") is None:
            params["population_size"] = 50
        if params.get("initial_sigma") is None:
            params["initial_sigma"] = 0.05
        if type(params["population_size"]) is not int or params["population_size"] < 2:
            raise ValueError("SNES requires population_size >= 2")
        if not 0 < params["initial_sigma"] <= 1:
            raise ValueError("SNES requires 0 < initial_sigma <= 1")
        if params.get("clip_grad") is not None or params.get("weight_decay") is not None:
            raise ValueError("SNES does not use clip_grad or weight_decay")
    elif any(params.get(k) is not None for k in
             ("population_size", "generations", "initial_sigma", "population_batch")):
        raise ValueError("SNES settings require optimizer_type=snes")


TRAIN_SPECS.extend(
    ParamSpec(key, default, type(default), section="TRAIN", description=desc)
    for key, default, desc in (
        ("ensemble_size", 1, "Independent seeds sharing one fixed dataset split."),
        ("geometry_cache_mb", 64, "Memory budget for native NEP geometry arrays."),
        ("check_dataset", False, "Scan labels, distances and species coverage."),
        ("check_duplicates", False, "Reject repeated ordered or permuted geometries."),
        ("min_distance", 0.0, "Reject closer pairs in angstrom, zero disables."),
        ("max_force", 0.0, "Maximum atomic force norm in eV/Å, zero disables."),
        ("split_method", "legacy", "legacy, random, stratified, trajectory, parent, strain_path or family."),
        ("check_leakage", False, "Audit source IDs and cross-split structural equivalence."),
        ("test_fraction", 0.0, "Fraction reserved for independent testing."),
        ("config_weights", {}, "Training multipliers keyed by ExtXYZ config_type."),
        ("streaming", False, "Index native training frames on disk."),
    )
)

SPECS: List[ParamSpec] = TRAIN_SPECS

DEFAULT_TRAIN_PARAMS: Dict[str, Any] = specs_to_defaults(TRAIN_SPECS)
TRAIN_ALIASES: Dict[str, str] = specs_to_aliases(TRAIN_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in TRAIN_SPECS}


def resolve_head_files(heads, base):
    """Resolve each extra downstream training and validation pair in input order."""
    if not isinstance(heads, dict):
        raise ValueError("additional_heads requires a mapping of head names to files")
    result = {}
    seen = {"pt_head", "default", "pt"}
    for name, files in heads.items():
        if (
            not isinstance(name, str)
            or not name.replace("-", "_").replace(".", "_").isidentifier()
            or name.lower() in seen
        ):
            raise ValueError(f"Invalid, reserved or repeated MACE head name: {name!r}")
        seen.add(name.lower())
        if not isinstance(files, dict) or set(files) != {"train_file", "valid_file"}:
            raise ValueError(f"{name} requires exactly train_file and valid_file")
        result[name] = {}
        for key in ("train_file", "valid_file"):
            value = files[key]
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{name}.{key} requires a file path")
            result[name][key] = str((Path(base) / Path(value).expanduser()).resolve())
    return result


def _resolve_field(params, raw_params, train_file, is_finetune, head):
    """Require an explicit checkpoint and a grouped response dataset."""
    from canvas.potentials.mlip.mace_field import field_vector

    if not is_finetune or not head:
        raise ValueError("mace_field requires potential_path and foundation_head")
    if params.get("dataset_type") not in (None, params["foundation_head"]):
        raise ValueError("dataset_type conflicts with foundation_head")
    if any(raw_params.get(k) not in (None, 0, 0.0) for k in (
        "energy_weight", "forces_weight", "stress_weight"
    )):
        raise ValueError("Field-only fitting cannot optimize mechanical labels")
    for key in ("energy_weight", "forces_weight", "stress_weight"):
        params[key] = 0.0
    if field_vector(params.get("electric_field", [0, 0, 0])).any():
        raise ValueError("MACE-Field response fitting requires zero field")
    if params["valid_file"] is None:
        if not params["auto_split"]:
            raise ValueError("Provide valid_file or enable grouped auto_split")
        if params["split_method"] not in ("trajectory", "legacy"):
            raise ValueError("mace_field requires trajectory-grouped splitting")
        if not 0 < float(raw_params.get("valid_fraction", 0.15)) < 1:
            raise ValueError("Require 0 < valid_fraction < 1")
        params["split_method"] = "trajectory"
    elif train_file.samefile(params["valid_file"]):
        raise ValueError("Use separate training and validation sets")
    for key in (
        "resume_calc", "test_fraction", "compute_stress", "ema",
        "scheduler", "config_weights", "max_force", "streaming", "reference_energies",
        "energy_key", "forces_key", "huber_delta", "valid_batch_size",
        "lr_factor", "scheduler_patience", "eval_interval", "ema_decay",
    ):
        if params.get(key):
            raise ValueError(f"{key} is unsupported in field-only fine-tuning")
    if params["optimizer_type"] not in ("adam", "adamw"):
        raise ValueError("Field fine-tuning requires Adam or AdamW")
    for key in ("total_epochs", "batch_size", "early_stopping_patience"):
        if params[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("learning_rate", "clip_grad"):
        if key in params and not 0 < params[key] < math.inf:
            raise ValueError(f"{key} must be finite and positive")
    if not 0 <= params.get("weight_decay", 0.0) < math.inf:
        raise ValueError("weight_decay must be finite and nonnegative")
    if Path(params["output_prefix"]).name != params["output_prefix"]:
        raise ValueError("Use output_dir for the field model directory")


def _adaptive_options(params):
    """Validate opt-in controls before initializing models or touching checkpoints."""
    opt = params.get("adaptive_training", {})
    if isinstance(opt, str):
        # INI may contain nested JSON booleans, which are not Python literals.
        from canvas.io.json_files import strict_json_loads

        params["adaptive_training"] = opt = strict_json_loads(opt)
    if not isinstance(opt, dict) or opt.keys() - {
        "balance", "rate", "alpha", "pcgrad", "freeze", "anchor_weight",
        "distill_weight", "replay_frames", "replay_weight", "monitor",
        "validation_targets", "history_size", "replay_ratio",
    }:
        raise ValueError("Invalid adaptive_training controls")
    if not opt:
        params.pop("adaptive_training", None)
        return
    if (params["potential_type"] != "mace" or params.get("multiheads_finetuning")
            or params["auto_split"] or params["tensor_dtype"] != "float64"
            or not params.get("valid_file")):
        raise ValueError(
            "adaptive_training needs single-head float64 MACE and fixed splits"
        )
    if opt.get("balance", "fixed") not in ("fixed", "gradnorm"):
        raise ValueError("Use balance=fixed or gradnorm")
    if {"rate", "alpha"} & opt.keys() and opt.get("balance") != "gradnorm":
        raise ValueError("rate and alpha require GradNorm")
    for key in ("rate", "alpha", "anchor_weight", "distill_weight", "replay_weight"):
        if key in opt:
            x = opt[key]
            if type(x) not in (int, float) or not 0 < x < math.inf:
                raise ValueError(f"Expected a finite positive {key}")
    if type(opt.get("pcgrad", False)) is not bool:
        raise ValueError("pcgrad must be boolean")
    if (opt.get("monitor", "validation") not in ("validation", "property")
            or opt.get("monitor") == "property" and not opt.get("validation_targets")):
        raise ValueError(
            "monitor=property needs validation_targets on validation frames"
        )
    if "validation_targets" in opt:
        rows = opt["validation_targets"]
        if not isinstance(rows, list) or not rows or not all(
            isinstance(row, dict) for row in rows
        ):
            raise ValueError("Require a nonempty list of validation target records")
    freeze = opt.get("freeze", [])
    if not isinstance(freeze, list) or any(
        not isinstance(key, str) or not key.strip() for key in freeze
    ):
        raise ValueError("freeze expects a list of parameter prefixes")
    if not params["is_finetune"] and (
        freeze or "distill_weight" in opt or "anchor_weight" in opt
    ):
        raise ValueError("Freezing, anchoring and distillation require a parent model")
    if "history_size" in opt or "replay_ratio" in opt:
        n = opt.get("history_size")
        ratio = opt.get("replay_ratio", "auto")
        if (type(n) is not int or n < 1 or "replay_frames" in opt
                or not {"replay_weight", "distill_weight"} & opt.keys()
                or (ratio != "auto" and (
                    type(ratio) not in (float, int) or not 0 < ratio <= 1
                ))):
            raise ValueError(
                "Automatic replay requires a positive history_size, replay "
                "or distillation weight, no replay_frames and replay_ratio "
                "of auto or (0, 1]"
            )
        # Historical frames must come exclusively from the training split.
        params["check_duplicates"] = params["check_leakage"] = True
        return
    replay = opt.get("replay_frames", [])
    if (not isinstance(replay, list)
            or any(type(i) is not int or i < 0 for i in replay)
            or len(set(replay)) != len(replay)
            or bool(replay) != bool({"replay_weight", "distill_weight"} & opt.keys())):
        raise ValueError(
            "Use unique replay_frames and a replay_weight or distill_weight"
        )


def resolve_train_params(raw_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitizes, validates, and completes training configuration parameters.
    """
    params = {
        TRAIN_ALIASES.get(str(key).lower(), key): value
        for key, value in raw_params.items()
    }
    for key in ('energy_key', 'forces_key', 'ema_decay', 'amsgrad', 'weight_decay',
                'scheduler', 'lr_factor', 'scheduler_patience', 'eval_interval',
                'clip_grad', 'huber_delta', 'valid_batch_size', 'radial_type',
                'num_radial_basis'):
        if params.get(key) is None:
            params.pop(key, None)

    # 1. Potential Architecture & Task Mode
    potential_type = str(params.get("potential_type", "mace")).strip().lower()
    params["potential_type"] = potential_type

    from canvas.potentials.mlip.ml import ML_TYPES

    for key, default, choices in (
        ("field_balance", "fixed", ("fixed", "gradient")),
        ("unfreeze_layers", "none",
         ("none", "last_product", "last_interaction", "last_block")),
    ):
        value = str(params.get(key) or default).lower()
        if value not in choices or (potential_type != "mace_field" and value != default):
            raise ValueError(f"Invalid {key} for {potential_type}. Options: {choices}")
        if potential_type == "mace_field":
            params[key] = value
        else:
            params.pop(key, None)
    for prop in ("piezo", "born", "dielectric", "trend"):
        for option in ("weight", "scale"):
            key = f"{prop}_{option}"
            if params.get(key) is None:
                params.pop(key, None)
                continue
            if potential_type != "mace_field":
                raise ValueError(f"{key} requires potential_type=mace_field")
            value = float(params[key])
            if not math.isfinite(value) or value < 0 or (option == "scale" and not value):
                raise ValueError(f"Invalid {key}: weights >= 0, scales > 0")
            params[key] = value

    raw_pot_path = params.get("potential_path")
    if not raw_pot_path and (potential_type in ML_TYPES or potential_type == "mace_field"):
        raw_pot_path = params.get("potential_file")
        if potential_type != "nep" and raw_pot_path in (None, "", "mace_model.model"):
            raise ValueError(f"{potential_type} requires a local fine-tuning checkpoint")
    is_finetune = False
    resolved_pot_path = None

    if raw_pot_path not in (None, "", "none", "None", "null", False):
        p_path = Path(raw_pot_path).expanduser().resolve()
        if not p_path.is_file():
            raise FileNotFoundError(
                f"[Train Schema] Foundation model checkpoint specified for fine-tuning "
                f"was not found at: '{p_path}'"
            )
        resolved_pot_path = p_path
        is_finetune = True

    params["potential_path"] = resolved_pot_path
    params["is_finetune"] = is_finetune
    head = params.get("foundation_head")
    if head is not None:
        if not is_finetune or not isinstance(head, str) or not head.strip():
            raise ValueError("foundation_head requires a foundation model and a nonempty head name")
        params["foundation_head"] = head.strip()
    energies = params.get('reference_energies')
    if potential_type != "nep" and not is_finetune and energies is None:
        raise ValueError(
            'reference_energies (legacy E0s) is required for scratch training'
        )
    if energies is not None:
        params['E0s'] = energies

    # 2. Input Dataset Resolution
    raw_input = params.get("input_structure", None) or params.get("train_file", None)
    if not raw_input:
        raise ValueError(
            "[Train Schema] Missing mandatory training dataset. Please specify "
            "'input_structure' or 'train_file' pointing to an .extxyz dataset."
        )

    train_file = Path(raw_input).expanduser().resolve()
    if not train_file.is_file():
        raise FileNotFoundError(
            f"[Train Schema] Training dataset not found at: '{train_file}'"
        )
    params["train_file"] = train_file

    raw_valid = params.get("valid_file", None)
    if raw_valid not in (None, "", "none", "None"):
        valid_file = Path(raw_valid).expanduser().resolve()
        if not valid_file.is_file():
            raise FileNotFoundError(
                f"[Train Schema] Validation dataset not found at: '{valid_file}'"
            )
        params["valid_file"] = valid_file
        params["auto_split"] = False
    else:
        params["valid_file"] = None
        params["auto_split"] = bool(params.get("auto_split", True))

    valid_fraction = float(params.get("valid_fraction", params.get("split_ratio", 0.15)))
    if not (0.0 < valid_fraction < 1.0):
        valid_fraction = 0.15
    params["valid_fraction"] = valid_fraction
    cache = params.setdefault("geometry_cache_mb", 64)
    if type(cache) is not int or cache < 0 or (potential_type != "nep" and cache != 64):
        raise ValueError("geometry_cache_mb requires a nonnegative NEP cache size")
    size = params.setdefault("ensemble_size", 1)
    if type(size) is not int or size < 1:
        raise ValueError("ensemble_size must be a positive integer")
    if size > 1 and potential_type != "nep":
        raise ValueError("Seed ensembles require NEP scratch training. Use explicit "
                         "checkpoints for inference or the MACE committee workflow.")
    if size > 1 and is_finetune:
        raise ValueError("Independent initialization requires NEP scratch training")
    for key in ("check_dataset", "check_duplicates", "min_distance", "max_force",
                "split_method", "test_fraction", "config_weights", "streaming", "check_leakage"):
        params.setdefault(key, DEFAULT_TRAIN_PARAMS[key])
    for key in ("min_distance", "max_force", "test_fraction"):
        if not math.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if params["split_method"] not in (
        "legacy", "random", "stratified", "trajectory", "parent", "strain_path", "family"
    ):
        raise ValueError("Unknown split_method. Choose legacy, random, stratified, "
                         "trajectory, parent, strain_path or family")
    if params["split_method"] in ("parent", "strain_path", "family"):
        params["check_leakage"] = True
    if params["test_fraction"]:
        if params.get("test_file") not in (None, "none", "") or (
            params["test_fraction"] + valid_fraction >= 1
        ):
            raise ValueError("test_fraction requires no test_file and a training share")
        if params["split_method"] == "legacy":
            params["split_method"] = "random"
    if params["split_method"] != "legacy":
        if not 0 < float(raw_params.get("valid_fraction", valid_fraction)) < 1:
            raise ValueError("Require 0 < valid_fraction < 1")
        params["check_duplicates"] = True
    if params["split_method"] != "legacy" and not params["auto_split"]:
        raise ValueError("Custom split_method needs auto_split and no valid_file")
    weights = params["config_weights"]
    if not isinstance(weights, dict) or any(
        type(v) not in (int, float) or not 0 < v < math.inf for v in weights.values()
    ):
        raise ValueError("Provide config_weights as a mapping of positive numbers")
    replay = params.get("multiheads_finetuning", False)
    if type(replay) is not bool:
        raise ValueError("multiheads_finetuning must be a boolean")
    field = potential_type == "mace_field"
    has_pt = any(params.get(key) for key in ("pt_train_file", "pt_valid_file"))
    if params.get("replay_weight") is not None:
        if (
            not field or not has_pt or isinstance(params["replay_weight"], bool)
            or not 0 < float(params["replay_weight"]) < math.inf
        ):
            raise ValueError(
                "replay_weight requires a positive MACE-Field replay weight and files"
            )
        params["replay_weight"] = float(params["replay_weight"])
    else:
        params.pop("replay_weight", None)
    if field and replay:
        if not has_pt and not params.get("additional_heads"):
            raise ValueError("Provide additional_heads or pt_train_file and pt_valid_file")
        if has_pt and (head == "pt_head" or params["unfreeze_layers"] == "none"):
            raise ValueError("Force replay requires a non-pt_head target and unfreeze_layers")
    elif replay:
        if potential_type != "mace" or not is_finetune or not head:
            raise ValueError("MACE replay requires potential_path and foundation_head")
        if energies not in (None, "foundation") or weights:
            raise ValueError("Replay requires foundation E0s and no config_weights")
        delta = float(params.get("huber_delta", 0.01))
        if not 0 < delta < math.inf:
            raise ValueError("huber_delta must be finite and positive")
        params["huber_delta"] = delta
    used = [params["train_file"], params["valid_file"], params.get("test_file")]
    for key in ("pt_train_file", "pt_valid_file"):
        raw = params.get(key)
        if not replay or (field and not has_pt):
            if raw not in (None, "", "none"):
                raise ValueError(f"{key} requires multiheads_finetuning=True")
            params.pop(key, None)
            continue
        if not raw:
            raise ValueError(f"Replay requires {key}")
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{key} not found: {path}")
        if any(f and Path(f).is_file() and path.samefile(f) for f in used):
            raise ValueError(f"Use an independent dataset for {key}")
        params[key] = path
        used.append(path)
    extra = resolve_head_files(params.get("additional_heads", {}), Path.cwd())
    if not field and any(not name.isidentifier() for name in extra):
        raise ValueError("Invalid MACE head name")
    if field and head in extra:
        raise ValueError("additional_heads repeats foundation_head")
    if extra and not replay:
        raise ValueError("additional_heads requires multiheads_finetuning=True")
    for name, files in extra.items():
        for key, value in files.items():
            path = Path(value)
            if not path.is_file():
                raise FileNotFoundError(f"{name}.{key} not found: {path}")
            if any(f and Path(f).is_file() and path.samefile(f) for f in used):
                raise ValueError(f"Use an independent dataset for {name}.{key}")
            used.append(path)
    params["additional_heads"] = extra
    params["shuffle"] = bool(params.get("shuffle", True))
    params["random_seed"] = int(params.get("random_seed", params.get("seed", 42)))

    # Checkpoint restart configuration
    params["resume_calc"] = bool(
        params.get(
            "resume_calc",
            params.get("restart_latest", params.get("restart", params.get("resume", False))),
        )
    )

    # 3. Hardware Acceleration & Numerical Precision
    device = str(params.get("compute_device", params.get("device", "cpu"))).strip().lower()
    if device in ("gpu", "cuda:0"):
        device = "cuda"
    params["compute_device"] = device

    from canvas.potentials.precision import resolve_dtype

    default = {"mace": "float32", "mace_field": "float64"}.get(potential_type, "auto")
    params["tensor_dtype"] = resolve_dtype(
        params.get("tensor_dtype", params.get("dtype", "auto")), default
    )

    params["output_prefix"] = str(params.get("output_prefix", "canvas")).strip()
    params["output_dir"] = Path(params.get("output_dir", "./train_output")).expanduser().resolve()

    # 4. Multi-Task Objective Loss Balancing
    if is_finetune:
        params["energy_weight"] = float(params.get("energy_weight", 5.0))
        params["forces_weight"] = float(params.get("forces_weight", 1000.0))
        params["stress_weight"] = float(params.get("stress_weight", 50.0))
    else:
        params["energy_weight"] = float(params.get("energy_weight", 10.0))
        params["forces_weight"] = float(params.get("forces_weight", 200.0))
        params["stress_weight"] = float(params.get("stress_weight", 10.0))

    params["compute_stress"] = bool(params.get("compute_stress", False))

    _resolve_test(params)
    if replay and params["auto_split"]:
        prefix = params["output_prefix"]
        if params["split_method"] != "legacy":
            prefix = prefix or "canvas"
        for suffix in ("dataset_train.extxyz", "dataset_valid.extxyz",
                       "dataset_test.extxyz", "dataset_partition.json"):
            name = f"{prefix}_{suffix}" if prefix else suffix
            if (params["output_dir"] / name).resolve() in used:
                raise ValueError(f"Dataset partition conflicts with {name}")

    # 5. Optimizer & Schedules
    default_epochs = 1 if potential_type == "mace_field" else (100 if is_finetune else 120)
    params["total_epochs"] = int(params.get("total_epochs", params.get("max_num_epochs", default_epochs)))
    params["batch_size"] = int(params.get("batch_size", 8))
    if potential_type == "mace":
        params["valid_batch_size"] = int(params.get("valid_batch_size", 10))
        if params["valid_batch_size"] < 1:
            raise ValueError("valid_batch_size must be positive")
    params["learning_rate"] = float(params.get("learning_rate", params.get("lr", 1e-4 if is_finetune else 0.005)))
    params["optimizer_type"] = str(params.get("optimizer_type", params.get("optimizer", "adamw"))).lower()
    params["early_stopping_patience"] = int(params.get("early_stopping_patience", params.get("patience", 25)))

    if (potential_type == "mace" and not is_finetune
            and params["optimizer_type"] in ("adam", "adamw")):
        params.setdefault("amsgrad", True)
        params.setdefault("weight_decay", 5e-7)
        params.setdefault("clip_grad", 10.0)

    if potential_type == "nep":
        if params.get("generations") is not None and "total_epochs" in raw_params:
            if params["generations"] != params["total_epochs"]:
                raise ValueError("Use only generations or total_epochs for SNES")
        _resolve_nep(params, is_finetune)
    elif any(params.get(k) is not None for k in
             ("lambda_1","lambda_2","snes_ranking","loss_type")):
        raise ValueError("NEP training controls require potential_type=nep")
    elif params["optimizer_type"] == "snes" or any(
        params.get(k) is not None for k in
        ("population_size", "population_batch", "initial_sigma", "generations")
    ):
        raise ValueError("SNES requires potential_type=nep")
    if potential_type in ML_TYPES:
        devices = ("cpu", "cuda") if potential_type == "nep" else ("cpu",)
        if potential_type != "nep" and not is_finetune:
            raise ValueError("ML fine-tuning requires a local model")
        if device not in devices:
            raise ValueError(f"{potential_type} fine-tuning requires {devices}")
        if not math.isfinite(params["learning_rate"]) or params["learning_rate"] <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if params["valid_file"] == params["train_file"]:
            raise ValueError("Use separate training and validation data")
        if params["early_stopping_patience"] < 1:
            raise ValueError("early_stopping_patience must be positive")
        if "clip_grad" in params and not (
            math.isfinite(params["clip_grad"]) and params["clip_grad"] > 0
        ):
            raise ValueError("clip_grad must be finite and positive")
        if params["optimizer_type"] not in ("adam", "adamw", "snes"):
            raise ValueError("Use Adam or AdamW, or SNES for NEP")
        if not params["auto_split"] and not params["valid_file"]:
            raise ValueError("Provide valid_file or set auto_split=True")
        if params["total_epochs"] < 1 or params["batch_size"] < 1:
            raise ValueError("total_epochs and batch_size must be positive")
        if any(params.get(key) for key in (
            "foundation_head", "ema",
            *(() if potential_type == "nep" else ("reference_energies", "scheduler")),
            "radial_type", "num_radial_basis", "huber_delta", "amsgrad",
        )):
            raise ValueError("MACE-specific options do not apply to ML fine-tuning")

    if potential_type == "mace_field":
        _resolve_field(params, raw_params, train_file, is_finetune, head)

    # 6. Equivariant Graph Representation
    params["cutoff_radius"] = float(params.get("cutoff_radius", params.get("r_max", 5.0)))
    params["interaction_layers"] = int(params.get("interaction_layers", params.get("num_interactions", 2)))
    params["channel_width"] = int(params.get("channel_width", params.get("num_channels", 64)))
    params["max_harmonic_l"] = int(params.get("max_harmonic_l", params.get("max_L", 1)))
    params["correlation_order"] = int(params.get("correlation_order", params.get("correlation", 2)))

    # -------------------------------------------------------------------------
    # Backward Compatibility Bridge for Legacy Training Engines & CLI
    # -------------------------------------------------------------------------
    params["epochs"] = params["total_epochs"]
    params["max_num_epochs"] = params["total_epochs"]
    params["lr"] = params["learning_rate"]
    params["optimizer"] = params["optimizer_type"]
    params["patience"] = params["early_stopping_patience"]
    params["seed"] = params["random_seed"]
    params["split_ratio"] = params["valid_fraction"]
    params["r_max"] = params["cutoff_radius"]
    params["rcut"] = params["cutoff_radius"]
    params["layers"] = params["interaction_layers"]
    params["num_interactions"] = params["interaction_layers"]
    params["channels"] = params["channel_width"]
    params["num_channels"] = params["channel_width"]
    params["max_L"] = params["max_harmonic_l"]
    params["correlation"] = params["correlation_order"]
    params["prefix"] = params["output_prefix"]
    params["restart"] = params["resume_calc"]
    params['restart_latest'] = params['resume_calc']
    params["resume"] = params["resume_calc"]

    _adaptive_options(params)
    if params.get("property_targets_file"):
        if (potential_type != "mace" or params.get("multiheads_finetuning")
                or params.get("auto_split") or params["tensor_dtype"] != "float64"):
            raise ValueError("Use float64 MACE, fixed splits and one training head")
        target_file = Path(params["property_targets_file"]).expanduser().resolve()
        if not target_file.is_file():
            raise FileNotFoundError(target_file)
        params["property_targets_file"] = target_file
    return params


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for model training.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="train", output_filename=output_filename, custom_specs=TRAIN_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "TRAIN_SPECS",
    "SPECS",
    "TRAIN_ALIASES",
    "DEFAULT_TRAIN_PARAMS",
    "resolve_train_params",
    "generate_template",
]
