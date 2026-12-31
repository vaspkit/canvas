"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.relax.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Enforces uniform 'word1_word2' naming (force_tol, stress_tol, symmetry_tol,
     target_pressure, external_stress, cell_filter, preserve_symmetry, max_step,
     relax_steps, print_interval, traj_interval) while maintaining backward aliases.
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Coupled Geometry Relaxation & Logarithmic Strain Objective Function:
   - Under an external hydrostatic pressure (target_pressure) or an anisotropic
     Cauchy stress tensor (external_stress), structural relaxation minimizes
     the generalized thermodynamic enthalpy:
         H(S, epsilon) = E(S, epsilon) + P_ext * V(epsilon) - V_0 * Tr(sigma_ext @ epsilon)
   - Supports both direct 9-DOF lattice optimization ('direct') and rotation-free
     6-DOF logarithmic Frechet strain filtering ('frechet').
   - Enforces space-group symmetry conservation along the relaxation pathway when
     preserve_symmetry=True within Cartesian tolerance symmetry_tol.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from canvas.io.logger import resolve_output_logfile
from canvas.io.risk import resolve_risk, risk_specs
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)
from canvas.settings import DEFAULT_RELAXED_STRUCTURE

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "relax"
TASK_ALIASES = ('opt', 'relaxation', 'geometry_optimization')
TASK_DESCRIPTION: str = "Atomic coordinate and flexible cell geometry optimization"

# ==============================================================================
# Canonical Parameter Specifications for Structural Relaxation
# ==============================================================================

RELAX_SPECS: List[ParamSpec] = [
    *risk_specs("RELAX"),
    ParamSpec("checkpoint_file", None, str, section="RELAX", is_path=True,
              description="Recovery journal for risk pauses (checkpoint.json)."),
    # --------------------------------------------------------------------------
    # Category 1: Optimization Solver & Preconditioning Algorithms
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="relax",
        type=str,
        aliases=("prefix",),
        section="RELAX",
        category="1. Optimization Solver & Preconditioning",
        description="Prefix prepended to generated logs, trajectory files, and diagnostic plots.",
        is_path=True,
    ),
    ParamSpec(
        name="optimizer_type",
        default="lbfgs",
        type=str,
        choices=["lbfgs", "cg", "sd", "fire", "quickmin", "precon_fire"],
        aliases=(
            "optimizer",
            "opt",
            "opt_type",
            "algorithm",
            "algo",
            "relax_algo",
            "relax_optimizer",
            "solver",
            "minimizer",
        ),
        section="RELAX",
        category="1. Optimization Solver & Preconditioning",
        description="Minimization algorithm: 'lbfgs', 'cg', 'sd', 'fire', 'quickmin', or 'precon_fire'.",
    ),
    ParamSpec(
        name="precon_type",
        default="none",
        type=str,
        choices=["none", "exp"],
        aliases=("precon", "preconditioner", "precon_method", "precon_scheme"),
        section="RELAX",
        category="1. Optimization Solver & Preconditioning",
        description="Structural preconditioner metric: 'none' or 'exp' (exponential graph-Laplacian metric).",
    ),
    ParamSpec(
        name="cell_filter",
        default="frechet",
        type=str,
        choices=["frechet", "direct"],
        aliases=("filter", "filter_type", "strain_filter", "cell_parametrization"),
        section="RELAX",
        category="1. Optimization Solver & Preconditioning",
        description="Cell parameterization scheme: 'frechet' (6-DOF logarithmic strain) or 'direct' (9-DOF lattice). [Active only when relax_cell=True].",
    ),
    ParamSpec(
        name="sd_steps",
        default=0,
        type=int,
        aliases=("pre_sd_steps", "pre_steps", "debump_steps", "descent_steps"),
        section="RELAX",
        category="1. Optimization Solver & Preconditioning",
        description="Initial steepest descent steps to remove steric overlap before quasi-Newton search.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Degrees of Freedom, Symmetry & Deformation Constraints
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_mode",
        default="both",
        type=str,
        choices=["both", "positions", "cell", "lattice"],
        aliases=("mode", "opt_mode", "relaxation_mode"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Degrees of freedom to relax: 'both' (ions + cell), 'positions' (clamped cell), or 'cell'.",
    ),
    ParamSpec(
        name="relax_cell",
        default=True,
        type=bool,
        aliases=("cell", "opt_cell", "relax_lattice"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Allow unit cell lattice vectors to deform and relax. [Active only when relax_mode in ('both', 'cell')].",
    ),
    ParamSpec(
        name="relax_atoms",
        default=True,
        type=bool,
        aliases=("atoms", "opt_atoms", "positions", "relax_positions"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Allow internal atomic coordinates to relax. [Active only when relax_mode in ('both', 'positions')].",
    ),
    ParamSpec(
        name="relax_axes",
        default="xyz",
        type=str,
        choices=["xyz", "xy", "z", "x", "y"],
        aliases=("axes", "deform_axes"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Coordinate axes along which cell deformation is allowed. [Active only when relax_cell=True].",
    ),
    ParamSpec(
        name="fix_volume",
        default=False,
        type=bool,
        aliases=("constant_volume", "isochoric"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Constrain unit cell volume to remain invariant during lattice shape relaxation. [Active only when relax_cell=True].",
    ),
    ParamSpec(
        name="preserve_symmetry",
        default=False,
        type=bool,
        aliases=("keep_symmetry", "symmetrize", "fix_symmetry", "use_symmetry"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Project atomic forces and virial stresses onto the initial crystal space-group symmetry.",
    ),
    ParamSpec(
        name="symmetry_tol",
        default=1e-3,
        type=float,
        aliases=("symprec", "sym_tol", "symmetry_tolerance"),
        section="RELAX",
        category="2. Degrees of Freedom & Constraints",
        description="Cartesian distance tolerance (Angstrom) for crystallographic symmetry detection. [Active only when preserve_symmetry=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Convergence Criteria & Thermodynamic Targets
    # --------------------------------------------------------------------------
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "tol", "force_tolerance"),
        section="RELAX",
        category="3. Convergence Criteria & Thermodynamics",
        description="Maximum residual atomic force convergence criterion (eV/Angstrom).",
    ),
    ParamSpec(
        name="in_plane_stress_tol", default=None, type=float, section="RELAX",
        description="Optional surface stress convergence threshold for 2D cells (N/m).",
    ),
    ParamSpec(
        name="axial_force_tol", default=None, type=float, section="RELAX",
        description="Optional axial force convergence threshold for 1D cells (nN).",
    ),
    ParamSpec(
        name="stress_tol",
        default=0.01,
        type=float,
        aliases=("pressure_tol", "stress_tolerance"),
        section="RELAX",
        category="3. Convergence Criteria & Thermodynamics",
        description="Maximum residual Cauchy stress deviation criterion from target stress (GPa). [Active only when relax_cell=True].",
    ),
    ParamSpec(
        name="target_pressure",
        default=0.0,
        type=float,
        aliases=("target_p", "pressure", "p_ext", "hydrostatic_pressure", "pressure_gpa"),
        section="RELAX",
        category="3. Convergence Criteria & Thermodynamics",
        description="Target external isotropic hydrostatic pressure applied to the lattice (GPa). [Active only when relax_cell=True].",
    ),
    ParamSpec(
        name="external_stress",
        default=None,
        type=list,
        aliases=("stress_tensor", "target_stress", "ext_stress", "voigt_stress"),
        section="RELAX",
        category="3. Convergence Criteria & Thermodynamics",
        description="Anisotropic external stress tensor [s_xx, s_yy, s_zz, s_yz, s_xz, s_xy] in GPa (overrides target_pressure if set).",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Numerical Iterations, Trust Region & Line Search Controls
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_steps",
        default=200,
        type=int,
        aliases=("max_iters", "maxiter", "max_steps", "nsteps", "max_iterations"),
        section="RELAX",
        category="4. Numerical Iterations & Line Search",
        description="Maximum optimizer iterations permitted before terminating.",
    ),
    ParamSpec(
        name="max_step",
        default=0.20,
        type=float,
        aliases=("max_displacement", "trust_radius", "step_cap", "max_dr"),
        section="RELAX",
        category="4. Numerical Iterations & Line Search",
        description="Maximum allowed atomic displacement norm per iteration step (Angstrom).",
    ),
    ParamSpec(
        name="grad_tol",
        default=1e-6,
        type=float,
        aliases=("gtol",),
        section="RELAX",
        category="4. Numerical Iterations & Line Search",
        description="Projected gradient norm convergence threshold for L-BFGS line search. [Active only when optimizer_type='lbfgs'].",
    ),
    ParamSpec(
        name="lbfgs_factor",
        default=10.0,
        type=float,
        aliases=("factr", "energy_factor", "conv_factor", "lbfgs_factr"),
        section="RELAX",
        category="4. Numerical Iterations & Line Search",
        description="L-BFGS stopping factor controlling relative energy decrease precision. [Active only when optimizer_type='lbfgs'].",
    ),
    ParamSpec(
        name="print_interval",
        default=1,
        type=int,
        aliases=("nprint", "dump_interval", "log_interval"),
        section="RELAX",
        category="4. Numerical Iterations & Line Search",
        description="Cadence of stdout terminal progress reporting in optimizer iterations.",
    ),
    ParamSpec(
        name="traj_interval",
        default=1,
        type=int,
        aliases=("ntraj", "trajectory_interval"),
        section="RELAX",
        category="4. Numerical Iterations & Line Search",
        description="Cadence of structural snapshot writes to the relaxation trajectory file.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Destination Artifacts & Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_structure",
        default=DEFAULT_RELAXED_STRUCTURE,
        type=str,
        aliases=("output_file", "relaxed_poscar", "relaxed_structure"),
        section="RELAX",
        category="5. Destination Artifacts & Deliverables",
        description="Destination path for the final relaxed equilibrium structure (e.g., POSCAR_relaxed).",
        is_path=True,
    ),
    ParamSpec(
        name="output_trajectory",
        default="trajectory.extxyz",
        type=str,
        aliases=(
            "output_traj",
            "output_trajectory_file",
            "trajectory_file",
            "traj_file",
            "trajectory",
            "traj",
        ),
        section="RELAX",
        category="5. Destination Artifacts & Deliverables",
        description="Destination path for the multi-frame relaxation trajectory movie file.",
    ),
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=(
            "output_relax_report",
            "relax_report",
            "report_file",
            "opt_report",
        ),
        section="RELAX",
        category="5. Destination Artifacts & Deliverables",
        description="Destination path for the ASCII relaxation summary report (auto-derived if None).",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=(
            "output_relax_plot",
            "relax_plot",
            "plot_file",
            "opt_plot",
            "figure_file",
        ),
        section="RELAX",
        category="5. Destination Artifacts & Deliverables",
        description="Destination path for the energy/force convergence diagnostic PDF curve (auto-derived if None).",
        is_path=True,
    ),

    ParamSpec(name="min_distance", default=0.5, type=float, section="RELAX",
              description="Minimum allowed pair/self-image distance in Angstrom; invalid trial steps backtrack."),
    ParamSpec(name="relax_method", aliases=("quench_strategy",), default="single", type=str,
              choices=["single", "fire_lbfgs"], section="RELAX",
              description="Relaxation method: single uses optimizer_type; fire_lbfgs combines FIRE and guarded L-BFGS."),
    ParamSpec(name="fire_steps", default=50, type=int, section="RELAX",
              description="Maximum FIRE warm-up/recovery steps within the total iteration budget."),
    ParamSpec(name="fire_fmax", aliases=("switch_force_tol",), default=0.5, type=float, section="RELAX",
              description="Atomic force threshold (eV/Angstrom) for leaving FIRE warm-up."),
    ParamSpec(name="relax_restarts", aliases=("max_restarts",), default=1, type=int, section="RELAX",
              description="Maximum recovery attempts for fire_lbfgs; no extra total iterations."),
    ParamSpec(name="stall_window", default=20, type=int, section="RELAX",
              description="Accepted iterations used to detect stalled scaled force/stress residual."),
    ParamSpec(name="stall_relative_improvement", default=0.01, type=float, section="RELAX",
              description="Minimum relative residual improvement over a stall window."),
]

SPECS: List[ParamSpec] = RELAX_SPECS

DEFAULT_RELAX_PARAMS: Dict[str, Any] = specs_to_defaults(RELAX_SPECS)
RELAX_ALIASES: Dict[str, str] = specs_to_aliases(RELAX_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in RELAX_SPECS}


def resolve_relax_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against relaxation defaults, resolves aliases,
    enforces deterministic typing, and couples degree-of-freedom dependencies.
    """
    resolved = DEFAULT_RELAX_PARAMS.copy()
    if not user_params:
        user_params = {}

    for key, val in user_params.items():
        canonical = RELAX_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
        renamed_controls = {"relax_method", "relax_steps", "fire_fmax", "relax_restarts"}
        if canonical in renamed_controls and str(key).strip().lower() != canonical and canonical in user_params:
            continue
        if canonical in _SPEC_MAP:
            spec = _SPEC_MAP[canonical]
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")
                               and val.lower() not in (spec.choices or [])):
                resolved[canonical] = None
            elif spec.type == list and isinstance(val, str):
                cleaned = val.strip("[]() ")
                if cleaned:
                    try:
                        parsed = ast.literal_eval(val)
                        resolved[canonical] = list(parsed) if isinstance(parsed, (list, tuple)) else [float(parsed)]
                    except Exception:
                        resolved[canonical] = [float(x.strip()) for x in cleaned.replace(",", " ").split() if x.strip()]
                else:
                    resolved[canonical] = None
            else:
                if canonical in ("fire_steps", "relax_restarts", "stall_window"):
                    number = float(val)
                    if not math.isfinite(number) or number != int(number):
                        raise ValueError(f"{canonical} must be an integer")
                resolved[canonical] = spec.cast(val)
        elif canonical in resolved:
            default_val = resolved[canonical]
            if isinstance(default_val, bool) and not isinstance(val, bool):
                resolved[canonical] = str(val).lower() in ("true", "1", "yes")
            elif isinstance(default_val, int) and not isinstance(val, int):
                resolved[canonical] = int(val)
            elif isinstance(default_val, float) and not isinstance(val, float):
                resolved[canonical] = float(val)
            else:
                resolved[canonical] = val
        else:
            resolved[canonical] = val

    # Resolve mode dependencies automatically
    mode = str(resolved.get("relax_mode", "both")).strip().lower()
    provided_keys = {
        RELAX_ALIASES.get(str(k).strip().lower(), str(k).strip().lower())
        for k in user_params.keys()
    }

    if "relax_cell" not in provided_keys:
        resolved["relax_cell"] = mode in ("both", "cell", "lattice")

    if "relax_atoms" not in provided_keys:
        resolved["relax_atoms"] = mode in ("both", "positions")

    # Normalize cell_filter choice
    c_filt = str(resolved.get("cell_filter", "frechet")).strip().lower()
    if c_filt not in ("frechet", "direct"):
        c_filt = "frechet"
    resolved["cell_filter"] = c_filt

    # Validate external_stress if provided
    ext_s = resolved.get("external_stress")
    if ext_s is not None:
        import numpy as np
        arr = np.asarray(ext_s, dtype=float).flatten()
        if arr.size not in (6, 9):
            raise ValueError(
                f"[Relax Schema] 'external_stress' must have 6 (Voigt) or 9 (3x3) elements (got {arr.size})."
            )
        resolved["external_stress"] = arr.tolist()

    for key in ("in_plane_stress_tol", "axial_force_tol"):
        value = resolved[key]
        if isinstance(value, str) and value.strip().lower() in ("none", "null"):
            value = None
        if value is not None:
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{key} must be finite and positive.")
        resolved[key] = value
    physical_tolerances = (resolved["in_plane_stress_tol"], resolved["axial_force_tol"])
    if all(value is not None for value in physical_tolerances):
        raise ValueError("Specify only one low-dimensional cell tolerance.")
    if any(value is not None for value in physical_tolerances) and (
        not resolved["relax_cell"] or resolved["fix_volume"]
        or resolved["target_pressure"] != 0 or ext_s is not None
    ):
        raise ValueError(
            "Low-dimensional cell tolerances require variable-cell relaxation "
            "at zero external load without a fixed-volume constraint."
        )

    # Boundary verifications
    if resolved["force_tol"] <= 0.0:
        raise ValueError(
            f"[Relax Schema] Parameter 'force_tol' must be strictly positive (got {resolved['force_tol']})."
        )
    if resolved["stress_tol"] <= 0.0:
        raise ValueError(
            f"[Relax Schema] Parameter 'stress_tol' must be strictly positive (got {resolved['stress_tol']})."
        )
    if resolved["symmetry_tol"] <= 0.0:
        raise ValueError(
            f"[Relax Schema] Parameter 'symmetry_tol' must be strictly positive (got {resolved['symmetry_tol']})."
        )
    if resolved["max_step"] <= 0.0:
        raise ValueError(
            f"[Relax Schema] Parameter 'max_step' must be strictly positive (got {resolved['max_step']})."
        )
    if resolved["relax_steps"] < 1:
        raise ValueError(
            f"[Relax Schema] Parameter 'relax_steps' must be >= 1 (got {resolved['relax_steps']})."
        )
    if resolved["lbfgs_factor"] <= 0.0:
        raise ValueError(
            f"[Relax Schema] Parameter 'lbfgs_factor' must be strictly positive (got {resolved['lbfgs_factor']})."
        )

    if not math.isfinite(resolved["min_distance"]) or resolved["min_distance"] <= 0:
        raise ValueError("min_distance must be finite and positive")

    # Validate staged optimization controls without changing the legacy default.
    if resolved["relax_method"] not in ("single", "fire_lbfgs"):
        raise ValueError("relax_method must be single or fire_lbfgs")
    for key, lower in (("fire_steps", 1), ("relax_restarts", 0), ("stall_window", 2)):
        value = resolved[key]
        if value is None or not math.isfinite(float(value)) or float(value) != int(value) or int(value) < lower:
            raise ValueError(f"{key} must be an integer >= {lower}")
        resolved[key] = int(value)
    if not math.isfinite(resolved["fire_fmax"]) or resolved["fire_fmax"] <= 0:
        raise ValueError("fire_fmax must be finite and positive")
    if not math.isfinite(resolved["stall_relative_improvement"]) or not 0 <= resolved["stall_relative_improvement"] < 1:
        raise ValueError("stall_relative_improvement must be in [0, 1)")

    # Legacy parameter keys remain available to existing Python callers.
    resolved["quench_strategy"] = resolved["relax_method"]
    resolved["switch_force_tol"] = resolved["fire_fmax"]
    resolved["max_restarts"] = resolved["relax_restarts"]
    resolved["max_iters"] = resolved["relax_steps"]

    # Backward compatibility bridge for legacy relax engines & optimizers
    resolved["fmax"] = resolved["force_tol"]
    resolved["ftol"] = resolved["force_tol"]
    resolved["symprec"] = resolved["symmetry_tol"]
    resolved["max_steps"] = resolved["relax_steps"]
    resolved["maxiter"] = resolved["relax_steps"]
    resolved["mode"] = resolved["relax_mode"]
    resolved["filter"] = resolved["cell_filter"]
    resolved["filter_type"] = resolved["cell_filter"]

    resolved["log_interval"] = resolved["print_interval"]
    resolved["dump_interval"] = resolved["print_interval"]
    resolved["trajectory_interval"] = resolved["traj_interval"]

    resolved["output_logfile"] = resolve_output_logfile({
        **resolved,
        "output_prefix": (
            resolved["output_prefix"] if "output_prefix" in provided_keys else None
        ),
    })
    resolve_risk(resolved)
    if "resume_calc" not in resolved and "resume" in resolved:
        resolved["resume_calc"] = resolved["resume"]
    if resolved["checkpoint_file"] is None:
        resolved.pop("checkpoint_file")
        if resolved.get("risk_action") == "pause" or (
            "risk_action" in resolved and resolved.get("resume_calc")
        ):
            resolved["checkpoint_file"] = "checkpoint.json"
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for structural relaxation.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="relax", output_filename=output_filename, custom_specs=RELAX_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "RELAX_SPECS",
    "SPECS",
    "RELAX_ALIASES",
    "DEFAULT_RELAX_PARAMS",
    "resolve_relax_params",
    "generate_template",
]