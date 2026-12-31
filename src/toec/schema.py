"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.toec.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on lattice_dim, symmetry_prec, strain_range, num_points,
     relax_atoms, force_tol, max_iters, resume_calc, output_report, output_plot, etc.
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Third-Order Nonlinear Elastic Constants (TOEC) Engine:
   - Evaluates third-order elastic stiffness C_ijk tensors via Cauchy stress-strain
     second derivatives or non-linear strain-energy fits.
   - Manages non-linear finite strain coupling and relaxed-ion versus clamped-ion effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "toec"
TASK_ALIASES = ('third_order_elastic', 'c_ijk', 'nonlinear_elastic')
TASK_DESCRIPTION: str = "Third-order nonlinear elastic constants (TOEC) tensor projection"

# ==============================================================================
# Canonical Parameter Specifications for Third-Order Elasticity (TOEC)
# ==============================================================================

TOEC_SPECS: List[ParamSpec] = [
    derivative_spec(TASK_NAME),
    # --------------------------------------------------------------------------
    # Category 1: Continuum Dimensionality & Calculation Formalism
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix",),
        section="TOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Prefix prepended to generated TOEC reports, logs, and figures.",
        is_path=True,
    ),
    ParamSpec(
        name="lattice_dim",
        default="3d",
        type=str,
        choices=["1d", "2d", "3d", "auto"],
        aliases=("dimension", "dim", "dim_type", "spatial_dim", "lattice_dimension"),
        section="TOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Spatial periodicity dimension: '1d' (wire/tube), '2d' (monolayer), '3d' (bulk), or 'auto'.",
    ),
    ParamSpec(
        name="periodic_axis",
        default="z",
        type=str,
        choices=["x", "y", "z"],
        aliases=("axis", "1d_axis", "periodic_direction"),
        section="TOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Axial periodic alignment direction for 1D systems ('x', 'y', or 'z'). [Active only when lattice_dim='1d'].",
    ),
    ParamSpec(
        name="toec_method",
        default="stress",
        type=str,
        choices=["stress", "energy"],
        aliases=("method", "elastic_method"),
        section="TOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Static calculation formalism: 'stress' (Cauchy stress-strain) or 'energy' (strain-energy).",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Non-Linear Finite Strain Sweeps & Ionic Relaxation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="strain_range",
        default=0.030,
        type=float,
        aliases=("toec_strain_range", "elastic_strain_range", "strain_max"),
        section="TOEC",
        category="2. Non-Linear Strain Sweeps & Ionic Relaxation",
        description="Maximum strain amplitude (+/- 0.030 corresponds to +/- 3.0% nonlinear strain sweep).",
    ),
    ParamSpec(
        name="num_points",
        default=6,
        type=int,
        aliases=("toec_num_points", "sample_points", "num_strains"),
        section="TOEC",
        category="2. Non-Linear Strain Sweeps & Ionic Relaxation",
        description="Number of strain sampling points along positive/negative deformation directions.",
    ),
    ParamSpec(
        name="relax_atoms",
        default=True,
        type=bool,
        aliases=("toec_relax_atoms", "relax_positions"),
        section="TOEC",
        category="2. Non-Linear Strain Sweeps & Ionic Relaxation",
        description="Relax internal atomic positions at each strained configuration (relaxed-ion vs clamped-ion).",
    ),
    ParamSpec(
        name="auto_relax",
        default=True,
        type=bool,
        aliases=("toec_auto_relax", "pre_relax"),
        section="TOEC",
        category="2. Non-Linear Strain Sweeps & Ionic Relaxation",
        description="Pre-relax undeformed structure to machine equilibrium before applying finite strains.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "ftol", "f_tol"),
        section="TOEC",
        category="2. Non-Linear Strain Sweeps & Ionic Relaxation",
        description="Atomic force convergence threshold for internal ionic relaxation (eV/Angstrom). [Active only when relax_atoms=True].",
    ),
    ParamSpec(
        name="max_iters",
        default=200,
        type=int,
        aliases=("maxiter", "max_steps"),
        section="TOEC",
        category="2. Non-Linear Strain Sweeps & Ionic Relaxation",
        description="Maximum relaxation iterations permitted per strained state. [Active only when relax_atoms=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Crystallographic Symmetry & Verification
    # --------------------------------------------------------------------------
    ParamSpec(
        name="symmetry_prec",
        default=1e-4,
        type=float,
        aliases=("symmetry_tolerance", "symprec", "sym_prec", "sym_tol", "symmetry_tol"),
        section="TOEC",
        category="3. Crystallographic Symmetry Precision",
        description="Distance precision in Angstroms for space group and point group identification.",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Checkpoint Continuation & Output Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="TOEC",
        category="4. Checkpoint Continuation & Deliverables",
        description="Resume interrupted TOEC calculations from local checkpoint.json file.",
    ),
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("output_toec_file", "output_file", "report_file"),
        section="TOEC",
        category="4. Checkpoint Continuation & Deliverables",
        description="Custom destination path for the formatted ASCII TOEC summary report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("output_toec_plot", "output_plot", "plot_file"),
        section="TOEC",
        category="4. Checkpoint Continuation & Deliverables",
        description="Custom destination path for the diagnostic TOEC response PDF/PNG figure.",
        is_path=True,
    ),
]

SPECS: List[ParamSpec] = TOEC_SPECS

DEFAULT_TOEC_PARAMS: Dict[str, Any] = specs_to_defaults(TOEC_SPECS)
TOEC_ALIASES: Dict[str, str] = specs_to_aliases(TOEC_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in TOEC_SPECS}


def resolve_toec_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user-supplied dictionary parameters against canonical TOEC defaults,
    resolves shorthand aliases, and enforces deterministic runtime typing.
    """
    resolved = DEFAULT_TOEC_PARAMS.copy()

    for key, val in (user_params or {}).items():
        canonical = TOEC_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

        if canonical in _SPEC_MAP:
            spec = _SPEC_MAP[canonical]
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                resolved[canonical] = None
            else:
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

    # Backward compatibility bridge for elasticity tensor solvers
    if resolved["lattice_dim"] is not None:
        resolved["lattice_dim"] = str(resolved["lattice_dim"]).lower()
    resolved["dimension"] = resolved["lattice_dim"]
    axis = str(resolved['periodic_axis']).lower()
    if axis not in ('x', 'y', 'z'):
        raise ValueError('periodic_axis must be x, y, or z')
    resolved['periodic_axis_1d'] = {'x': 0, 'y': 1, 'z': 2}[axis]
    resolved["dim"] = resolved["lattice_dim"]
    resolved["method"] = resolved.get("soec_method", resolved.get("toec_method"))
    resolved["symprec"] = resolved["symmetry_prec"]
    resolved["sym_prec"] = resolved["symmetry_prec"]
    resolved["fmax"] = resolved["force_tol"]
    resolved["max_steps"] = resolved["max_iters"]
    resolved["maxiter"] = resolved["max_iters"]
    resolved["strain_max"] = resolved["strain_range"]
    resolved["sample_points"] = resolved["num_points"]
    resolved["temperature"] = resolved.get("temperature_k", 0.0)
    resolved["temp"] = resolved.get("temperature_k", 0.0)

    resolved["derivative_method"] = requested_method(resolved)
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for TOEC calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="toec", output_filename=output_filename, custom_specs=TOEC_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "TOEC_SPECS",
    "SPECS",
    "DEFAULT_TOEC_PARAMS",
    "TOEC_ALIASES",
    "resolve_toec_params",
    "generate_template",
]
