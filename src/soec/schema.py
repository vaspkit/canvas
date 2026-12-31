"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.soec.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on lattice_dim, symmetry_prec, temperature_k, force_tol,
     max_iters, resume_calc, output_report, output_plot, etc., while retaining legacy aliases (dimension, symprec, fmax).
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Second-Order Elastic Constants (SOEC) Engine:
   - Evaluates 0 K static elastic stiffness C_ij tensors via Cauchy stress-strain
     or strain-energy relations with internal ionic relaxation.
   - Evaluates finite-temperature thermal stress-strain tensors via NVT Virial
     stress sampling and thermal expansion NPT equilibration.
   - Derives polycrystalline aggregates (Voigt, Reuss, Hill, VRH bounds).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "soec"
TASK_ALIASES = ('elastic', 'elasticity', 'c_ij')
TASK_DESCRIPTION: str = "Second-order elastic constants (SOEC) & polycrystalline moduli"

# ==============================================================================
# Canonical Parameter Specifications for Second-Order Elasticity (SOEC)
# ==============================================================================

SOEC_SPECS: List[ParamSpec] = [
    derivative_spec(TASK_NAME),
    # --------------------------------------------------------------------------
    # Category 1: Continuum Dimensionality & Core Calculation Formalism
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix",),
        section="SOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Prefix prepended to generated elasticity reports, logs, and figures.",
        is_path=True,
    ),
    ParamSpec(
        name="lattice_dim",
        default="3d",
        type=str,
        choices=["1d", "2d", "3d", "auto"],
        aliases=("dimension", "dim", "dim_type", "spatial_dim", "lattice_dimension"),
        section="SOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Spatial periodicity dimension: '1d' (wire/tube), '2d' (monolayer), '3d' (bulk), or 'auto'.",
    ),
    ParamSpec(
        name="periodic_axis",
        default="z",
        type=str,
        choices=["x", "y", "z"],
        aliases=("axis", "1d_axis", "periodic_direction"),
        section="SOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Axial periodic alignment direction for 1D systems ('x', 'y', or 'z'). [Active only when lattice_dim='1d'].",
    ),
    ParamSpec(
        name="soec_method",
        default="stress",
        type=str,
        choices=["stress", "energy"],
        aliases=("elastic_method", "method"),
        section="SOEC",
        category="1. Continuum Dimensionality & Formalism",
        description="Calculation formalism: 'stress' (Cauchy stress-strain) or 'energy' (strain-energy). [Active when temperature_k=0.0].",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Finite-Temperature Thermal Stress-Strain Sampling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="temperature_k",
        default=0.0,
        type=float,
        aliases=("soec_temperature", "temp_k", "temperature", "temp"),
        section="SOEC",
        category="2. Finite-Temperature Thermal Sampling",
        description="Evaluation temperature in Kelvin. T = 0.0 K triggers static optimization; T > 0.0 K triggers MD Virial sampling.",
    ),
    ParamSpec(
        name="thermal_npt_steps",
        default=2000,
        type=int,
        aliases=("npt_steps", "soec_npt_steps"),
        section="SOEC",
        category="2. Finite-Temperature Thermal Sampling",
        description="Number of NPT steps for lattice thermal expansion equilibration. [Active only when temperature_k > 0.0].",
    ),
    ParamSpec(
        name="thermal_nvt_steps",
        default=1500,
        type=int,
        aliases=("nvt_steps", "soec_nvt_steps"),
        section="SOEC",
        category="2. Finite-Temperature Thermal Sampling",
        description="Number of NVT Virial stress sampling steps per strained configuration. [Active only when temperature_k > 0.0].",
    ),
    ParamSpec(
        name="timestep_fs",
        default=1.0,
        type=float,
        aliases=("dt", "time_step"),
        section="SOEC",
        category="2. Finite-Temperature Thermal Sampling",
        description="Integration timestep in femtoseconds for MD sampling. [Active only when temperature_k > 0.0].",
    ),
    ParamSpec(
        name="discard_fraction",
        default=0.3,
        type=float,
        aliases=("equil_fraction", "discard_ratio"),
        section="SOEC",
        category="2. Finite-Temperature Thermal Sampling",
        description="Fraction of initial trajectory frames discarded as equilibration phase. [Active only when temperature_k > 0.0].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: 0 K Static Strain Sweeps & Ionic Relaxation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_atoms",
        default=True,
        type=bool,
        aliases=("soec_relax_atoms", "elastic_relax_atoms", "relax_positions"),
        section="SOEC",
        category="3. Static Strain Sweeps & Ionic Relaxation",
        description="Relax internal atomic positions at each strained configuration (relaxed-ion vs clamped-ion). [Active when temperature_k=0.0].",
    ),
    ParamSpec(
        name="auto_relax",
        default=True,
        type=bool,
        aliases=("soec_auto_relax", "elastic_auto_relax", "pre_relax"),
        section="SOEC",
        category="3. Static Strain Sweeps & Ionic Relaxation",
        description="Pre-relax undeformed structure to machine equilibrium before applying finite strains.",
    ),
    ParamSpec(
        name="strain_range",
        default=0.010,
        type=float,
        aliases=("soec_strain_range", "elastic_strain_range", "strain_max"),
        section="SOEC",
        category="3. Static Strain Sweeps & Ionic Relaxation",
        description="Maximum strain amplitude (+/- 0.010 corresponds to +/- 1.0% strain sweep).",
    ),
    ParamSpec(
        name="num_points",
        default=4,
        type=int,
        aliases=("soec_num_points", "elastic_num_points", "sample_points"),
        section="SOEC",
        category="3. Static Strain Sweeps & Ionic Relaxation",
        description="Number of strain sampling points along positive/negative deformation directions.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "ftol", "f_tol"),
        section="SOEC",
        category="3. Static Strain Sweeps & Ionic Relaxation",
        description="Atomic force convergence threshold for internal ionic relaxation (eV/Angstrom). [Active only when relax_atoms=True].",
    ),
    ParamSpec(
        name="max_iters",
        default=200,
        type=int,
        aliases=("maxiter", "max_steps"),
        section="SOEC",
        category="3. Static Strain Sweeps & Ionic Relaxation",
        description="Maximum relaxation iterations permitted per strained state. [Active only when relax_atoms=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Crystallographic Symmetry & Verification
    # --------------------------------------------------------------------------
    ParamSpec(
        name="symmetry_prec",
        default=1e-4,
        type=float,
        aliases=("symmetry_tolerance", "symprec", "sym_prec", "sym_tol", "symmetry_tol"),
        section="SOEC",
        category="4. Crystallographic Symmetry Precision",
        description="Distance precision in Angstroms for space group and point group identification.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Checkpoint Continuation & Output Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="SOEC",
        category="5. Checkpoint Continuation & Deliverables",
        description="Resume interrupted SOEC calculations from local checkpoint.json file.",
    ),
    ParamSpec(
        name="directional_analysis",
        default=True,
        type=bool,
        section="SOEC",
        category="5. Checkpoint Continuation & Output Deliverables",
        description="Report directional elasticity and acoustic modes for stable cells.",
    ),
    ParamSpec(
        name="section_plane",
        default="",
        type=str,
        section="SOEC",
        category="5. Checkpoint Continuation & Output Deliverables",
        description="Optional additional bulk Miller plane, e.g. '1 1 0'.",
    ),
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("output_soec_file", "output_elastic_file", "output_file", "report_file"),
        section="SOEC",
        category="5. Checkpoint Continuation & Deliverables",
        description="Custom destination path for formatted ASCII elasticity summary report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("output_soec_plot", "output_elastic_plot", "output_plot", "plot_file"),
        section="SOEC",
        category="5. Checkpoint Continuation & Deliverables",
        description="Custom destination path for diagnostic elasticity response PDF/PNG figure.",
        is_path=True,
    ),
]

SOEC_SPECS.extend(
    ParamSpec(name, default, type(default), section="SOEC", description=description)
    for name, default, description in (
        ("thermal_method", "stress_strain", "Use stress_strain or fluctuation."),
        ("thermal_temperatures", [], "Series of positive temperatures in K."),
        ("thermal_sample_interval", 1, "Stride in NVT production steps."),
        ("thermal_seed", 617, "Initial velocity and thermostat seed."),
    )
)

SPECS: List[ParamSpec] = SOEC_SPECS

DEFAULT_SOEC_PARAMS: Dict[str, Any] = specs_to_defaults(SOEC_SPECS)
SOEC_ALIASES: Dict[str, str] = specs_to_aliases(SOEC_SPECS)
DEFAULT_ELASTIC_PARAMS: Dict[str, Any] = DEFAULT_SOEC_PARAMS
ELASTIC_ALIASES: Dict[str, str] = SOEC_ALIASES
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in SOEC_SPECS}


def resolve_soec_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user-supplied dictionary parameters against canonical SOEC defaults,
    resolves shorthand aliases, and enforces deterministic runtime typing.
    """
    resolved = DEFAULT_SOEC_PARAMS.copy()
    if not user_params:
        return resolved

    for key, val in user_params.items():
        canonical = SOEC_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

        if canonical == "section_plane" and isinstance(val, (tuple, list)):
            val = " ".join(map(str, val))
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

    if not math.isfinite(resolved["temperature_k"]) or resolved["temperature_k"] < 0:
        raise ValueError("Use a finite nonnegative temperature_k.")
    temperatures = [float(t) for t in resolved["thermal_temperatures"]]
    if any(not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("Series temperatures must be finite and positive.")
    if len(set(temperatures)) != len(temperatures):
        raise ValueError("Duplicate series temperatures.")
    resolved["thermal_temperatures"] = temperatures
    if resolved["thermal_method"] not in ("stress_strain", "fluctuation"):
        raise ValueError("Unknown thermal_method.")
    if (resolved["thermal_npt_steps"] < 0 or resolved["thermal_nvt_steps"] < 1
            or resolved["thermal_sample_interval"] < 1 or resolved["thermal_seed"] < 0
            or not 0 <= resolved["discard_fraction"] < 1):
        raise ValueError("Invalid thermal sampling settings.")
    plane = resolved.get("section_plane")
    if plane:
        try:
            indices = [int(x) for x in plane.replace(",", " ").split()]
        except ValueError as exc:
            raise ValueError("Use section_plane = '1 1 0' with integer indices") from exc
        if len(indices) != 3 or not any(indices):
            raise ValueError("Use three Miller indices other than (0 0 0)")
        resolved["section_plane"] = " ".join(map(str, indices))

    # Backward compatibility bridge for elasticity tensor solvers
    if resolved["lattice_dim"] is not None:
        resolved["lattice_dim"] = str(resolved["lattice_dim"]).lower()
    resolved["dimension"] = resolved["lattice_dim"]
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


resolve_elastic_params = resolve_soec_params


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for SOEC calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="soec", output_filename=output_filename, custom_specs=SOEC_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "SOEC_SPECS",
    "SPECS",
    "DEFAULT_SOEC_PARAMS",
    "SOEC_ALIASES",
    "DEFAULT_ELASTIC_PARAMS",
    "ELASTIC_ALIASES",
    "resolve_soec_params",
    "resolve_elastic_params",
    "generate_template",
]