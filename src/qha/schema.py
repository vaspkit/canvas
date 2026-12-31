"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.qha.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on eos_model, strain_range, num_volumes, relax_atoms, force_tol,
     supercell_matrix, qpoint_mesh, temp_min, temp_max, temp_step, output_report, output_plot, etc.
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Quasi-Harmonic Approximation (QHA) Thermodynamics:
   - Evaluates volume-dependent harmonic phonon free energy curves F(V, T).
   - Inverts the Helmholtz free energy surface F(V, T) via analytical EOS fitting.
   - Computes finite-temperature thermal expansion alpha(T), equilibrium volume V(T),
     isothermal/adiabatic bulk moduli, heat capacity at constant pressure C_p(T),
     and thermodynamic Grüneisen parameters.
"""

from __future__ import annotations

import numpy as np

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

from canvas.potentials.derivatives import derivative_spec, requested_method

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "qha"
TASK_ALIASES = ('quasiharmonic', 'quasi_harmonic', 'thermal_expansion')
TASK_DESCRIPTION: str = "Quasi-Harmonic Approximation (free energy, thermal expansion, Cv)"

# ==============================================================================
# Canonical Parameter Specifications for Quasi-Harmonic Approximation (QHA)
# ==============================================================================

QHA_SPECS: List[ParamSpec] = [
    derivative_spec(TASK_NAME),
    # --------------------------------------------------------------------------
    # Category 1: Analytical Model & Volumetric Strain Sampling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="qha",
        type=str,
        aliases=("prefix",),
        section="QHA",
        category="1. Analytical Model & Volumetric Sampling",
        description="Prefix prepended to generated thermodynamic tables, reports, and PDF figures.",
        is_path=True,
    ),
    ParamSpec(
        name="eos_model",
        default="bm3",
        type=str,
        choices=["bm3", "vinet", "murnaghan", "bm4", "poirier_tarantola"],
        aliases=("eos", "model", "eos_type"),
        section="QHA",
        category="1. Analytical Model & Volumetric Sampling",
        description="Analytical Equation of State (EOS) formulation used for F(V, T) inversion.",
    ),
    ParamSpec(
        name="pressures_gpa",
        default=[],
        type=list,
        section="QHA",
        category="1. Analytical Model & Volumetric Sampling",
        description="Additional external pressures in GPa, with compression positive.",
    ),
    ParamSpec(
        name="strain_range",
        default=0.06,
        type=float,
        aliases=("vol_range", "volumetric_strain", "strain"),
        section="QHA",
        category="1. Analytical Model & Volumetric Sampling",
        description="Isotropic volumetric strain amplitude (+/- 0.06 corresponds to +/- 6.0% volume sweep).",
    ),
    ParamSpec(
        name="num_volumes",
        default=7,
        type=int,
        aliases=("n_volumes", "num_points", "vols", "npoints"),
        section="QHA",
        category="1. Analytical Model & Volumetric Sampling",
        description="Number of discrete volumetric strain knots sampled across the volume range.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Clamped-Volume Internal Ionic Relaxation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_atoms",
        default=True,
        type=bool,
        aliases=("relax_internal", "relax"),
        section="QHA",
        category="2. Clamped-Volume Internal Ionic Relaxation",
        description="Relax internal atomic coordinates at each fixed unit cell volume.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-3,
        type=float,
        aliases=("fmax", "tol", "ftol"),
        section="QHA",
        category="2. Clamped-Volume Internal Ionic Relaxation",
        description="Residual atomic force convergence threshold for clamped-cell relaxation (eV/Angstrom). [Active only when relax_atoms=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Phonon Brillouin-Zone Integration & Supercell Scaling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="supercell_matrix",
        default=[2, 2, 2],
        type=list,
        aliases=("supercell", "sc_matrix", "sc"),
        section="QHA",
        category="3. Phonon BZ Integration & Supercell",
        description="Supercell dimension scaling vector [n1, n2, n3] for force constant evaluation.",
    ),
    ParamSpec(
        name="qpoint_mesh",
        default=[16, 16, 16],
        type=list,
        aliases=("q_mesh", "qmesh", "kmesh", "kpoint_mesh"),
        section="QHA",
        category="3. Phonon BZ Integration & Supercell",
        description="Monkhorst-Pack q-point integration grid [q1, q2, q3] for phonon DOS evaluation.",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Finite-Temperature Thermodynamic Evaluation Window
    # --------------------------------------------------------------------------
    ParamSpec(
        name="temp_min",
        default=0.0,
        type=float,
        aliases=("t_min", "tstart", "temp_start"),
        section="QHA",
        category="4. Temperature Evaluation Window",
        description="Lower temperature boundary in Kelvin for thermodynamic integrations.",
    ),
    ParamSpec(
        name="temp_max",
        default=1000.0,
        type=float,
        aliases=("t_max", "tend", "t_final", "temp_end"),
        section="QHA",
        category="4. Temperature Evaluation Window",
        description="Upper temperature boundary in Kelvin for thermodynamic integrations.",
    ),
    ParamSpec(
        name="temp_step",
        default=10.0,
        type=float,
        aliases=("t_step", "dt", "tstep"),
        section="QHA",
        category="4. Temperature Evaluation Window",
        description="Temperature discretization increment Delta T in Kelvin.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Output Reports & Deliverable Figures
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("output_qha_report", "report_file", "output_file"),
        section="QHA",
        category="5. Output Reports & Deliverable Figures",
        description="Custom destination path for the formatted ASCII QHA summary report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("output_qha_plot", "plot_file", "output_plot"),
        section="QHA",
        category="5. Output Reports & Deliverable Figures",
        description="Custom destination path for the multi-panel summary PDF/PNG diagram.",
        is_path=True,
    ),
]

# Additional public controls consumed by the existing engine.
QHA_SPECS.extend(
    [
        ParamSpec(
            name="symmetry_prec",
            default=1e-5,
            type=float,
            section="QHA",
            description="Symmetry distance tolerance in Angstrom.",
        ),
        ParamSpec(
            name="mesh_symmetry",
            default=False,
            type=bool,
            section="QHA",
            description=(
                'Use certified spatial q-mesh orbits; unsafe points use '
                'full solutions.'
            ),
        ),
        ParamSpec(
            name="qpoint_shift",
            default=[0.0, 0.0, 0.0],
            type=list,
            section="QHA",
            description="Regular-grid offsets in grid-index units, each in [0, 1).",
        ),
        ParamSpec(
            name="displacement_symmetry",
            default=False,
            type=bool,
            section="QHA",
            description="Reduce central finite displacements using supercell symmetry.",
        ),
        ParamSpec(
            name="finite_disp",
            default=0.01,
            type=float,
            section="QHA",
            description="Finite displacement amplitude in Angstrom.",
            aliases=("disp_step",),
        ),
        ParamSpec(
            name="asr_type",
            default="simple",
            type=str,
            choices=["none", "simple", "reciprocal"],
            section="QHA",
            description="Acoustic sum-rule enforcement scheme.",
        ),
        ParamSpec(
            name="hermitian_tol",
            default=0.005,
            type=float,
            section="QHA",
            description="Dynamical-matrix Hermiticity tolerance.",
        ),
        ParamSpec(
            name="smearing_method",
            default="tetrahedron",
            type=str,
            section="QHA",
            description="Phonon DOS integration method.",
        ),
        ParamSpec(
            name="smearing_width",
            default=0.035,
            type=float,
            section="QHA",
            description="Phonon DOS broadening in THz.",
            aliases=("smearing",),
        ),
        ParamSpec(
            name="ref_anchors",
            default=None,
            type=dict,
            section="QHA",
            description="Optional experimental reference anchors for the report.",
        ),
    ]
)

SPECS: List[ParamSpec] = QHA_SPECS
DEFAULT_QHA_PARAMS: Dict[str, Any] = specs_to_defaults(QHA_SPECS)
QHA_ALIASES: Dict[str, str] = specs_to_aliases(QHA_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in QHA_SPECS}


def resolve_qha_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against QHA defaults, resolves shorthand aliases,
    standardizes model identifiers, and enforces physical boundaries.
    """
    resolved = {key: value.copy() if isinstance(value, list) else value
                for key, value in DEFAULT_QHA_PARAMS.items()}
    for key, val in (user_params or {}).items():
        canonical = QHA_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
        if canonical == "pressures_gpa":
            if isinstance(val, str):
                val = val.strip("[]() ").replace(",", " ").split()
            try:
                items = list(val) if np.ndim(val) > 0 else [val]
                values = np.asarray(items, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("[QHA Schema] pressures_gpa must be finite numbers.") from exc
            if (values.ndim != 1 or not np.all(np.isfinite(values))
                    or any(isinstance(item, (bool, np.bool_)) for item in items)):
                raise ValueError("[QHA Schema] pressures_gpa must be finite numbers.")
            resolved[canonical] = list(dict.fromkeys(values.tolist()))
        elif canonical in ("supercell_matrix", "qpoint_mesh"):
            if isinstance(val, str):
                val = val.strip("[]() ").replace(",", " ").split()
            values = np.asarray(val, dtype=float)
            if values.ndim == 0:
                values = np.repeat(values, 3)
            if (values.shape != (3,) or not np.all(np.isfinite(values))
                    or np.any(values <= 0) or np.any(values != np.rint(values))):
                raise ValueError(f"[QHA Schema] {canonical} must contain three positive integers.")
            resolved[canonical] = values.astype(int).tolist()
        elif canonical in _SPEC_MAP:
            spec = _SPEC_MAP[canonical]
            if val is None or (
                isinstance(val, str)
                and val.lower() in ("none", "null")
                and (spec.choices is None or val.lower() not in spec.choices)
            ):
                resolved[canonical] = None
            elif spec.type in (int, float):
                try:
                    number = float(val)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"[QHA Schema] Invalid numeric value for {canonical}.") from exc
                if not np.isfinite(number) or (spec.type is int and number != round(number)):
                    raise ValueError(f"[QHA Schema] Invalid numeric value for {canonical}.")
                resolved[canonical] = spec.type(number)
            else:
                resolved[canonical] = spec.cast(val)
        else:
            resolved[canonical] = val

    model = str(resolved["eos_model"]).strip().lower().replace("-", "_")
    if model not in _SPEC_MAP["eos_model"].choices:
        raise ValueError(f"[QHA Schema] Unsupported EOS model: {model!r}.")
    resolved["eos_model"] = model
    required = 5 if model == "bm4" else 4
    if resolved["num_volumes"] is None or resolved["num_volumes"] < required:
        raise ValueError(f"[QHA Schema] {model} requires at least {required} volume samples.")
    for key in ("strain_range", "force_tol", "temp_min", "temp_max", "temp_step"):
        if resolved[key] is None or not np.isfinite(resolved[key]):
            raise ValueError(f"[QHA Schema] {key} must be finite.")
    if not 0 < resolved["strain_range"] <= 0.30:
        raise ValueError("[QHA Schema] strain_range must be in (0, 0.30].")
    if resolved["force_tol"] <= 0:
        raise ValueError("[QHA Schema] force_tol must be positive.")
    if resolved["temp_min"] < 0 or resolved["temp_max"] <= resolved["temp_min"]:
        raise ValueError("[QHA Schema] Require 0 <= temp_min < temp_max.")
    step = resolved["temp_step"]
    if step <= 0 or step > resolved["temp_max"] - resolved["temp_min"]:
        raise ValueError("[QHA Schema] temp_step must produce at least two temperatures.")

    if (resolved["symmetry_prec"] is None
            or not np.isfinite(resolved["symmetry_prec"])
            or resolved["symmetry_prec"] <= 0):
        raise ValueError("[QHA Schema] symmetry_prec must be finite and positive.")

    # Backward compatibility bridge for QHA engines
    resolved["model"] = resolved["eos_model"]
    resolved['smearing'] = resolved['smearing_width']
    resolved["eos"] = resolved["eos_model"]
    resolved["vol_range"] = resolved["strain_range"]
    resolved["n_volumes"] = resolved["num_volumes"]
    resolved["num_points"] = resolved["num_volumes"]
    resolved["fmax"] = resolved["force_tol"]
    resolved["supercell"] = resolved["supercell_matrix"]
    resolved["sc"] = resolved["supercell_matrix"]
    resolved["qmesh"] = resolved["qpoint_mesh"]
    resolved["kmesh"] = resolved["qpoint_mesh"]
    resolved["t_min"] = resolved["temp_min"]
    resolved["t_max"] = resolved["temp_max"]
    resolved["t_step"] = resolved["temp_step"]
    resolved["dt"] = resolved["temp_step"]

    shift = np.asarray(resolved["qpoint_shift"], dtype=float)
    if (
        shift.shape != (3,)
        or not np.all(np.isfinite(shift))
        or np.any((shift < 0) | (shift >= 1))
    ):
        raise ValueError("qpoint_shift must contain three finite values in [0, 1).")
    resolved["qpoint_shift"] = shift.tolist()
    resolved["derivative_method"] = requested_method(resolved)
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Generates a self-documenting configuration manifest for Quasi-Harmonic calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="qha", output_filename=output_filename, custom_specs=QHA_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "QHA_SPECS",
    "SPECS",
    "DEFAULT_QHA_PARAMS",
    "QHA_ALIASES",
    "resolve_qha_params",
    "generate_template",
]
