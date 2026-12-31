r"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on image_count, climb_image, interp_method, force_tol,
     max_iters, print_interval, resume_calc, etc., while retaining full
     backward compatibility with legacy aliases (n_images, ci_neb, interpolation,
     climbing_image).
   - Categorizes parameters into 6 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Strict Compliance with AtomSelector (canvas.core.selector):
   - Integrates declarative string specifications (select_atoms, select_species,
     select_x_range, select_y_range, select_z_range) to allow selective ionic
     relaxation of active reaction centers while pinning substrate/spectator atoms.

4. Nudged Elastic Band (NEB) & Climbing-Image NEB (CI-NEB) Formulation:
   - Total force decomposition: F_i^{NEB} = F_i^{\perp} + F_i^{S\parallel}
   - Inverted saddle climb mode: F_{climb} = F_i^{true} - 2 * (F_i^{true} . tau) * tau
   - Non-linear Image-Dependent Pair Potential (IDPP) trajectory initialization
     respecting selective dynamics constraints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np

from canvas.io.values import normalize_selector_value as _normalize_selector_value

from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.risk import resolve_risk, risk_specs
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "neb"
TASK_ALIASES = ('ci_neb', 'climbing_image', 'transition_state')
TASK_DESCRIPTION: str = "Fixed-cell and solid-state NEB with optional climbing image"

# ==============================================================================
# Canonical Parameter Specifications for Nudged Elastic Band (NEB) Workflows
# ==============================================================================

CELL_DEFAULTS = {
    "variable_cell": False,
    "target_pressure": 0.0,
    "stress_tol": 0.01,
    "in_plane_stress_tol": 0.01,
    "max_strain_step": 0.02,
}

PREPARATION_SPECS = [
    ParamSpec(name=name, default="input", type=str, choices=["input", "auto"],
              section="NEB", category="Endpoint preparation",
              description=description)
    for name, description in (
        ("atom_mapping", "Preserve input order or match same-species atoms."),
        ("cell_mapping", "Preserve input basis or search periodic basis maps."),
    )
] + [
    ParamSpec(name=name, default=False, type=bool, section="NEB",
              category="Path validation", description=description)
    for name, description in (
        ("auto_relax", "Relax both endpoints before interpolating."),
        ("check_endpoints", "Require stationary endpoints before running."),
        ("check_initial_path", "Check initial images for short contacts."),
        ("check_saddle", "Inspect joint SSNEB endpoint and saddle curvatures."),
    )
] + [
    ParamSpec("min_distance_ratio", 0.7, float, section="NEB",
              description="Minimum contact relative to the closer endpoint pair."),
    ParamSpec("curvature_tol", 1e-4, float, section="NEB",
              description="Unresolved curvature threshold in eV/Å²."),
]

AUTO_SPECS = [
    ParamSpec("dyneb", False, bool, section="NEB",
              description="Hold locally converged images until reactivated."),
    ParamSpec("downhill_check", False, bool, section="NEB",
              description="Relax both signs of each unstable multi-CI mode."),
    ParamSpec("downhill_step", .05, float, section="NEB",
              description="Initial downhill displacement in band coordinates (Å)."),
    ParamSpec("downhill_steps", [], list, section="NEB",
              description="Additional distinct downhill amplitudes in Å."),
    ParamSpec("vibration_atoms", "", str, section="NEB",
              description="Multi-CI mode centers, one-based indices or species."),
    ParamSpec("vibration_workers", 1, int, section="NEB",
              description="CPU workers for fixed-cell Hessians only."),
    ParamSpec("cache_hessian", False, bool, section="NEB",
              description="Checkpoint completed central-difference pairs."),
    ParamSpec("vibration_radius", 0., float, section="NEB",
              description="Shell radius around vibration_atoms (Å)."),
    ParamSpec("wigner", False, bool, section="NEB",
              description="Report second-order tunneling factors for harmonic rates."),
    ParamSpec("vibration_masses", [], list, section="NEB",
              description="Optional isotope masses (amu) in path atom order."),
    ParamSpec("rate_model", "htst", str, choices=["htst", "vineyard"],
              section="NEB", description="Quantum HTST or classical Vineyard."),

    ParamSpec("multi_ci", False, bool, section="NEB",
              description="Refine and verify all resolved path peaks and minima."),
    ParamSpec("rate_temperatures", [], list, section="NEB",
              description="Positive temperatures (K) for multi-CI harmonic rates."),
    ParamSpec("auto_neb", False, bool, aliases=("autoneb",), section="NEB",
              description="Refine a converged band one image at a time."),
    ParamSpec("max_images", 11, int, section="NEB",
              description="Target interior image count for AutoNEB."),
    ParamSpec("space_energy_ratio", 0.5, float, section="NEB",
              description="Geometry versus energy gap decision threshold."),
    ParamSpec("saddle_prominence", 0., float, section="NEB",
              description="Minimum sampled peak prominence in eV per cell."),
]

NEB_SPECS: List[ParamSpec] = [
    *risk_specs("NEB"),
    ParamSpec("checkpoint_file", "checkpoint.json", str, section="NEB",
              is_path=True, description="Path to the band checkpoint."),
    derivative_spec(TASK_NAME),
    *AUTO_SPECS,
    *PREPARATION_SPECS,
    ParamSpec(
        name="variable_cell", default=CELL_DEFAULTS["variable_cell"],
        type=bool, section="NEB", category="Solid-state NEB",
        description="Optimize the cell and atoms jointly (SSNEB).",
    ),
    ParamSpec(
        name="target_pressure", default=CELL_DEFAULTS["target_pressure"],
        type=float, section="NEB", category="Solid-state NEB",
        description="Bulk hydrostatic pressure in GPa, positive for compression.",
    ),
    ParamSpec(
        name="stress_tol", default=CELL_DEFAULTS["stress_tol"],
        type=float, section="NEB", category="Solid-state NEB",
        description="Projected bulk cell tolerance in GPa.",
    ),
    ParamSpec(
        name="in_plane_stress_tol", default=CELL_DEFAULTS["in_plane_stress_tol"],
        type=float, section="NEB", category="Solid-state NEB",
        description="Projected slab stress tolerance in N/m.",
    ),
    ParamSpec(
        name="max_strain_step", default=CELL_DEFAULTS["max_strain_step"],
        type=float, section="NEB", category="Solid-state NEB",
        description="Maximum Frobenius norm of a log strain increment.",
    ),

    # --------------------------------------------------------------------------
    # Category 1: Boundary States & Band Discretization
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="neb",
        type=str,
        aliases=("prefix",),
        section="NEB",
        category="1. Boundary States & Band Discretization",
        description="Prefix prepended to generated path movie files, tables, reports, and energy profiles.",
        is_path=True,
    ),
    ParamSpec(
        name="final_structure",
        default="POSCAR_FS",
        type=object,
        aliases=("fs", "final_poscar", "final_state"),
        section="NEB",
        category="1. Boundary States & Band Discretization",
        description="Path to target final equilibrium structure file (POSCAR/CIF) or in-memory Structure object.",
        is_path=True,
    ),
    ParamSpec(
        name="image_count",
        default=7,
        type=int,
        aliases=("images", "n_images", "num_images", "nimages"),
        section="NEB",
        category="1. Boundary States & Band Discretization",
        description="Total number of intermediate discretized transition path replica images.",
    ),
    ParamSpec(
        name="use_mic",
        default=True,
        type=bool,
        aliases=("mic", "periodic_image"),
        section="NEB",
        category="1. Boundary States & Band Discretization",
        description="Enforce Minimum Image Convention (MIC) across periodic boundary conditions.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Path Interpolation & Coordinate Initialization
    # --------------------------------------------------------------------------
    ParamSpec(
        name="interp_method",
        default="idpp",
        type=str,
        choices=["idpp", "linear"],
        aliases=("interpolation", "interpolate", "path_init"),
        section="NEB",
        category="2. Path Interpolation & Initialization",
        description="Initial path interpolation algorithm: 'idpp' (Image-Dependent Pair Potential) or 'linear'.",
    ),
    ParamSpec(
        name="idpp_max_iters",
        default=300,
        type=int,
        aliases=("idpp_iters", "idpp_steps"),
        section="NEB",
        category="2. Path Interpolation & Initialization",
        description="Maximum iterations for Image-Dependent Pair Potential optimization. [Active only when interp_method='idpp'].",
    ),
    ParamSpec(
        name="idpp_step_size",
        default=0.05,
        type=float,
        section="NEB",
        category="2. Path Interpolation & Initialization",
        description="Legacy IDPP option accepted for compatibility. Current L-BFGS-B interpolation manages its own step length.",
    ),
    ParamSpec(
        name="idpp_tol",
        default=1e-4,
        type=float,
        section="NEB",
        category="2. Path Interpolation & Initialization",
        description="Gradient convergence tolerance for IDPP pair distance matching. [Active only when interp_method='idpp'].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Elastic Springs & Climbing Image (CI-NEB)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="spring_constant",
        default=5.0,
        type=float,
        aliases=("k_spring", "spring_k", "k", "spring"),
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Inter-image elastic spring force constant in eV/Angstrom^2.",
    ),
    ParamSpec(
        name="adaptive_springs",
        default=True,
        type=bool,
        aliases=("variable_springs",),
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Dynamically scale spring constants based on image energy relative to the barrier peak.",
    ),
    ParamSpec(
        name="spring_k_min",
        default=2.5,
        type=float,
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Lower bound for variable spring constants (eV/Angstrom^2). [Active only when adaptive_springs=True].",
    ),
    ParamSpec(
        name="spring_k_max",
        default=7.5,
        type=float,
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Upper bound for variable spring constants (eV/Angstrom^2). [Active only when adaptive_springs=True].",
    ),
    ParamSpec(
        name="climb_image",
        default=True,
        type=bool,
        aliases=("climbing_image", "ci_neb", "climb", "climbing"),
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Engage Climbing-Image NEB (CI-NEB) to rigorously converge the highest-energy image onto the saddle point.",
    ),
    ParamSpec(
        name="climb_threshold",
        default=0.20,
        type=float,
        aliases=("climb_force_tol",),
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Max perpendicular force threshold (eV/Angstrom) required to trigger climbing mode. [Active only when climb_image=True].",
    ),
    ParamSpec(
        name="climb_min_iters",
        default=15,
        type=int,
        aliases=("ci_delay_iters", "min_climb_iters"),
        section="NEB",
        category="3. Elastic Springs & Climbing Mode",
        description="Minimum warmup iterations before allowing fallback climbing mode activation. [Active only when climb_image=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Convergence Criteria & Numerical Optimizers
    # --------------------------------------------------------------------------
    ParamSpec(
        name="optimizer_type",
        default="fire",
        type=str,
        choices=["fire", "quickmin", "fire2", "lbfgs"],
        aliases=("optimizer", "opt_method", "algorithm", "method", "neb_method"),
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Path minimization algorithm: fire, quickmin, fire2 or lbfgs.",
    ),
    ParamSpec(
        name="force_tol",
        default=0.03,
        type=float,
        aliases=("fmax", "tol", "ftol"),
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Perpendicular atomic force convergence threshold for band images in eV/Angstrom.",
    ),
    ParamSpec(
        name="max_iters",
        default=300,
        type=int,
        aliases=("max_steps", "maxiter"),
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Maximum relaxation optimizer iterations permitted for band convergence.",
    ),
    ParamSpec(
        name="max_step",
        default=0.10,
        type=float,
        aliases=("maxstep", "step_max"),
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Maximum displacement cap (Angstrom) per atom per optimizer integration step.",
    ),
    ParamSpec(
        name="dt_init",
        default=0.10,
        type=float,
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Initial integration time step for FIRE/QuickMin optimizer.",
    ),
    ParamSpec(
        name="dt_max",
        default=0.40,
        type=float,
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Maximum integration time step ceiling for FIRE optimizer. [Active only when optimizer_type='fire'].",
    ),
    ParamSpec(
        name="dt_min",
        default=0.005,
        type=float,
        section="NEB",
        category="4. Convergence Criteria & Optimizers",
        description="Minimum integration time step floor for FIRE optimizer. [Active only when optimizer_type='fire'].",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Declarative AtomSelector Region & Species Constraints
    # --------------------------------------------------------------------------
    ParamSpec(
        name="select_atoms",
        default=None,
        type=str,
        aliases=("atoms", "target_atoms", "active_atoms", "mobile_atoms"),
        section="NEB",
        category="5. Selective Region & Species Constraints",
        description=(
            "Declarative AtomSelector expression (1-based ranges/indices/elements; ',' union, ';' multi-group) "
            "specifying mobile/active atoms along the NEB pathway (unselected atoms remain frozen)."
        ),
    ),
    ParamSpec(
        name="select_species",
        default=None,
        type=str,
        aliases=("species", "elements", "active_species"),
        section="NEB",
        category="5. Selective Region & Species Constraints",
        description="Specific chemical element species expression (e.g., 'Li, O') for selective NEB relaxation.",
    ),
    ParamSpec(
        name="select_x_range",
        default=None,
        type=str,
        aliases=("x_range",),
        section="NEB",
        category="5. Selective Region & Species Constraints",
        description="Real-space Cartesian X coordinate interval 'x_min, x_max' (Angstroms) for active NEB atoms.",
    ),
    ParamSpec(
        name="select_y_range",
        default=None,
        type=str,
        aliases=("y_range",),
        section="NEB",
        category="5. Selective Region & Species Constraints",
        description="Real-space Cartesian Y coordinate interval 'y_min, y_max' (Angstroms) for active NEB atoms.",
    ),
    ParamSpec(
        name="select_z_range",
        default=None,
        type=str,
        aliases=("z_range",),
        section="NEB",
        category="5. Selective Region & Species Constraints",
        description="Real-space Cartesian Z coordinate interval 'z_min, z_max' (Angstroms) for active NEB atoms.",
    ),

    # --------------------------------------------------------------------------
    # Category 6: Checkpointing, Vibrational Kinetics & Reporting Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Resume interrupted NEB band optimization from local checkpoint.json.",
    ),
    ParamSpec(
        name="run_vibrational",
        default=False,
        type=bool,
        aliases=("freq", "vibrational", "calc_freq", "htst"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Execute finite-difference normal-mode frequency & HTST kinetics analysis on the converged TS.",
    ),
    ParamSpec(
        name="vib_step_size",
        default=0.005,
        type=float,
        aliases=("delta_vib", "hessian_step"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Finite-difference Cartesian step size (Angstrom) for Hessian construction. [For vibrations or check_saddle].",
    ),
    ParamSpec(
        name="freq_cutoff_thz",
        default=0.15,
        type=float,
        aliases=("freq_cutoff",),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Frequency threshold (THz) for filtering acoustic/translational modes and auditing imaginary saddle modes.",
    ),
    ParamSpec(
        name="spline_method",
        default="hermite",
        type=str,
        choices=["hermite", "pchip"],
        aliases=("spline", "plot_spline"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Spline interpolation algorithm for MEP visualization: 'hermite' (force-guided) or 'pchip' (monotonic).",
    ),
    ParamSpec(
        name="print_interval",
        default=1,
        type=int,
        aliases=("log_interval", "nprint"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Stdout progress report cadence in optimizer iterations.",
    ),
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("report_file", "output_neb_file"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Custom destination path for the formatted 80-column NEB diagnostic summary report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("plot_file", "output_neb_plot"),
        section="NEB",
        category="6. Checkpointing, Kinetics & Deliverables",
        description="Custom destination path for the primary publication MEP figure (.pdf/.png).",
        is_path=True,
    ),
]

SPECS: List[ParamSpec] = NEB_SPECS

DEFAULT_NEB_PARAMS: Dict[str, Any] = specs_to_defaults(NEB_SPECS)
NEB_ALIASES: Dict[str, str] = specs_to_aliases(NEB_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in NEB_SPECS}

_SELECTOR_STR_KEYS = (
    "select_atoms",
    "select_species",
    "select_x_range",
    "select_y_range",
    "select_z_range",
)




def resolve_neb_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes and validates user input parameters against the canonical NEB schema,
    handling type casting, physical bounds verification, and legacy alias bridging.
    """
    params: Dict[str, Any] = DEFAULT_NEB_PARAMS.copy()
    if not user_params:
        user_params = {}

    for raw_key, raw_val in user_params.items():
        canonical_key = NEB_ALIASES.get(str(raw_key).strip().lower(), str(raw_key).strip().lower())

        if canonical_key in _SELECTOR_STR_KEYS:
            params[canonical_key] = _normalize_selector_value(raw_val)
            continue

        if canonical_key in _SPEC_MAP:
            spec = _SPEC_MAP[canonical_key]

            # Preserve in-memory Structure objects directly for final_structure
            if canonical_key == "final_structure":
                if hasattr(raw_val, "lattice") and hasattr(raw_val, "frac_coords"):
                    params[canonical_key] = raw_val
                    continue

            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip().lower() in ("none", "null")):
                params[canonical_key] = None
            else:
                if spec.type is object:
                    params[canonical_key] = raw_val
                else:
                    params[canonical_key] = spec.cast(raw_val)
        else:
            params[canonical_key] = raw_val

    # Nonfinite controls cannot define an optimizer step, spring or spectrum.
    for spec in NEB_SPECS:
        if (spec.type is float and params[spec.name] is not None
                and not np.isfinite(params[spec.name])):
            raise ValueError(f"[NEB Schema] '{spec.name}' must be finite.")

    for key in ("atom_mapping", "cell_mapping"):
        params[key] = str(params[key]).lower()
        if params[key] not in ("input", "auto"):
            raise ValueError(f"{key} must be input or auto")
    if not 0 < params["min_distance_ratio"] <= 1:
        raise ValueError("min_distance_ratio must be in (0, 1]")
    if params["multi_ci"] and not params["climb_image"]:
        raise ValueError("multi_ci requires climb_image=true")
    if params["check_saddle"] or params["multi_ci"]:
        if not params["multi_ci"] and (
            not params["variable_cell"] or not params["climb_image"]
        ):
            raise ValueError("check_saddle requires climbing-image SSNEB")
        if params["vib_step_size"] <= 0 or params["curvature_tol"] <= 0:
            raise ValueError("Use positive vib_step_size and curvature_tol")
    if params["variable_cell"]:
        if params["target_pressure"] is None:
            raise ValueError("SSNEB requires a numeric target_pressure")
        for key in ("stress_tol", "in_plane_stress_tol", "max_strain_step"):
            if params[key] is None or params[key] <= 0:
                raise ValueError(f"SSNEB requires positive {key}")
        if params["run_vibrational"]:
            raise ValueError("SSNEB requires run_vibrational=false (cell modes)")
    elif params.get("target_pressure"):
        raise ValueError("NEB target_pressure requires variable_cell=true")

    # Strict type casting and physical boundary verification
    params["image_count"] = int(params["image_count"])
    for spec in AUTO_SPECS:
        if params[spec.name] is None:
            raise ValueError(f"{spec.name} cannot be null")
    temps = [float(t) for t in params["rate_temperatures"]]
    if temps and not (params["multi_ci"] or params["downhill_check"]):
        raise ValueError("rate_temperatures requires multi_ci or downhill_check")
    if any(not np.isfinite(t) or t <= 0 for t in temps) or len(set(temps)) != len(temps):
        raise ValueError("Use unique, finite positive rate_temperatures in K")
    params["rate_temperatures"] = temps
    if (params["wigner"] or params["vibration_masses"]) and not temps:
        raise ValueError("Isotopes and Wigner factors require rate_temperatures")
    masses = np.asarray(params["vibration_masses"], float)
    if masses.ndim != 1 or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Use finite positive vibration_masses in amu")
    params["vibration_masses"] = masses.tolist()
    if params["rate_model"] not in ("htst", "vineyard"):
        raise ValueError("Unknown rate_model")
    if params["rate_model"] == "vineyard" and not temps:
        raise ValueError("Vineyard requires rate_temperatures")
    for name in ("downhill_step", "vibration_radius"):
        if not np.isfinite(params[name]) or params[name] < 0:
            raise ValueError(f"Invalid {name}")
    steps = np.asarray(params["downhill_steps"], float)
    if (steps.ndim != 1 or not np.isfinite(steps).all() or np.any(steps <= 0)
            or len(set(steps) | {params["downhill_step"]}) != len(steps) + 1):
        raise ValueError("Expected distinct positive finite downhill steps")
    if steps.size and not params["downhill_check"]:
        raise ValueError("downhill_steps requires downhill_check")
    params["downhill_steps"] = steps.tolist()
    if not params["downhill_step"]:
        raise ValueError("downhill_step must be positive")
    if params["vibration_workers"] < 1:
        raise ValueError("Positive vibration_workers required")
    if params["vibration_workers"] > 1 and params["variable_cell"]:
        raise ValueError("CPU Hessian workers require fixed cells")
    if (params["vibration_workers"] > 1 or params["cache_hessian"]) and not (
            params["multi_ci"] or params["downhill_check"] or params["check_saddle"]):
        raise ValueError("Enable stationary-point curvature analysis")
    if params["vibration_radius"] and not params["vibration_atoms"]:
        raise ValueError("vibration_radius requires vibration_atoms")
    if params["downhill_check"] and not params["climb_image"]:
        raise ValueError("Downhill checks require climbing images")
    if params["vibration_atoms"] and not (params["downhill_check"] or params["multi_ci"]):
        raise ValueError("Local vibration checks require multi_ci or downhill_check")
    if params["auto_neb"] and params["max_images"] <= params["image_count"]:
        raise ValueError("AutoNEB requires max_images > image_count (interior)")
    if params["space_energy_ratio"] < 0 or params["saddle_prominence"] < 0:
        raise ValueError("space_energy_ratio and saddle_prominence must be >= 0")
    if params["image_count"] < 1:
        raise ValueError(f"[NEB Schema] 'image_count' must be >= 1 (received: {params['image_count']}).")

    params["spring_constant"] = float(params["spring_constant"])
    if params["spring_constant"] <= 0.0:
        raise ValueError(f"[NEB Schema] 'spring_constant' must be > 0 (received: {params['spring_constant']}).")

    params["force_tol"] = float(params["force_tol"])
    if params["force_tol"] <= 0.0:
        raise ValueError(f"[NEB Schema] 'force_tol' must be > 0 (received: {params['force_tol']}).")

    params["max_step"] = float(params["max_step"])
    if params["max_step"] <= 0.0:
        raise ValueError(f"[NEB Schema] 'max_step' must be > 0 (received: {params['max_step']}).")

    params["max_iters"] = int(params["max_iters"])
    if params["max_iters"] < 1:
        raise ValueError(f"[NEB Schema] 'max_iters' must be >= 1 (received: {params['max_iters']}).")

    params["climb_image"] = bool(params["climb_image"])
    params["adaptive_springs"] = bool(params["adaptive_springs"])
    params["use_mic"] = bool(params["use_mic"])
    params["resume_calc"] = bool(params["resume_calc"])
    params["run_vibrational"] = bool(params["run_vibrational"])

    params["interp_method"] = str(params["interp_method"]).strip().lower()
    if params["interp_method"] in ("pair_potential",):
        params["interp_method"] = "idpp"
    elif params["interp_method"] in ("lerp",):
        params["interp_method"] = "linear"
    if params["interp_method"] not in ("linear", "idpp"):
        raise ValueError(
            f"[NEB Schema] Unsupported interp_method '{params['interp_method']}'. Choose 'idpp' or 'linear'."
        )

    params["optimizer_type"] = str(params["optimizer_type"]).strip().lower()
    if params["optimizer_type"] not in ("fire", "quickmin", "fire2", "lbfgs"):
        raise ValueError(
            f"[NEB Schema] Unsupported optimizer_type '{params['optimizer_type']}'. Choose fire, quickmin, fire2 or lbfgs."
        )

    params["spline_method"] = str(params["spline_method"]).strip().lower()
    if params["spline_method"] not in ("hermite", "pchip"):
        raise ValueError(
            f"[NEB Schema] Unsupported spline_method '{params['spline_method']}'. Choose 'hermite' or 'pchip'."
        )

    params["spring_k_min"] = float(params["spring_k_min"])
    params["spring_k_max"] = float(params["spring_k_max"])
    if params["spring_k_min"] <= 0.0 or params["spring_k_max"] < params["spring_k_min"]:
        raise ValueError(
            f"[NEB Schema] Invalid spring bounds: require 0 < spring_k_min <= spring_k_max "
            f"(received min={params['spring_k_min']}, max={params['spring_k_max']})."
        )

    params["dt_min"] = float(params["dt_min"])
    params["dt_max"] = float(params["dt_max"])
    params["dt_init"] = float(params["dt_init"])
    if not (0.0 < params["dt_min"] <= params["dt_init"] <= params["dt_max"]):
        raise ValueError(
            f"[NEB Schema] Invalid FIRE timestep ladder: require 0 < dt_min <= dt_init <= dt_max "
            f"(received min={params['dt_min']}, init={params['dt_init']}, max={params['dt_max']})."
        )

    # -------------------------------------------------------------------------
    # Comprehensive Backward Compatibility Bridge for NEBEngine & Legacy Callers
    # -------------------------------------------------------------------------
    params["images"] = params["image_count"]
    params["num_images"] = params["image_count"]
    params["n_images"] = params["image_count"]
    params["nimages"] = params["image_count"]

    params["climb"] = params["climb_image"]
    params["climbing"] = params["climb_image"]
    params["climbing_image"] = params["climb_image"]
    params["ci_neb"] = params["climb_image"]

    params["interpolation"] = params["interp_method"]
    params["interpolate"] = params["interp_method"]
    params["path_init"] = params["interp_method"]

    params["k"] = params["spring_constant"]
    params["spring"] = params["spring_constant"]
    params["spring_k"] = params["spring_constant"]
    params["k_spring"] = params["spring_constant"]

    params["fmax"] = params["force_tol"]
    params["ftol"] = params["force_tol"]
    params["tol"] = params["force_tol"]

    params["max_steps"] = params["max_iters"]
    params["maxiter"] = params["max_iters"]

    params["method"] = params["optimizer_type"]
    params["neb_method"] = params["optimizer_type"]
    params["optimizer"] = params["optimizer_type"]

    params["derivative_method"] = requested_method(params)
    resolve_risk(params)
    return params


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for NEB calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="neb", output_filename=output_filename, custom_specs=NEB_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "NEB_SPECS",
    "SPECS",
    "NEB_ALIASES",
    "DEFAULT_NEB_PARAMS",
    "resolve_neb_params",
    "generate_template",
]
