"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Enforces uniform 'word1_word2' naming (ensemble_type, total_steps, timestep_fs,
     temperature_k, target_pressure, random_seed, print_interval, traj_interval)
     while retaining backward aliases (steps, dt, temp, press, seed).
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Statistical Mechanical Ensemble Implementations:
   - Microcanonical Ensemble (NVE - Velocity Verlet).
   - Canonical Ensembles (NVT - CSVR Bussi, Nosé-Hoover Chain, Langevin, Andersen).
   - Isothermal-Isobaric Ensembles (NPT - Martyna-Tobias-Klein / MTK Equations).
   - Isoenthalpic-Isobaric Ensembles (NPH - Parrinello-Rahman Dynamics).
"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Dict, List, Optional, Union

from canvas.md.barostat import resolve_cell_mode
from canvas.io.plot_config import PLOT_SPECS, DEFAULTS as PLOT_DEFAULTS, cast_plot_value

from canvas.io.risk import resolve_risk, risk_specs
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "md"
TASK_ALIASES = ('molecular_dynamics',)
TASK_DESCRIPTION: str = "Molecular dynamics simulations (NVE, NVT, NPT, NPH ensembles)"

# ==============================================================================
# Canonical Ensemble Mapping Registry
# ==============================================================================

ENSEMBLE_ALIASES: Dict[str, str] = {
    # Microcanonical Ensemble (NVE)
    "nve": "nve",
    "velocity_verlet": "nve",
    "verlet": "nve",

    # Canonical Ensembles (NVT)
    "nvt": "nvt_bussi",
    "nvt_bussi": "nvt_bussi",
    "bussi": "nvt_bussi",
    "csvr": "nvt_bussi",
    "nvt_nhc": "nvt_nhc",
    "nose_hoover": "nvt_nhc",
    "nhc": "nvt_nhc",
    "nvt_langevin": "nvt_langevin",
    "langevin": "nvt_langevin",
    "nvt_berendsen": "nvt_berendsen",
    "berendsen_nvt": "nvt_berendsen",
    "nvt_andersen": "nvt_andersen",
    "andersen": "nvt_andersen",

    # Isothermal-Isobaric Ensembles (NPT)
    "npt": "npt_mtk",
    "npt_mtk": "npt_mtk",
    "mtk": "npt_mtk",
    "npt_berendsen": "npt_berendsen",
    "berendsen_npt": "npt_berendsen",

    # Isoenthalpic-Isobaric Ensembles (NPH)
    "nph": "nph_pr",
    "nph_pr": "nph_pr",
    "pr": "nph_pr",
    "parrinello_rahman": "nph_pr",
}

# ==============================================================================
# Canonical Parameter Specifications for Molecular Dynamics
# ==============================================================================

MD_SPECS: List[ParamSpec] = [
    *risk_specs("MD"),
    # --------------------------------------------------------------------------
    # Category 1: Ensemble Selection & Integration Kinematics
    # --------------------------------------------------------------------------
    ParamSpec(
        name="checkpoint_file",
        default="checkpoint.json",
        type=str,
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Full-state MD checkpoint and base name for its history journal.",
        is_path=True,
    ),
    ParamSpec(
        name="checkpoint_interval",
        default=100,
        type=int,
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Number of integration steps between full-state checkpoints.",
    ),
    ParamSpec(
        name="output_prefix",
        default="md",
        type=str,
        aliases=("prefix",),
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Prefix prepended to generated trajectories, thermodynamic logs, and summary reports.",
        is_path=True,
    ),
    ParamSpec(
        name="ensemble_type",
        default="nvt_bussi",
        type=str,
        choices=[
            "nve",
            "nvt_bussi",
            "nvt_nhc",
            "nvt_langevin",
            "nvt_berendsen",
            "nvt_andersen",
            "npt_mtk",
            "npt_berendsen",
            "nph_pr",
        ],
        aliases=("ensemble", "mode", "thermostat", "barostat"),
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Statistical mechanical ensemble scheme ('nve', 'nvt_bussi', 'nvt_nhc', 'npt_mtk', 'nph_pr').",
    ),
    ParamSpec(
        name="total_steps",
        default=1000,
        type=int,
        aliases=("steps", "n_steps", "max_steps", "nsteps", "num_steps"),
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Total number of molecular dynamics integration timesteps.",
    ),
    ParamSpec(
        name="timestep_fs",
        default=1.0,
        type=float,
        aliases=("time_step", "dt", "dt_fs", "timestep"),
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Integration timestep duration in femtoseconds (fs).",
    ),
    ParamSpec(
        name="equil_steps",
        default=0,
        type=int,
        aliases=("preheat_steps", "warmup_steps", "n_equil"),
        section="MD",
        category="1. Ensemble Selection & Integration Kinematics",
        description="Initial equilibration steps performed before production trajectory recording.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Thermodynamic Setpoints & Controls
    # --------------------------------------------------------------------------
    ParamSpec(
        name="temperature_k",
        default=300.0,
        type=float,
        aliases=("temperature", "temp", "t", "target_temperature", "target_t"),
        section="MD",
        category="2. Thermodynamic Setpoints & Controls",
        description="Target simulation temperature in Kelvin. [Active for NVT/NPT and initial thermalization].",
    ),
    ParamSpec(
        name="target_pressure",
        default=0.0,
        type=float,
        aliases=("pressure", "press", "p", "target_p", "pressure_gpa", "target_pressure_gpa"),
        section="MD",
        category="2. Thermodynamic Setpoints & Controls",
        description="Target external hydrostatic pressure in GPa. [Active only when ensemble_type in ('npt_mtk', 'npt_berendsen', 'nph_pr')].",
    ),
    ParamSpec(
        name="target_pressure_2d", default=0.0, type=float,
        aliases=(), section="MD",
        category="2. Thermodynamic Setpoints & Controls",
        description="In-plane pressure in N/m, positive in compression (in_plane).",
    ),
    ParamSpec(
        name="target_force_1d", default=0.0, type=float,
        aliases=(), section="MD",
        category="2. Thermodynamic Setpoints & Controls",
        description="Axial force in nN, positive in compression (axial).",
    ),
    ParamSpec(
        name="cell_mode", default="isotropic", type=str,
        aliases=("cell_dynamics", "barostat_mode"), section="MD",
        category="2. Thermodynamic Setpoints & Controls",
        description=(
            "MTK NPT/NPH cell dynamics: isotropic (iso), independent orthogonal "
            "axes (aniso), symmetric full strain (flexible/tri), or normal "
            "(fix a and b, control pressure along c). For partial PBC use "
            "in_plane (2D, N/m) or axial (1D, nN) with fixed vacuum vectors."
        ),
    ),
    ParamSpec(
        name="exact_initial_temperature",
        default=False,
        type=bool,
        aliases=("exact_t",),
        section="MD",
        category="2. Thermodynamic Setpoints & Controls",
        description="Scale initial Maxwell-Boltzmann velocities to match target temperature exactly.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Thermostat & Barostat Coupling Mechanics
    # --------------------------------------------------------------------------
    ParamSpec(
        name="taut_fs",
        default=100.0,
        type=float,
        aliases=("thermostat_damping", "taut"),
        section="MD",
        category="3. Thermostat & Barostat Coupling Mechanics",
        description="Thermostat characteristic relaxation time in femtoseconds (fs). [Active for NVT and NPT].",
    ),
    ParamSpec(
        name="taup_fs",
        default=1000.0,
        type=float,
        aliases=("barostat_damping", "taup"),
        section="MD",
        category="3. Thermostat & Barostat Coupling Mechanics",
        description="Barostat characteristic relaxation time in femtoseconds (fs). [Active for NPT and NPH].",
    ),
    ParamSpec(
        name="friction_per_fs",
        default=0.01,
        type=float,
        aliases=("friction", "gamma", "damping"),
        section="MD",
        category="3. Thermostat & Barostat Coupling Mechanics",
        description="Friction coefficient (1/fs) for Langevin thermostat dynamics. [Active only when ensemble_type='nvt_langevin'].",
    ),
    ParamSpec(
        name="collision_prob",
        default=0.01,
        type=float,
        aliases=("nu_andersen",),
        section="MD",
        category="3. Thermostat & Barostat Coupling Mechanics",
        description="Stochastic collision probability per step for Andersen thermostat. [Active only when ensemble_type='nvt_andersen'].",
    ),
    ParamSpec(
        name="nhc_length",
        default=3,
        type=int,
        aliases=("chain_length", "nhc_len"),
        section="MD",
        category="3. Thermostat & Barostat Coupling Mechanics",
        description="Number of coupled thermostats in the Nosé-Hoover chain (NHC). [Active only when ensemble_type='nvt_nhc'].",
    ),
    ParamSpec(
        name="num_subcycles",
        default=1,
        type=int,
        aliases=("subcycles", "nsub"),
        section="MD",
        category="3. Thermostat & Barostat Coupling Mechanics",
        description="Multiple-time-step integration sub-cycles for MTK barostat equations. [Active only when ensemble_type='npt_mtk'].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Momentum Constraints & Center-of-Mass Motion
    # --------------------------------------------------------------------------
    ParamSpec(
        name="fix_com",
        default=True,
        type=bool,
        aliases=("zero_com", "remove_com"),
        section="MD",
        category="4. Momentum Constraints & Kinematics",
        description="Remove center-of-mass linear velocity drift to prevent non-physical system flight.",
    ),
    ParamSpec(
        name="zero_angular_momentum",
        default=False,
        type=bool,
        aliases=("remove_rotation",),
        section="MD",
        category="4. Momentum Constraints & Kinematics",
        description="Remove total angular momentum drift (recommended for isolated 0D molecular clusters).",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Logging, Trajectory Streaming & Pseudo-RNG Controls
    # --------------------------------------------------------------------------
    ParamSpec(
        name="random_seed",
        default=None,
        type=int,
        aliases=("seed",),
        section="MD",
        category="5. Logging, Trajectory & RNG Controls",
        description="Integer random seed for Maxwell-Boltzmann velocity initialization and stochastic thermostats.",
    ),
    ParamSpec(
        name="print_interval",
        default=10,
        type=int,
        aliases=("log_interval", "nprint", "dump_interval"),
        section="MD",
        category="5. Logging, Trajectory & RNG Controls",
        description="Cadence of stdout terminal progress reporting and thermodynamic logging (steps).",
    ),
    ParamSpec(
        name="traj_interval",
        default=10,
        type=int,
        aliases=("trajectory_interval", "ntraj", "trajectory_freq"),
        section="MD",
        category="5. Logging, Trajectory & RNG Controls",
        description="Cadence of ExtXYZ trajectory frame writing to disk (steps).",
    ),
    *PLOT_SPECS,
    ParamSpec(
        name="calculate_thermal_conductivity", default=False, type=bool,
        section="MD", description="Export heat current, HCACF and Green-Kubo tensor.",
    ),
    ParamSpec(
        name="heat_response", default="bulk", type=str, section="MD",
        description="bulk for one species, onsager for mixtures, sheet for 2D.",
    ),
    ParamSpec(
        name="heat_thickness_a", default=0.0, type=float, section="MD",
        description="Physical sheet thickness in Å. Zero reports W/K only in 2D.",
    ),
    ParamSpec(
        name="heat_max_lag", default=0, type=int, section="MD",
        description="Maximum heat correlation lag in saved frames. Zero uses half.",
    ),
    ParamSpec(name="rdf_cutoff", default=6.0, type=float, section="MD", description="Radial analysis cutoff in Angstrom."),
    ParamSpec(name="angle_cutoff", default=3.2, type=float, section="MD", description="Geometric neighbor cutoff for angles; not automatic chemical bond detection."),
    ParamSpec(name="analysis_stride", default=0, type=int, section="MD", description="Structural frame stride; 0 automatically samples up to approximately 50 frames."),
    ParamSpec(name="van_hove_lag", default=0, type=int, section="MD", description="Lag in saved trajectory frames; 0 selects one tenth of the trajectory."),
    ParamSpec(name="vdos_max_thz", default=30.0, type=float, section="MD", description="Upper plotted VDOS frequency in THz, limited by Nyquist."),
    *[ParamSpec(name=key, default=None, type=str, section="MD", description=description) for key, description in (
        ("select_species", "Element union with commas; independent groups with semicolons."),
        ("select_atoms", "One-based inclusive atom ranges and element unions; semicolons split groups."),
        ("select_x_range", "Cartesian X interval in Angstrom, evaluated on first production frame."),
        ("select_y_range", "Cartesian Y interval in Angstrom, evaluated on first production frame."),
        ("select_z_range", "Cartesian Z interval in Angstrom, evaluated on first production frame."),
    )],

]

# Optional post-run analysis exports. These switches never change the MD integrator.
# All default to False, preserving the original simulation and output behavior.
ANALYSIS_OUTPUT_NAMES = (
    "msd",
    "atomic_msd",
    "diffusion_coefficient",
    "diffusion_diagnostics",
    "rdf",
    "coordination_number",
    "angle_distribution",
    "van_hove",
    "non_gaussian",
    "vdos",
    "distinct_van_hove",
    "isf",
    "dsf",
    "four_point_susceptibility",
    "residence",
    "hydrogen_bonds",
    "time_resolved_rdf",
    "rdf_2d",
    "dynamic_coordination",
    "sro",
    "diffusion_decomposition",
    "ionic_conductivity",
    "reactive_analysis",
    "cascade_damage",
    "four_point_structure",
    "slab_rdf",
    "whole_molecules",
    "current_spectrum",
    "onsager",
    "shear_viscosity",
    "local_temperature",
    "green_kubo_conductivity",
    "green_kubo_species",
    "transport_convergence",
    "haven_ratio",
    "arrhenius",
    "ion_hopping",
    "site_occupancy",
    "migration_network",
    "steinhardt",
    "crystallinity",
    "non_affine",
    "vacf",
    "rmsd_rmsf",
    "atomic_displacement",
    "msd_fit",
    "diffusion_tensor",
    "van_hove_series",
    "sdf",
    "layer_profile",
    "velocity_spectrum",
    "paired_residence",
    "pair_distances",
    "bond_histogram",
    "steinhardt_series",
    "trajectory_quality",
    "trajectory_export",
)

MD_SPECS.extend(
    ParamSpec(
        name=f"calculate_{name}", default=False, type=bool, section="MD",
        category="6. Optional MD Analysis Outputs",
        description=f"Compute and export {name.replace('_', ' ')} after the simulation; off by default.",
    ) for name in ANALYSIS_OUTPUT_NAMES
)
MD_SPECS.extend([
    ParamSpec(
        name="analysis_options_file", default=None, type=str, section="MD",
        category="6. Optional MD Analysis Outputs",
        description="Optional JSON file of per-property keyword arguments, e.g. {'msd': {'selection': 'Li'}}.",
        is_path=True,
    ),
    ParamSpec(
        name="analysis_output_dir", default=None, type=str, section="MD",
        category="6. Optional MD Analysis Outputs",
        description="Optional directory for selected JSON outputs; default uses output_prefix location.",
        is_path=True,
    ),
])

SPECS: List[ParamSpec] = MD_SPECS

DEFAULT_MD_PARAMS: Dict[str, Any] = specs_to_defaults(MD_SPECS)
MD_ALIASES: Dict[str, str] = specs_to_aliases(MD_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in MD_SPECS}


def sanitize_md_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Cleans, validates, alias-resolves, and applies default values for MD parameters.
    """
    params: Dict[str, Any] = DEFAULT_MD_PARAMS.copy()

    if user_params:
        for raw_key, raw_val in user_params.items():
            normalized_key = MD_ALIASES.get(str(raw_key).strip().lower(), str(raw_key).strip().lower())

            # Pre-resolve ensemble alias before passing into spec.cast to prevent choice rejection
            if normalized_key == "ensemble_type" and isinstance(raw_val, str):
                cleaned_val = str(raw_val).strip().lower()
                raw_val = ENSEMBLE_ALIASES.get(cleaned_val, cleaned_val)

            if normalized_key in _SPEC_MAP:
                spec = _SPEC_MAP[normalized_key]
                if raw_val is None or (isinstance(raw_val, str) and raw_val.lower() in ("none", "null")):
                    params[normalized_key] = None
                else:
                    if normalized_key in PLOT_DEFAULTS:
                        raw_val=cast_plot_value(normalized_key,raw_val)
                    if spec.type is bool and isinstance(raw_val, str) and raw_val.strip().lower() not in ("true", "false", "1", "0", "yes", "no", "on", "off", "t", "f"):
                        raise ValueError(f"[MD Schema] '{normalized_key}' must be a boolean.")
                    if spec.type is int and (isinstance(raw_val, bool) or float(raw_val) != int(float(raw_val))):
                        raise ValueError(f"[MD Schema] '{normalized_key}' must be an integer.")
                    params[normalized_key] = spec.cast(raw_val)
            else:
                params[normalized_key] = raw_val

    for key in (
        "timestep_fs", "temperature_k", "target_pressure", "target_pressure_2d",
        "target_force_1d", "taut_fs", "taup_fs", "friction_per_fs", "collision_prob",
    ):
        if params[key] is None or not math.isfinite(float(params[key])):
            raise ValueError(f"[MD Schema] '{key}' must be finite.")
    for key in (
        "total_steps", "equil_steps", "nhc_length", "num_subcycles",
        "print_interval", "traj_interval", "checkpoint_interval",
    ):
        value = params[key]
        if value is None or isinstance(value, bool) or not math.isfinite(float(value)) or int(value) != float(value):
            raise ValueError(f"[MD Schema] '{key}' must be an integer.")
    if params["ensemble_type"] in ("nvt_nhc", "npt_mtk", "nph_pr") and float(params["temperature_k"]) <= 0:
        raise ValueError("[MD Schema] Extended-system dynamics requires a positive bath/reference temperature.")

    for key in ("rdf_cutoff", "angle_cutoff", "vdos_max_thz"):
        if params[key] is None or not math.isfinite(float(params[key])) or float(params[key]) <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    for key in ("analysis_stride", "van_hove_lag"):
        if params[key] is None or params[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    if params["auto_plot"] is None:
        raise ValueError("auto_plot must be boolean.")

    # Validate opt-in output switches independently of the integrator settings.
    for name in ANALYSIS_OUTPUT_NAMES:
        key = f"calculate_{name}"
        if not isinstance(params[key], bool):
            raise ValueError(f"[MD Schema] '{key}' must be a boolean.")
    for key in ("analysis_options_file", "analysis_output_dir"):
        if params[key] is not None:
            params[key] = str(params[key]).strip() or None

    # 1. Validate and canonicalize ensemble identifier
    raw_ens = str(params["ensemble_type"]).strip().lower()
    if raw_ens not in ENSEMBLE_ALIASES:
        valid_options = sorted(list(set(ENSEMBLE_ALIASES.keys())))
        raise ValueError(
            f"[MD Schema] Unknown ensemble '{raw_ens}'. Valid options include: {valid_options}"
        )
    params["ensemble_type"] = ENSEMBLE_ALIASES[raw_ens]

    params["cell_mode"] = resolve_cell_mode(params["cell_mode"])
    for key, mode in (("target_pressure_2d", "in_plane"), ("target_force_1d", "axial")):
        if params[key] and params["cell_mode"] != mode:
            raise ValueError(f"{key} requires cell_mode={mode}.")
    if params["cell_mode"] in ("in_plane", "axial") and params["target_pressure"]:
        raise ValueError("Use the dimension-specific load instead of target_pressure.")
    if params["cell_mode"] != "isotropic" and params["ensemble_type"] not in ("npt_mtk", "nph_pr"):
        raise ValueError("Non-isotropic cells require ensemble_type=npt_mtk or nph_pr.")

    # 2. Validate step counts
    params["total_steps"] = int(params["total_steps"])
    if params["total_steps"] < 1:
        raise ValueError(f"[MD Schema] 'total_steps' must be a positive integer >= 1 (received: {params['total_steps']}).")
    if params["equil_steps"] < 0 or any(params[k] < 1 for k in ("nhc_length", "num_subcycles", "print_interval", "traj_interval")):
        raise ValueError("[MD Schema] Equilibration steps must be nonnegative; lengths and intervals positive.")
    params["equil_steps"] = int(params["equil_steps"])
    if not isinstance(params["calculate_thermal_conductivity"], bool):
        raise ValueError("calculate_thermal_conductivity must be boolean")
    thickness = params["heat_thickness_a"]
    if thickness is None or not math.isfinite(thickness) or thickness < 0:
        raise ValueError("heat_thickness_a must be finite and nonnegative")
    if params["heat_response"] not in ("bulk", "sheet", "onsager"):
        raise ValueError("Use heat_response=bulk, sheet or onsager")
    if thickness and params["heat_response"] != "sheet":
        raise ValueError("heat_thickness_a requires heat_response=sheet")
    if (params["heat_response"] != "bulk"
            and not params["calculate_thermal_conductivity"]):
        raise ValueError("Enable calculate_thermal_conductivity for heat_response")
    lag = params["heat_max_lag"]
    if lag is None or lag < 0:
        raise ValueError("heat_max_lag must be a nonnegative integer")
    if params["calculate_thermal_conductivity"]:
        if params["ensemble_type"] != "nve":
            raise ValueError("Use ensemble_type=nve for heat-current production")
        samples = 1 + params["total_steps"] // params["traj_interval"]
        if samples < 3 or lag >= samples:
            raise ValueError(
                "Heat current needs at least three frames and heat_max_lag "
                "below the number of frames. Reduce traj_interval or heat_max_lag."
            )

    # 3. Validate integration timestep
    params["timestep_fs"] = float(params["timestep_fs"])
    if params["timestep_fs"] <= 0.0 or params["timestep_fs"] > 20.0:
        raise ValueError(
            f"[MD Schema] Invalid timestep_fs '{params['timestep_fs']}'. "
            f"Physically reasonable values span 0.01 fs to 20.0 fs."
        )

    # 4. Validate thermodynamic setpoints and damping constants
    params["temperature_k"] = float(params["temperature_k"])
    if params["temperature_k"] < 0.0:
        raise ValueError(f"[MD Schema] 'temperature_k' must be non-negative (received: {params['temperature_k']}).")

    params["target_pressure"] = float(params["target_pressure"])
    params["taut_fs"] = float(params["taut_fs"])
    if params["taut_fs"] <= 0.0:
        raise ValueError(f"[MD Schema] 'taut_fs' must be strictly positive (received: {params['taut_fs']}).")

    params["taup_fs"] = float(params["taup_fs"])
    if params["taup_fs"] <= 0.0:
        raise ValueError(f"[MD Schema] 'taup_fs' must be strictly positive (received: {params['taup_fs']}).")

    params["friction_per_fs"] = float(params.get("friction_per_fs", 0.01))
    if params["friction_per_fs"] < 0.0:
        raise ValueError(f"[MD Schema] 'friction_per_fs' cannot be negative (received: {params['friction_per_fs']}).")

    params["collision_prob"] = float(params.get("collision_prob", 0.01))
    if not (0.0 <= params["collision_prob"] <= 1.0):
        raise ValueError(f"[MD Schema] 'collision_prob' must be in range (0.0, 1.0] (received: {params['collision_prob']}).")

    params["nhc_length"] = max(1, int(params.get("nhc_length", 3)))
    params["num_subcycles"] = max(1, int(params.get("num_subcycles", 1)))

    for key in ("fix_com", "zero_angular_momentum", "exact_initial_temperature"):
        if params[key] is None:
            raise ValueError(f"[MD Schema] '{key}' must be a boolean.")

    # 5. Kinematic flags and RNG seed
    params["fix_com"] = bool(params["fix_com"])
    params["zero_angular_momentum"] = bool(params.get("zero_angular_momentum", False))
    params["exact_initial_temperature"] = bool(params.get("exact_initial_temperature", False))

    if params.get("random_seed") is not None:
        params["random_seed"] = int(params["random_seed"])

    # 6. Logging and I/O intervals
    params["print_interval"] = max(1, int(params["print_interval"]))
    params["traj_interval"] = max(1, int(params["traj_interval"]))
    params["output_prefix"] = str(params["output_prefix"]).strip()
    if not params["checkpoint_file"] or not params["checkpoint_file"].strip():
        raise ValueError("[MD Schema] 'checkpoint_file' must name a file.")
    params["checkpoint_interval"] = int(params["checkpoint_interval"])
    if params["checkpoint_interval"] < 1:
        raise ValueError("[MD Schema] 'checkpoint_interval' must be positive.")

    # -------------------------------------------------------------------------
    # Backward Compatibility Bridge for Legacy Engine Routines
    # -------------------------------------------------------------------------
    # Aliases for Integrator Factory
    params["ensemble"] = params["ensemble_type"]
    params["steps"] = params["total_steps"]
    params["temperature"] = params["temperature_k"]
    params["temp"] = params["temperature_k"]
    params["time_step"] = params["timestep_fs"]
    params["dt"] = params["timestep_fs"]
    params["pressure_gpa"] = params["target_pressure"]
    params["pressure"] = params["target_pressure"]
    params["seed"] = params["random_seed"]
    params["chain_length"] = params["nhc_length"]

    # Aliases for Telemetry & Observer Intervals
    params["log_interval"] = params["print_interval"]
    params["dump_interval"] = params["print_interval"]
    params["trajectory_interval"] = params["traj_interval"]
    
    resolve_risk(params)
    return params


def resolve_md_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Convenience facade alias for sanitize_md_params to unify schema resolution API.
    """
    return sanitize_md_params(user_params)


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for Molecular Dynamics simulations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="md", output_filename=output_filename, custom_specs=MD_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "MD_SPECS",
    "ANALYSIS_OUTPUT_NAMES",
    "SPECS",
    "ENSEMBLE_ALIASES",
    "MD_ALIASES",
    "DEFAULT_MD_PARAMS",
    "sanitize_md_params",
    "resolve_md_params",
    "generate_template",
]
