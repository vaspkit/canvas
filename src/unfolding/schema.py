"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.unfolding.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on unfold_band, unfold_supercell, auto_relax, relax_mode,
     force_tol, select_atoms, select_species, select_x_range, select_y_range,
     select_z_range, complement_channel, qpath_spacing, omega_points,
     smear_width, weight_tol, symmetry_prec, defect_tol, asr_type,
     calculate_dos, qpoint_mesh, dos_method, and dos_smearing.
   - Directly aligns with canvas.core.selector.AtomSelector.resolve_groups()
     semicolon (';') multi-channel partitioning and comma (',') union syntax.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from canvas.phonon.schema import PHONON_SPECS, _parse_integer_mesh

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "unfolding"
TASK_ALIASES = ('unfold', 'phonon_unfold', 'phonon_unfolding', 'ebs')
TASK_DESCRIPTION: str = "Supercell phonon dispersion unfolding, continuous KDOS, projected Fat-Bands, and BZ DOS"

# ==============================================================================
# Canonical Parameter Specifications for Phonon Band Unfolding (EBS & DOS)
# ==============================================================================

UNFOLDING_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Execution Switch & Supercell Mapping Matrix
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix", "output_name"),
        section="UNFOLDING",
        category="1. Execution Switch & Supercell Mapping",
        description="Prefix prepended to generated unfolding spectral data, reports, KDOS, Fat-Band, and DOS figures.",
        is_path=True,
    ),
    ParamSpec(
        name="unfold_band",
        default=True,
        type=bool,
        aliases=("unfold", "unfolding", "enable_unfolding"),
        section="UNFOLDING",
        category="1. Execution Switch & Supercell Mapping",
        description="Run unfolding. False skips IFC extraction and spectral output in a standalone task.",
    ),
    ParamSpec(
        name="unfold_supercell",
        default=[2, 2, 2],
        type=list,
        aliases=("supercell_matrix", "supercell", "expansion_matrix", "sc_matrix"),
        section="UNFOLDING",
        category="1. Execution Switch & Supercell Mapping",
        description=("Diagonal [Nx, Ny, Nz] or 3x3 integer matrix enlarging the host primitive "
                     "to the motif being unfolded. IFC sampling uses ifc_supercell relative to that motif. "
                     "Omit this key to retain the single-cell workflow."),
    ),

    # --------------------------------------------------------------------------
    # Category 2: Pre-Calculation Ionic Relaxation & Force Convergence
    # --------------------------------------------------------------------------
    ParamSpec(
        name="auto_relax",
        default=True,
        type=bool,
        aliases=("pre_relax", "phonon_auto_relax", "relax_structure", "optimize"),
        section="UNFOLDING",
        category="2. Pre-Calculation Ionic Relaxation",
        description="Pre-relax the host geometry before extracting force constants.",
    ),
    ParamSpec(
        name="relax_mode",
        default="positions",
        type=str,
        choices=["positions", "full", "clamped"],
        aliases=("relax", "opt_mode", "relaxation_mode"),
        section="UNFOLDING",
        category="2. Pre-Calculation Ionic Relaxation",
        description=("Pre-relaxation with auto_relax=True: 'positions' relaxes ions at fixed lattice, "
                     "'full' relaxes ions and periodic lattice axes, and 'clamped' keeps ions and lattice fixed. "
                     "When omitted, use the historical vacuum-gap heuristic."),
    ),
    ParamSpec(
        name="force_tol",
        default=1e-3,
        type=float,
        aliases=("fmax", "ftol", "force_tolerance"),
        section="UNFOLDING",
        category="2. Pre-Calculation Ionic Relaxation",
        description="Maximum residual atomic force convergence tolerance (eV/Angstrom). [Active when auto_relax=True].",
    ),
    ParamSpec(
        name="max_iters",
        default=150,
        type=int,
        aliases=("maxiter", "max_steps", "relax_steps"),
        section="UNFOLDING",
        category="2. Pre-Calculation Ionic Relaxation",
        description=("Maximum accepted pre-relaxation iterations with auto_relax=True. "
                     "When omitted, use the historical 200-step cap."),
    ),
    ParamSpec(
        name="finite_disp",
        default=0.01,
        type=float,
        aliases=("disp", "phonon_disp", "displacement", "delta"),
        section="UNFOLDING",
        category="2. Pre-Calculation Ionic Relaxation",
        description="Central finite-displacement step amplitude in Angstroms for supercell IFC evaluation.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Declarative Atom Selection (AtomSelector Multi-Channel Syntax)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="select_atoms",
        default=None,
        type=str,
        aliases=("atoms", "target_atoms", "project_atoms", "selected_atoms"),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="AtomSelector syntax for projected Fat-Bands & PDOS. Use ',' for union and ';' for multiple channels (e.g., '1-3 ; 4-17').",
    ),
    ParamSpec(
        name="select_species",
        default=None,
        type=str,
        aliases=("species", "elements", "project_species"),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="Chemical species filter for projected Fat-Bands & PDOS (e.g., 'Mo ; S' for separate Mo and S channels).",
    ),
    ParamSpec(
        name="select_x_range",
        default=None,
        type=str,
        aliases=("x_range",),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="Cartesian X spatial bounding interval(s) in Angstroms (e.g., '0.0, 5.0 ; 5.0, 10.0').",
    ),
    ParamSpec(
        name="select_y_range",
        default=None,
        type=str,
        aliases=("y_range",),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="Cartesian Y spatial bounding interval(s) in Angstroms.",
    ),
    ParamSpec(
        name="select_z_range",
        default=None,
        type=str,
        aliases=("z_range",),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="Cartesian Z spatial bounding interval(s) in Angstroms (e.g., '0, 7.5 ; 7.5, 15.0' for bilayer splitting).",
    ),
    ParamSpec(
        name="channel_labels",
        default=None,
        type=list,
        aliases=("labels", "group_labels"),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="Optional custom legend labels overriding auto-generated AtomGroup labels (e.g., ['Vacancy 1NN', 'Bulk Host']).",
    ),
    ParamSpec(
        name="complement_channel",
        default=True,
        type=bool,
        aliases=("auto_bulk", "complement", "add_complement"),
        section="UNFOLDING",
        category="3. Declarative Atom Selection & Fat-Bands Projection",
        description="Automatically append a complementary 'Bulk / Host' channel when a single partial group is selected.",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Reciprocal Pathway, Energy Grid & Spectral Broadening
    # --------------------------------------------------------------------------
    ParamSpec(
        name="auto_kpath",
        default=True,
        type=bool,
        aliases=("auto_qpath", "automatic_kpath", "phonon_auto_kpath"),
        section="UNFOLDING",
        category="4. Reciprocal Pathway & Spectral Broadening",
        description=("Use the calculated standardized host primitive path when explicitly enabled "
                     "and qpath_segments is absent. An explicit qpath_segments takes precedence. "
                     "When auto_kpath is omitted, retain the historical unfolding path."),
    ),
    ParamSpec(
        name="qpath_segments",
        default=None,
        type=list,
        aliases=("path_segments", "qpath", "kpath", "path_definition"),
        section="UNFOLDING",
        category="4. Reciprocal Pathway & Spectral Broadening",
        description="Explicit high-symmetry path segments in fractional PBZ coordinates.",
    ),
    ParamSpec(
        name="qpath_spacing",
        default=0.015,
        type=float,
        aliases=("kpath_spacing", "q_spacing", "path_spacing"),
        section="UNFOLDING",
        category="4. Reciprocal Pathway & Spectral Broadening",
        description="Linear resolution (density) along primitive high-symmetry q-path segments (2*pi*Angstrom^-1).",
    ),
    ParamSpec(
        name="omega_points",
        default=500,
        type=int,
        aliases=("num_omega", "n_omega", "energy_points", "freq_points"),
        section="UNFOLDING",
        category="4. Reciprocal Pathway & Spectral Broadening",
        description="Number of uniform frequency discretization intervals for continuous KDOS intensity A(q, omega).",
    ),
    ParamSpec(
        name="smear_width",
        default=0.15,
        type=float,
        aliases=("ebs_smearing", "smearing", "ebs_smear", "sigma"),
        section="UNFOLDING",
        category="4. Reciprocal Pathway & Spectral Broadening",
        description="Gaussian smearing width (sigma) in THz for continuous KDOS energy convolution.",
    ),
    ParamSpec(
        name="weight_tol",
        default=0.05,
        type=float,
        aliases=("ebs_weight_tol", "min_weight", "spectral_weight_tol"),
        section="UNFOLDING",
        category="4. Reciprocal Pathway & Spectral Broadening",
        description="Minimum unfolding weight threshold for discrete branch extraction and fat-band marker display.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Symmetry, Defect Mapping & Dynamical Matrix Constraints
    # --------------------------------------------------------------------------
    ParamSpec(
        name="asr_type",
        default="simple",
        type=str,
        choices=["none", "simple", "reciprocal", "stress_free"],
        aliases=("asr", "phonon_asr"),
        section="UNFOLDING",
        category="5. Symmetry, Defect Mapping & Constraints",
        description="IFC2 constraint scheme. 'stress_free' adds rotational invariance and zero-stress equilibrium for stress-free references.",
    ),
    ParamSpec(
        name="symmetry_prec",
        default=1e-3,
        type=float,
        aliases=("symmetry_tol", "symprec", "sym_prec", "sym_tol"),
        section="UNFOLDING",
        category="5. Symmetry, Defect Mapping & Constraints",
        description="Real-space crystal symmetry precision (Angstroms) for primitive lattice detection.",
    ),
    ParamSpec(
        name="defect_tol",
        default=0.75,
        type=float,
        aliases=("vacancy_tol", "defect_radius", "site_tol"),
        section="UNFOLDING",
        category="5. Symmetry, Defect Mapping & Constraints",
        description="Maximum Cartesian relaxation radius (Angstroms) for matching relaxed atoms to ideal virtual sites.",
    ),
    ParamSpec(
        name="q_symmetry_prec",
        default=1e-2,
        type=float,
        aliases=("q_symmetry_tol", "q_symprec", "q_tol"),
        section="UNFOLDING",
        category="5. Symmetry, Defect Mapping & Constraints",
        description=(
            "Maximum component of the reciprocal coset matching residual in "
            "primitive reciprocal fractions."
        ),
    ),
    ParamSpec(
        name="herm_tol",
        default=1e-4,
        type=float,
        aliases=("hermitian_tol",),
        section="UNFOLDING",
        category="5. Symmetry, Defect Mapping & Constraints",
        description="Maximum relative numerical deviation allowed for dynamical matrix Hermiticity verification.",
    ),
    ParamSpec(
        name="unfold_localization", default=False, type=bool, section="UNFOLDING",
        description="Resolve the unfolded spectrum by supercell participation.",
    ),
    ParamSpec(
        name="degen_tol",
        default=0.05,
        type=float,
        aliases=("degeneracy_tol", "freq_tol"),
        section="UNFOLDING",
        category="5. Symmetry, Defect Mapping & Constraints",
        description="Frequency threshold (THz) for grouping degenerate phonon eigenmodes.",
    ),

    # --------------------------------------------------------------------------
    # Category 6: Brillouin-Zone Vibrational DOS & Combined Visualization
    # --------------------------------------------------------------------------
    ParamSpec(
        name="calculate_dos",
        default=True,
        type=bool,
        aliases=("dos", "phonon_dos", "calc_dos", "unfold_dos"),
        section="UNFOLDING",
        category="6. Brillouin-Zone Vibrational DOS Integration",
        description=(
            "Integrate total and projected DOS over periodic axes, per host cell."
        ),
    ),
    ParamSpec(
        name="qpoint_mesh",
        default=[12, 12, 12],
        type=list,
        aliases=("dos_mesh", "mesh", "phonon_mesh", "kmesh", "qmesh"),
        section="UNFOLDING",
        category="6. Brillouin-Zone Vibrational DOS Integration",
        description="Target primitive reciprocal mesh divisions [N1, N2, N3] (automatically scaled to the SBZ supercell grid).",
    ),
    ParamSpec(
        name="dos_method",
        default="tetrahedron",
        type=str,
        choices=["tetrahedron", "blochl", "ltm", "gaussian"],
        aliases=("smearing_method",),
        section="UNFOLDING",
        category="6. Brillouin-Zone Vibrational DOS Integration",
        description=(
            "Conservative DOS bins: tetrahedron and blochl include the Blöchl "
            "projection correction, ltm is linear. Gaussian uses broadening."
        ),
    ),
    ParamSpec(
        name="dos_smearing",
        default=0.05,
        type=float,
        aliases=("dos_sigma", "smearing_width", "phonon_smearing"),
        section="UNFOLDING",
        category="6. Brillouin-Zone Vibrational DOS Integration",
        description="Gaussian broadening width (THz) when dos_method='gaussian'. [Active when calculate_dos=True].",
    ),
]

# Additional public controls consumed by the existing engine.
UNFOLDING_SPECS.extend([
    ParamSpec(
        name='enforce_asr', default=True, type=bool,
        section='UNFOLDING',
        description='Enforce acoustic sum rules in the unfolding solver.',
    ),
    ParamSpec(
        name='verify', default=True, type=bool,
        section='UNFOLDING', description='Run unfolding consistency checks.',
    ),
    ParamSpec(
        name='ifc_supercell', default=[2, 2, 2], type=list,
        section='UNFOLDING',
        description=(
            'Displacement sampling supercell relative to the motif, independent of unfold_supercell.'
        ),
    ),
])

UNFOLDING_SPECS.extend(
    replace(spec, section="UNFOLDING", default=False)
    if spec.name == "displacement_symmetry" else replace(spec, section="UNFOLDING")
    for spec in PHONON_SPECS
    if spec.name in {
        "derivative_method", "displacement_symmetry", "mesh_symmetry",
        "qpoint_shift", "sort_bands",
        "calculate_velocity", "calculate_adp", "adp_temperatures", "animate_band",
        "animate_qpoint", "animate_format", "animate_scale",
    }
)

SPECS: List[ParamSpec] = UNFOLDING_SPECS

# JSON describes the complete workflow, including IFC2 extraction inputs.
_LOCAL_INPUT_NAMES = {
    name for spec in UNFOLDING_SPECS for name in (spec.name, *spec.aliases)
}
JSON_SPECS = UNFOLDING_SPECS + [
    replace(spec, aliases=tuple(
        alias for alias in spec.aliases if alias not in _LOCAL_INPUT_NAMES
    )) for spec in PHONON_SPECS
    if spec.name not in _LOCAL_INPUT_NAMES and spec.name not in {
        "calculate_ir", "raman_file", "laser_wavelength_nm", "scattering_qpoints",
        "spectrum_file", "spectrum_qpoints", "spectrum_half_window",
        "supercell_matrix", "calculate_gruneisen", "volume_step",
        "calculate_polarization", "polarization_axis", "track_soft_modes",
        "soft_threshold", "freeze_soft_mode", "soft_mode", "soft_amplitude",
        "relax_soft_mode",
    }
]


def restore_legacy_unfolding_matrix(params, sources=None):
    """Recover an old single-cell alias when JSON normalized its spelling."""
    if sources is None:
        sources = getattr(params, "sources", {})
    source = sources.get("unfolding.unfold_supercell", "")
    alias = source.partition(".")[2].strip().lower()
    if alias in _SPEC_MAP["unfold_supercell"].aliases and "unfold_supercell" in params:
        params = dict(params)
        params[alias] = params.pop("unfold_supercell")
    return params


def phonon_extraction_params(params):
    """Separate IFC2 sampling controls from unfolding solver aliases."""
    result = dict(params)
    unfolding = resolve_unfolding_params(params)
    canonical = {spec.name for spec in PHONON_SPECS}
    local = {spec.name for spec in UNFOLDING_SPECS}
    for spec in PHONON_SPECS:
        for alias in spec.aliases:
            if alias in local and alias not in canonical:
                result.pop(alias, None)
    result["displacement_symmetry"] = unfolding["displacement_symmetry"]
    result["derivative_method"] = unfolding["derivative_method"]
    result['supercell_matrix'] = params.get('ifc_supercell', [2, 2, 2])
    for alias in _SPEC_MAP["asr_type"].aliases:
        result.pop(alias, None)
    result["asr_type"] = unfolding["asr_type"] if unfolding["enforce_asr"] else "none"
    if result["asr_type"] == "reciprocal":
        # The unfolding solver applies this projection once to its private IFC.
        result["asr_type"] = "none"
    return result


def validate_json_params(params):
    """Validate both stages without constructing either calculation engine."""
    from canvas.phonon.schema import resolve_phonon_params

    resolved = resolve_unfolding_params(params)
    resolve_phonon_params(phonon_extraction_params(params))
    return resolved


DEFAULT_UNFOLDING_PARAMS: Dict[str, Any] = specs_to_defaults(UNFOLDING_SPECS)
UNFOLDING_ALIASES: Dict[str, str] = specs_to_aliases(UNFOLDING_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in UNFOLDING_SPECS}


def resolve_unfolding_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against unfolding defaults, resolves legacy aliases,
    standardizes supercell expansion matrices, and enforces physical boundaries.
    """
    resolved = DEFAULT_UNFOLDING_PARAMS.copy()
    if not user_params:
        user_params = {}

    has_canonical_matrix = any(str(key).strip().lower() == "unfold_supercell" for key in user_params)
    for key, val in user_params.items():
        canonical = UNFOLDING_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

        if canonical == "unfold_supercell":
            if has_canonical_matrix and str(key).strip().lower() != canonical:
                continue
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                val = [2, 2, 2]
            resolved[canonical] = _parse_integer_mesh(val, canonical, allow_matrix=True)

        elif canonical == "qpoint_mesh":
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                resolved[canonical] = [12, 12, 12]
            elif isinstance(val, (list, tuple, np.ndarray)):
                arr = np.asarray(val)
                if arr.ndim == 1 and arr.size == 3:
                    resolved[canonical] = [int(x) for x in arr]
                elif arr.ndim == 2 and arr.shape == (3, 3):
                    resolved[canonical] = [[int(x) for x in row] for row in arr]
                else:
                    resolved[canonical] = [int(x) for x in arr.flatten()]
            elif isinstance(val, str):
                cleaned = val.strip("[]() ")
                parts = [int(p) for p in cleaned.replace(",", " ").split() if p]
                if len(parts) == 3:
                    resolved[canonical] = parts
                elif len(parts) == 9:
                    resolved[canonical] = [parts[0:3], parts[3:6], parts[6:9]]
                else:
                    resolved[canonical] = parts
            else:
                resolved[canonical] = val

        elif canonical == "channel_labels":
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                resolved[canonical] = None
            elif isinstance(val, str):
                resolved[canonical] = [s.strip() for s in val.split(";") if s.strip()]
            elif isinstance(val, (list, tuple)):
                resolved[canonical] = [str(s) for s in val]
            else:
                resolved[canonical] = [str(val)]

        elif canonical in ("select_x_range", "select_y_range", "select_z_range"):
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                resolved[canonical] = None
            elif isinstance(val, (list, tuple)) and len(val) == 2:
                resolved[canonical] = f"{val[0]}, {val[1]}"
            else:
                resolved[canonical] = str(val)

        elif canonical == "relax_mode":
            mode = str(val).strip().lower()
            if mode not in _SPEC_MAP[canonical].choices:
                raise ValueError("relax_mode must be positions, full or clamped.")
            resolved[canonical] = mode

        elif canonical == "max_iters":
            if (isinstance(val, (bool, np.bool_)) or val is None
                    or not np.isfinite(float(val)) or float(val) < 1
                    or not float(val).is_integer()):
                raise ValueError("max_iters must be a positive integer.")
            resolved[canonical] = int(float(val))

        elif canonical == "asr_type":
            resolved[canonical] = None if val is None else str(val).strip().lower()

        elif canonical in ("nac_born_file", "nac_direction") and isinstance(val, str):
            value = val.strip()
            if value.lower() in ("", "none", "null"):
                resolved[canonical] = None
            elif canonical == "nac_direction":
                resolved[canonical] = value.strip("[]() ").replace(",", " ").split()
            else:
                resolved[canonical] = value

        elif canonical in ("animate_band", "animate_scale") or (
            canonical == "adp_temperatures" and isinstance(val, np.ndarray)
        ):
            resolved[canonical] = (None if isinstance(val, str) and val.strip().lower() in ("", "none", "null")
                                   else val)

        elif canonical in _SPEC_MAP:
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

    # Physical boundary validations
    if resolved["omega_points"] < 10:
        raise ValueError(
            f"[Unfolding Schema] 'omega_points' must be at least 10 for continuous spectrum resolution "
            f"(got {resolved['omega_points']})."
        )
    if resolved["smear_width"] <= 0.0:
        raise ValueError(
            f"[Unfolding Schema] 'smear_width' must be strictly positive (got {resolved['smear_width']})."
        )
    if resolved["dos_smearing"] <= 0.0:
        raise ValueError(
            f"[Unfolding Schema] 'dos_smearing' must be strictly positive (got {resolved['dos_smearing']})."
        )
    if resolved["qpath_spacing"] <= 0.0:
        raise ValueError(
            f"[Unfolding Schema] 'qpath_spacing' must be strictly positive (got {resolved['qpath_spacing']})."
        )
    if not (0.0 <= resolved["weight_tol"] <= 1.0):
        raise ValueError(
            f"[Unfolding Schema] 'weight_tol' must be a normalized weight factor between 0.0 and 1.0 "
            f"(got {resolved['weight_tol']})."
        )

    shift = np.asarray(resolved["qpoint_shift"], dtype=float)
    if (shift.shape != (3,) or not np.all(np.isfinite(shift))
            or np.any((shift < 0) | (shift >= 1))):
        raise ValueError("qpoint_shift must contain three finite values in [0, 1).")
    resolved["qpoint_shift"] = shift.tolist()

    # Backward compatibility bridge for Unfolding engines
    resolved["unfold"] = resolved["unfold_band"]
    resolved["supercell"] = resolved["unfold_supercell"]
    resolved["supercell_matrix"] = resolved["unfold_supercell"]
    resolved["kpath_spacing"] = resolved["qpath_spacing"]
    resolved["path_spacing"] = resolved["qpath_spacing"]
    resolved["num_omega"] = resolved["omega_points"]
    resolved["n_omega"] = resolved["omega_points"]
    resolved["freq_points"] = resolved["omega_points"]
    resolved["smearing"] = resolved["smear_width"]
    resolved["ebs_smearing"] = resolved["smear_width"]
    resolved["ebs_weight_tol"] = resolved["weight_tol"]
    resolved["symprec"] = resolved["symmetry_prec"]
    resolved["sym_prec"] = resolved["symmetry_prec"]
    resolved["symmetry_tol"] = resolved["symmetry_prec"]
    tolerance = float(resolved["q_symmetry_prec"])
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("q_symmetry_prec must be finite and positive")
    width = float(resolved["degen_tol"])
    if not np.isfinite(width) or width < 0:
        raise ValueError("degen_tol must be finite and nonnegative")
    asr_type = resolved["asr_type"]
    asr_type = "simple" if asr_type in (None, "null") else asr_type
    if asr_type not in _SPEC_MAP["asr_type"].choices:
        raise ValueError(f"[Unfolding Schema] Unsupported asr_type={asr_type!r}.")
    resolved["asr_type"] = asr_type
    resolved["enforce_asr"] = bool(resolved["enforce_asr"]) and asr_type != "none"

    if resolved["animate_band"] is not None:
        resolved["animate_qpoint"] = resolved["animate_qpoint"] or "G"
        fmt = str(resolved["animate_format"] or "vesta").strip().lower()
        if fmt not in _SPEC_MAP["animate_format"].choices:
            raise ValueError(f"Unsupported animate_format={fmt!r}.")
        resolved["animate_format"] = fmt
        scale = resolved["animate_scale"]
        scale = 1.0 if scale is None else float(scale)
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("animate_scale must be finite and nonnegative.")
        resolved["animate_scale"] = scale

    from canvas.potentials.derivatives import requested_method

    resolved["derivative_method"] = requested_method(resolved)
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for Phonon Band Unfolding.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="unfolding", output_filename=output_filename, custom_specs=UNFOLDING_SPECS)


__all__ = [
    'JSON_SPECS', 'phonon_extraction_params', 'validate_json_params',
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "UNFOLDING_SPECS",
    "SPECS",
    "UNFOLDING_ALIASES",
    "DEFAULT_UNFOLDING_PARAMS",
    "resolve_unfolding_params",
    "generate_template",
]
