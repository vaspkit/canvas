"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.gsfe.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Parameter Conventions & Precondition Contracts:
   - Standardizes on canonical 'word1_word2' parameter conventions (normal_axis,
     relax_mode, force_tol, z_gap_threshold, slide_atoms, calibrate_aa,
     calc_shear_stress, stress_method, resume_calc, etc.).
   - Preserves all legacy parameter aliases (fmax, split_z, mesh, etc.).

3. Strict Compliance with AtomSelector (canvas.core.selector):
   - Enforces string representations (type=str) for select_atoms, select_species,
     select_x_range, select_y_range, and select_z_range.
   - Prevents nested list-bracket serialization errors when parsing semicolon (';')
     multi-channel partitions and comma (',') union criteria.

4. SlidingKit Fourier Resampling & Ground-State Tracking Extensions:
   - Introduces parameters for 2D FFT spectral interpolation (fft_interpolate,
     interp_spacing) to resolve high-resolution gamma-surfaces with periodic boundary conditions.
   - Adds automated ground-state minimum energy structure discovery and export
     (export_ground_state, ground_state_filename).
   - Introduces publication-grade supercell tiling and contour configuration
     (plot_tile, show_contour, contour_levels, cmap).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "gsfe"
TASK_ALIASES = ('sfe', 'stacking_fault', 'gamma')
TASK_DESCRIPTION: str = (
    'Generalized Stacking Fault Energy (gamma-surface) and '
    'interlayer shear stress calculation'
)

# ==============================================================================
# Canonical Parameter Specifications for GSFE Calculations
# ==============================================================================

GSFE_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Fault Slip Geometry & Cleavage Boundary
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix",),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Prefix prepended to generated text reports, fault curves, '
            'stress fields, and contour plots.'
        ),
        is_path=True,
    ),
    ParamSpec(
        name="normal_axis",
        default="z",
        type=str,
        choices=["x", "y", "z"],
        aliases=("axis", "normal"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            "Lattice axis perpendicular to the fault slip plane ('x', 'y', "
            "or 'z')."
        ),
    ),
    ParamSpec(
        name="cleave_z",
        default=None,
        type=float,
        aliases=("split_z", "fault_plane", "cleave_plane"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Coordinate along normal_axis locating the cleavage/fault '
            "boundary (leave 'none' for automatic detection)."
        ),
    ),
    ParamSpec(
        name="layer_mode",
        default="auto",
        type=str,
        choices=["auto", "manual"],
        aliases=("layer_detection", "split_mode"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            "Layer partitioning mode: 'auto' (detects van der Waals gap) or"
            " 'manual' (uses declarative selection)."
        ),
    ),
    ParamSpec(
        name="slide_layer",
        default=1,
        type=int,
        aliases=("target_layer", "active_layer"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Index of layer to slide (0=bottom substrate, 1=top active '
            'layer; default: 1).'
        ),
    ),
    ParamSpec(
        name="z_gap_threshold",
        default=2.50,
        type=float,
        aliases=("gap_threshold", "layer_gap", "gap_cutoff"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Minimum vacuum separation (Angstroms) along normal_axis to '
            "split adjacent layers. [Active when layer_mode='auto']."
        ),
    ),
    ParamSpec(
        name="slide_atoms",
        default=None,
        type=str,
        aliases=("top_atoms", "mobile_atoms"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Declarative AtomSelector expression for sliding atoms (e.g., '
            "'1-16', 'Mo, S', or '1-16 ; 17-32'). Overrides auto mode."
        ),
    ),
    ParamSpec(
        name="fixed_atoms",
        default=None,
        type=str,
        aliases=("bottom_atoms", "substrate_atoms"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Declarative AtomSelector expression for fixed substrate atoms '
            "(e.g., '17-32')."
        ),
    ),
    ParamSpec(
        name="calibrate_aa",
        default=True,
        type=bool,
        aliases=("tare_alignment", "force_aa", "zero_origin"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            'Align species-matched layer motifs by translation; skip '
            'ambiguous AA assignments.'
        ),
    ),
    ParamSpec(
        name="path_segments",
        default=None,
        type=str,
        aliases=("path", "slip_path"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            "1D Gamma-surface displacement pathway endpoints (e.g., '0 0 ->"
            " 1 1 [20]')."
        ),
    ),
    ParamSpec(
        name="calc_polarization",
        default=False,
        type=bool,
        section="GSFE",
        description=(
            "Sample Cartesian sheet polarization (pC/m) on the sliding grid. "
            "Use lattice_dim=2D, mace_field and a nonperiodic normal."
        ),
    ),
    ParamSpec(
        name="grid_mesh",
        default=[20, 20],
        type=list,
        aliases=("mesh", "mesh_grid", "grid_steps"),
        section="GSFE",
        category="1. Fault Slip Geometry & Cleavage Boundary",
        description=(
            '2D Gamma-surface sampling grid discretization along in-plane '
            'axes [Nx, Ny]. [Active when path_segments=None].'
        ),
    ),

    # --------------------------------------------------------------------------
    # Category 2: Ionic Relaxation Degrees of Freedom
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_mode",
        default="relax_z",
        type=str,
        choices=["clamped", "relax_z", "full_internal", "rigid"],
        aliases=("mode", "relax", "breathing_mode"),
        section="GSFE",
        category="2. Ionic Relaxation Degrees of Freedom",
        description=(
            "Atomic relaxation mode: 'clamped'/'rigid' (unrelaxed), "
            "'relax_z' (out-of-plane breathing), or 'full_internal'."
        ),
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "ftol", "fmax_breathing"),
        section="GSFE",
        category="2. Ionic Relaxation Degrees of Freedom",
        description=(
            'Atomic force convergence criterion for allowed relaxation DOFs'
            " (eV/Angstrom). [Active only when relax_mode!='clamped']."
        ),
    ),
    ParamSpec(
        name="max_iters",
        default=100,
        type=int,
        aliases=("maxiter", "max_steps", "relax_steps"),
        section="GSFE",
        category="2. Ionic Relaxation Degrees of Freedom",
        description=(
            'Maximum ionic relaxation optimizer iterations permitted per '
            'shifted configuration. [Active only when '
            "relax_mode!='clamped']."
        ),
    ),

    # --------------------------------------------------------------------------
    # Category 3: Declarative AtomSelector Region & Species Constraints
    # --------------------------------------------------------------------------
    ParamSpec(
        name="select_atoms",
        default=None,
        type=str,
        aliases=("atoms", "target_atoms", "relax_atoms"),
        section="GSFE",
        category="3. Selective Region & Species Constraints",
        description=(
            "Declarative AtomSelector expression (1-based ranges/indices/elements; ',' union, ';' multi-group) "
            "for layer partitioning or selective ionic relaxation."
        ),
    ),
    ParamSpec(
        name="select_species",
        default=None,
        type=str,
        aliases=("species", "elements", "relax_species"),
        section="GSFE",
        category="3. Selective Region & Species Constraints",
        description=(
            "Specific chemical element species expression (e.g., 'Mo, S' or"
            " 'Mo ; W') for selection/relaxation."
        ),
    ),
    ParamSpec(
        name="select_x_range",
        default=None,
        type=str,
        aliases=("x_range",),
        section="GSFE",
        category="3. Selective Region & Species Constraints",
        description=(
            "Real-space Cartesian X coordinate interval 'x_min, x_max' "
            '(Angstroms) for atom selection.'
        ),
    ),
    ParamSpec(
        name="select_y_range",
        default=None,
        type=str,
        aliases=("y_range",),
        section="GSFE",
        category="3. Selective Region & Species Constraints",
        description=(
            "Real-space Cartesian Y coordinate interval 'y_min, y_max' "
            '(Angstroms) for atom selection.'
        ),
    ),
    ParamSpec(
        name="select_z_range",
        default=None,
        type=str,
        aliases=("z_range",),
        section="GSFE",
        category="3. Selective Region & Species Constraints",
        description=(
            "Real-space Cartesian Z coordinate interval 'z_min, z_max' (or 'z1, z2 ; z3, z4' for two slabs) "
            "along normal_axis for layer partitioning or selective relaxation."
        ),
    ),

    # --------------------------------------------------------------------------
    # Category 4: Interlayer Shear Stress & Tribology
    # --------------------------------------------------------------------------
    ParamSpec(
        name="calc_shear_stress",
        default=True,
        type=bool,
        aliases=("shear_stress", "compute_stress"),
        section="GSFE",
        category="4. Interlayer Shear Stress & Tribology",
        description=(
            'Compute the local 2D restoring-stress field in GPa; not a '
            'depinning threshold.'
        ),
    ),
    ParamSpec(
        name="stress_method",
        default="fft_gradient",
        type=str,
        choices=["fft_gradient", "finite_diff"],
        aliases=("diff_method", "gradient_method"),
        section="GSFE",
        category="4. Interlayer Shear Stress & Tribology",
        description=(
            "Differentiation algorithm: 'fft_gradient' (spectral "
            "derivative) or 'finite_diff' (central difference)."
        ),
    ),
    ParamSpec(
        name="calc_corrugation",
        default=True,
        type=bool,
        aliases=("corrugation", "compute_dz"),
        section="GSFE",
        category="4. Interlayer Shear Stress & Tribology",
        description=(
            'Track and export out-of-plane interlayer spacing corrugation '
            'map d_z(u, v) in Angstroms.'
        ),
    ),

    # --------------------------------------------------------------------------
    # Category 5: 2D FFT Spectral Resampling & Ground-State Tracking
    # --------------------------------------------------------------------------
    ParamSpec(
        name="fft_interpolate",
        default=True,
        type=bool,
        aliases=("interpolate", "apply_fft_interp", "fourier_interp"),
        section="GSFE",
        category="5. 2D FFT Spectral Resampling & Ground-State Tracking",
        description=(
            'Apply 2D Fast Fourier Transform (FFT) spectral resampling on '
            'periodic sliding fields.'
        ),
    ),
    ParamSpec(
        name="interp_spacing",
        default=0.04,
        type=float,
        aliases=("sampling_step", "grid_spacing", "realspace_step"),
        section="GSFE",
        category="5. 2D FFT Spectral Resampling & Ground-State Tracking",
        description=(
            'Target real-space display/interpolation spacing in Angstroms '
            'across in-plane lattice vectors.'
        ),
    ),
    ParamSpec(
        name="export_ground_state",
        default=True,
        type=bool,
        aliases=("save_ground_state", "output_ground_state", "save_min_poscar"),
        section="GSFE",
        category="5. 2D FFT Spectral Resampling & Ground-State Tracking",
        description=(
            'Locate the lowest sampled stacking configuration and export '
            'its relaxed POSCAR structure.'
        ),
    ),
    ParamSpec(
        name="ground_state_filename",
        default=None,
        type=str,
        aliases=("ground_state_file", "min_structure_file"),
        section="GSFE",
        category="5. 2D FFT Spectral Resampling & Ground-State Tracking",
        description=(
            'Custom destination filename for the exported ground-state '
            "POSCAR (defaults to '{prefix}_min_stacking.vasp')."
        ),
        is_path=True,
    ),

    # --------------------------------------------------------------------------
    # Category 6: Publication Graphics & Supercell Tiling Style
    # --------------------------------------------------------------------------
    ParamSpec(
        name="plot_tile",
        default=[2, 2],
        type=list,
        aliases=("tile", "supercell_tile", "tile_mesh"),
        section="GSFE",
        category="6. Publication Graphics & Supercell Tiling Style",
        description=(
            'Supercell repetition factors [m, n] along slip directions for '
            'seamless contour and vector rendering.'
        ),
    ),
    ParamSpec(
        name="show_contour",
        default=True,
        type=bool,
        aliases=("contour", "draw_contours"),
        section="GSFE",
        category="6. Publication Graphics & Supercell Tiling Style",
        description=(
            'Overlay discrete contour lines on top of continuous Gouraud '
            'pseudocolor surface maps.'
        ),
    ),
    ParamSpec(
        name="contour_levels",
        default=5,
        type=int,
        aliases=("levels", "num_contours"),
        section="GSFE",
        category="6. Publication Graphics & Supercell Tiling Style",
        description=(
            'Number of discrete contour levels (set to 0 to completely '
            'suppress contour lines).'
        ),
    ),
    ParamSpec(
        name="color_map",
        default="jet",
        type=str,
        aliases=("cmap", "colormap", "palette"),
        section="GSFE",
        category="6. Publication Graphics & Supercell Tiling Style",
        description=(
            'Matplotlib colormap palette conforming strictly to SlidingKit '
            "publication conventions ('jet', 'viridis', etc.)."
        ),
    ),
    # --------------------------------------------------------------------------
    # Category 7: Checkpoint Continuation & Output Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="GSFE",
        category="7. Checkpoint Continuation & Deliverables",
        description=(
            'Resume interrupted GSFE calculations from local '
            'checkpoint.json file.'
        ),
    ),
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("output_gsfe_file", "output_file", "report_file"),
        section="GSFE",
        category="7. Checkpoint Continuation & Deliverables",
        description=(
            'Custom destination path for the formatted ASCII GSFE '
            'curve/surface data report.'
        ),
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("output_gsfe_plot", "plot_file"),
        section="GSFE",
        category="7. Checkpoint Continuation & Deliverables",
        description=(
            'Custom destination path for the diagnostic 1D curve or 2D '
            'contour PDF/PNG figure.'
        ),
        is_path=True,
    ),
]

SPECS: List[ParamSpec] = GSFE_SPECS

DEFAULT_GSFE_PARAMS: Dict[str, Any] = specs_to_defaults(GSFE_SPECS)
GSFE_ALIASES: Dict[str, str] = specs_to_aliases(GSFE_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in GSFE_SPECS}

_SELECTOR_STR_KEYS = (
    "select_atoms",
    "select_species",
    "select_x_range",
    "select_y_range",
    "select_z_range",
    "slide_atoms",
    "fixed_atoms",
)


def _normalize_selector_value(val: Any) -> Optional[str]:
    """
    Normalizes user-supplied AtomSelector arguments (str, list, tuple, or ndarray)
    into a bracket-free string compatible with AtomSelector.resolve_groups()
    and AtomSelector.parse_range().

    Parameters
    ----------
    val : Any
        Input selection specification provided via CLI or manifest dict.

    Returns
    -------
    Optional[str]
        Cleaned, unbracketed string query or None if unbounded.
    """
    if val is None:
        return None
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned or cleaned.lower() in ("none", "null"):
            return None
        return cleaned
    if isinstance(val, (list, tuple, np.ndarray)):
        if len(val) == 0:
            return None
        # Handle nested sequences: treat outer sequence as semicolon-separated channels
        if isinstance(val[0], (list, tuple, np.ndarray)):
            channels = [
                ", ".join(str(item).strip() for item in sub if str(item).strip())
                for sub in val
            ]
            return " ; ".join(ch for ch in channels if ch) or None
        return ", ".join(str(x).strip() for x in val if str(x).strip()) or None
    return str(val).strip()


def resolve_gsfe_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against GSFE defaults, resolves aliases,
    standardizes coordinate selections into AtomSelector-compliant strings,
    and enforces deterministic typing across all physical sub-domains.

    Parameters
    ----------
    user_params : Optional[Dict[str, Any]]
        Raw user input parameters.

    Returns
    -------
    Dict[str, Any]
        Deterministic, validated configuration dictionary.
    """
    resolved = {
        key: list(value) if isinstance(value, list) else value
        for key, value in DEFAULT_GSFE_PARAMS.items()
    }
    for key, value in (user_params or {}).items():
        canonical = GSFE_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
        spec = _SPEC_MAP.get(canonical)
        if canonical in ('grid_mesh', 'plot_tile'):
            if isinstance(value, str):
                value = value.strip('[]() ').replace(',', ' ').split()
            if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
                raise ValueError(f'{canonical} requires exactly two integers')
            converted = []
            for number in value:
                numeric = float(number)
                if (isinstance(number, (bool, np.bool_)) or not np.isfinite(numeric)
                        or int(numeric) != numeric):
                    raise ValueError(f'{canonical} requires integer dimensions')
                converted.append(int(numeric))
            resolved[canonical] = converted
        elif canonical in _SELECTOR_STR_KEYS:
            resolved[canonical] = _normalize_selector_value(value)
        elif canonical == 'path_segments':
            if value is None or str(value).strip().lower() in ('', 'none', 'null'):
                resolved[canonical] = None
            elif isinstance(value, (list, tuple)):
                resolved[canonical] = ' '.join(map(str, value))
            else:
                resolved[canonical] = str(value).strip()
        elif canonical == 'slide_layer':
            if str(value).lower() in ('top', 'upper', 'bottom', 'lower'):
                resolved[canonical] = str(value).lower()
            else:
                numeric = float(value)
                if not np.isfinite(numeric) or numeric != int(numeric) or numeric < 0:
                    raise ValueError('slide_layer must be a nonnegative integer')
                resolved[canonical] = int(numeric)
        elif spec is None:
            resolved[canonical] = value
        elif value is None or str(value).strip().lower() in ('none', 'null'):
            if spec.default is not None:
                raise ValueError(f'{canonical} cannot be None')
            resolved[canonical] = None
        elif spec.type is bool:
            normalized = str(value).strip().lower().strip('.')
            if normalized not in ('true', 't', '1', 'yes', 'on',
                                   'false', 'f', '0', 'no', 'off'):
                raise ValueError(f'{canonical} requires a boolean')
            resolved[canonical] = normalized in ('true', 't', '1', 'yes', 'on')
        elif spec.type in (int, float):
            numeric = float(value)
            if not np.isfinite(numeric):
                raise ValueError(f'{canonical} must be finite')
            if spec.type is int and (isinstance(value, bool) or int(numeric) != numeric):
                raise ValueError(f'{canonical} requires an integer')
            resolved[canonical] = spec.type(numeric)
        else:
            text = str(value).strip()
            if spec.choices is not None:
                text = text.lower()
                if text not in spec.choices:
                    raise ValueError(f'{canonical} must be one of {spec.choices}')
            resolved[canonical] = text
    for key in ('force_tol', 'max_iters', 'z_gap_threshold', 'interp_spacing'):
        if resolved[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if min(resolved['grid_mesh']) < 3:
        raise ValueError('grid_mesh dimensions must be >= 3')
    if min(resolved['plot_tile']) < 1:
        raise ValueError('plot_tile dimensions must be positive')
    if resolved.get('contour_levels', 5) < 0:
        raise ValueError('contour_levels must be nonnegative')
    if resolved["calc_polarization"]:
        if resolved["path_segments"] is not None:
            raise ValueError("calc_polarization requires grid_mesh, omit path_segments")
        if resolved.get("potential_type", "mace_field") != "mace_field":
            raise ValueError("calc_polarization requires potential_type=mace_field")
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for GSFE calculations.

    Parameters
    ----------
    output_filename : Union[str, Path], default="task.in"
        Destination file path for the exported template.

    Returns
    -------
    Path
        Resolved filesystem path of the written template.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="gsfe", output_filename=output_filename, custom_specs=GSFE_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "GSFE_SPECS",
    "SPECS",
    "DEFAULT_GSFE_PARAMS",
    "GSFE_ALIASES",
    "resolve_gsfe_params",
    "generate_template",
]