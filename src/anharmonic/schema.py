"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI introspection
     and global controller task catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Enforces uniform 'word1_word2' naming (pair_cutoff, disp_step, asr_mode,
     asr_iters, calculate_scattering, qpoint_mesh, smearing_width, auto_relax)
     while preserving legacy aliases.
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Complete ParamSpec Definitions & Physical Guardrails:
   - Separates `calc_sparse_tol` (calculation threshold for 3-phonon matrix
     elements) from `sparse_threshold` (export threshold for .txt files).
   - Separates `freq_cutoff_thz` (mode exclusion threshold) from
     `freq_regularization_thz` (numerical floor for denominator regularisation).
   - Includes full triplet cutoff, ASR tolerance, and reciprocal grid settings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.core.task_policy import (
    ANHARMONIC_ALIASES_CORE,
    _has_all_force_constants,
)
from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "anharmonic"
TASK_ALIASES = ANHARMONIC_ALIASES_CORE
TASK_DESCRIPTION: str = (
    "Third-order anharmonic force constant (IFC3) tensor extraction, 3-phonon "
    "phase space, lifetimes, and RTA or iterative thermal conductivity."
)

# ==============================================================================
# Canonical Parameter Specifications for Anharmonic Lattice Dynamics
# ==============================================================================

ANHARMONIC_SPECS: List[ParamSpec] = [
    derivative_spec(TASK_NAME),
    # --------------------------------------------------------------------------
    # Category 1: Core Engine & Structural Pre-Conditioning
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="anharmonic",
        type=str,
        aliases=("prefix", "output_name"),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Prefix prepended to generated IFC3 tensors, BTE scattering logs, and summary figures.",
        is_path=True,
    ),
    ParamSpec(
        name="input_fc3_file", default=None, type=str, is_path=True,
        section="ANHARMONIC", description="Read Phono3py HDF5 or CANVAS NPZ IFC3.",
    ),
    ParamSpec(
        name="fc3_supercell_file", default=None, type=str, is_path=True,
        section="ANHARMONIC", description="Supercell POSCAR in input_fc3_file order.",
    ),
    ParamSpec(
        name="output_fc3_file", default=None, type=str, is_path=True,
        section="ANHARMONIC", description="Additional Phono3py IFC3 HDF5 output.",
    ),
    ParamSpec(
        name="input_fc2_file", default=None, type=str, is_path=True,
        section="ANHARMONIC", description="Read Phonopy IFC2 for three-phonon scattering.",
    ),
    ParamSpec(
        name="fc2_supercell_file", default=None, type=str, is_path=True,
        section="ANHARMONIC", description="Supercell POSCAR in input_fc2_file order.",
    ),
    ParamSpec(
        name="output_fc2_file", default=None, type=str, is_path=True,
        section="ANHARMONIC", description="Additional Phonopy FC2 HDF5 or text output.",
    ),
    ParamSpec(
        name="auto_relax",
        default=True,
        type=bool,
        aliases=("pre_relax", "opt_first"),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Automatically relax internal atomic coordinates prior to finite-difference displacements.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "ftol", "force_tolerance"),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Atomic force residual convergence tolerance (eV/Angstrom). [Active only when auto_relax=True].",
    ),
    ParamSpec(
        name="symmetry_prec",
        default=1e-5,
        type=float,
        aliases=("symprec", "sym_prec", "symmetry_tol"),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Space-group tolerance in Angstroms. Stencil matching uses at most 1e-8 Angstrom.",
    ),
    ParamSpec(
        name="displacement_symmetry", default=True, type=bool,
        section="ANHARMONIC",
        description="Reduce equivalent IFC2 and IFC3 finite displacements.",
    ),
    ParamSpec(
        name="symmetry_check", default=False, type=bool,
        section="ANHARMONIC",
        description="Test force covariance before displacement reduction.",
    ),
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Resume interrupted supercell force evaluations from local checkpoint file.",
    ),
    ParamSpec(
        name="checkpoint_file",
        default="checkpoint.json",
        type=str,
        aliases=("checkpoint", "ckpt_file"),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Destination path for state persistence checkpoint JSON file.",
        is_path=True,
    ),
    ParamSpec(
        name="checkpoint_interval",
        default=20,
        type=int,
        aliases=("ckpt_interval",),
        section="ANHARMONIC",
        category="1. Core Engine & Structural Pre-Conditioning",
        description="Number of displacement evaluations between checkpoint flushes to disk.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Supercell Geometry & Third-Order Finite Displacements
    # --------------------------------------------------------------------------
    ParamSpec(
        name="supercell_matrix",
        default=[2, 2, 2],
        type=list,
        aliases=("supercell", "sc_matrix", "scaling_matrix"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Diagonal repetitions [Nx, Ny, Nz] or 3x3 expansion matrix for the 3rd-order supercell.",
    ),
    ParamSpec(
        name="pair_cutoff",
        default=4.5,
        type=float,
        aliases=("cutoff", "r_cut", "rcut", "cutoff_radius", "third_order_cutoff"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Real-space pair cutoff radius R_cut in Angstroms for filtering active atomic triplets.",
    ),
    ParamSpec(
        name="triplet_cutoff",
        default=None,
        type=float,
        aliases=("r_triplet", "triplet_rcut"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Optional maximum diameter cutoff (Angstroms) across all 3 triplet pair separations max(d_jk, d_ji, d_ki).",
    ),
    ParamSpec(
        name="disp_step",
        default=0.03,
        type=float,
        aliases=("h", "delta", "displacement", "finite_disp"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Central-difference displacement amplitude h in Angstroms for force evaluation.",
    ),
    ParamSpec(
        name="asr_mode",
        default="iterative",
        type=str,
        choices=["iterative", "simple", "none"],
        aliases=("asr", "asr_type"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description=(
            "Acoustic sum rule for generated IFC2 and IFC3. Choose iterative, "
            "simple (one IFC3 sweep), or none. Set explicitly to project imports."
        ),
    ),
    ParamSpec(
        name="s3_symmetrize", default=True, type=bool, section="ANHARMONIC",
        aliases=("s3_permutation", "s3_symmetry"),
        description="Project IFC3 onto periodic permutations of all three atom legs.",
    ),
    ParamSpec(
        name="asr_iters",
        default=25,
        type=int,
        aliases=("fc3_asr_iters", "asr_max_iters"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Maximum coupled projection sweeps for 3rd-order translational invariance. [Active when asr_mode='iterative'].",
    ),
    ParamSpec(
        name="asr_tol",
        default=1e-7,
        type=float,
        aliases=("asr_tolerance", "fc3_asr_tol"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Residual maximum translational drift convergence threshold (eV/Angstrom^3) for iterative ASR.",
    ),
    ParamSpec(
        name="sparse_threshold",
        default=1e-5,
        type=float,
        aliases=("sparse_tol", "output_sparse_tol"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Magnitude threshold (eV/Angstrom^3) strictly for writing non-zero elements to plain-text dumps.",
    ),
    ParamSpec(
        name="calc_sparse_tol",
        default=1e-12,
        type=float,
        aliases=("active_block_tol", "calculation_sparse_tol"),
        section="ANHARMONIC",
        category="2. Supercell Geometry & Third-Order Finite Displacements",
        description="Maximum absolute component threshold for active IFC3 block participation in 3-phonon scattering integration.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Harmonic 2nd-Order Base (for Phonon Eigenstates)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="ifc2_supercell",
        default=None,
        type=list,
        aliases=("fc2_supercell", "harmonic_supercell"),
        section="ANHARMONIC",
        category="3. Harmonic 2nd-Order Base (for Phonon Eigenstates)",
        description="Supercell scaling for harmonic 2nd-order FC2 (defaults to matching supercell_matrix).",
    ),
    ParamSpec(
        name="ifc2_disp",
        default=0.01,
        type=float,
        aliases=("fc2_disp", "harmonic_disp"),
        section="ANHARMONIC",
        category="3. Harmonic 2nd-Order Base (for Phonon Eigenstates)",
        description="Finite-displacement amplitude in Angstroms for evaluating harmonic 2nd-order force constants.",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Three-Phonon Scattering & BTE Thermal Transport
    # --------------------------------------------------------------------------
    ParamSpec(
        name="calculate_scattering",
        default=True,
        type=bool,
        aliases=("bte", "scattering", "calc_scattering", "thermal_conductivity"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Master switch: solve 3-phonon Boltzmann Transport Equation (BTE) for lifetimes and thermal conductivity.",
    ),
    ParamSpec(
        name="qpoint_symmetry", default=True, type=bool, section="ANHARMONIC",
        description="Reuse rates at equivalent external q points on a compatible mesh.",
    ),
    ParamSpec(
        name="triplet_symmetry", default=True, type=bool, section="ANHARMONIC",
        description="Reduce internal q pairs by the little group and allowed exchange.",
    ),
    ParamSpec(
        name="scattering_memory_mb", default=128, type=int, section="ANHARMONIC",
        description="MiB budget for vertices, phase cache and BTE rows.",
    ),
    ParamSpec(
        name="qpoint_mesh",
        default=[10, 10, 10],
        type=list,
        aliases=("q_mesh", "mesh", "kmesh", "qmesh"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Uniform q-point mesh divisions [N1, N2, N3] for Brillouin zone integration.",
    ),
    ParamSpec(
        name="q_grid_type",
        default="gamma",
        type=str,
        choices=["gamma", "mp"],
        aliases=("grid_type", "mesh_type"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Brillouin zone sampling grid type: 'gamma' or 'mp' (Monkhorst-Pack, shifted on even axes).",
    ),
    ParamSpec(
        name="temperatures",
        default=[100.0, 300.0, 500.0, 700.0, 1000.0],
        type=list,
        aliases=("temp_list", "t_grid", "temperatures_k"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Temperature grid in Kelvin for evaluating mode linewidths, lifetimes, and thermal conductivity.",
    ),
    ParamSpec(
        name="reference_temperature",
        default=300.0,
        type=float,
        aliases=("temp", "temperature", "temperature_k"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Reference temperature in Kelvin for modal scattering spectrum and lifetime plotting.",
    ),
    ParamSpec(
        name="ifc3_interpolation", default="joint", type=str,
        choices=["joint", "r0_average"], section="ANHARMONIC",
        description="Use joint triplet images or three-origin pair averages.",
    ),
    ParamSpec(
        name="integration_method", default="gaussian", type=str,
        choices=["gaussian", "tetrahedron"], section="ANHARMONIC",
        description="Energy-conservation weights for cubic and isotope scattering.",
    ),
    ParamSpec(
        name="isotope_scattering", default=False, type=bool,
        section="ANHARMONIC",
        description="Tamura scattering with natural or supplied variances.",
    ),
    ParamSpec(
        name="mass_variances", default=None, type=list, section="ANHARMONIC",
        description="Optional dimensionless mass variances, one or one per basis atom.",
    ),
    ParamSpec(
        name="bte_solver", default="rta", type=str, choices=["rta", "iterative"],
        section="ANHARMONIC",
        description="Relaxation-time approximation or iterative linearized BTE.",
    ),
    ParamSpec(
        name="input_fc4_file", default=None, type=str, is_path=True,
        section="ANHARMONIC",
        description="Ordered primitive-image IFC4 NPZ for small-grid Gaussian RTA.",
    ),
    ParamSpec(
        name="transport_direction", default=None, type=list, section="ANHARMONIC",
        description="Cartesian direction for mode conductivity and projected paths.",
    ),
    ParamSpec(
        name="boundary_mfp_nm", default=None, type=float, section="ANHARMONIC",
        description="Optional diffuse boundary scattering length in nm.",
    ),
    ParamSpec(
        name="bte_tolerance", default=1e-8, type=float, section="ANHARMONIC",
        description="Relative residual target per Cartesian driving direction.",
    ),
    ParamSpec(
        name="bte_max_iterations", default=500, type=int, section="ANHARMONIC",
        description="Maximum GMRES inner iterations for each driving direction.",
    ),
    ParamSpec(
        name="smearing_width",
        default=0.10,
        type=float,
        aliases=("sigma", "smearing", "broadening"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Gaussian smearing width in THz for 3-phonon energy conservation delta functions.",
    ),
    ParamSpec(
        name="freq_cutoff_thz",
        default=0.05,
        type=float,
        aliases=("cutoff_thz", "low_freq_cutoff", "mode_exclusion_threshold"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Acoustic mode exclusion threshold in THz below which singular Gamma-point modes are masked.",
    ),
    ParamSpec(
        name="freq_regularization_thz",
        default=0.02,
        type=float,
        aliases=("freq_reg", "denominator_floor", "frequency_regularization"),
        section="ANHARMONIC",
        category="4. Three-Phonon Scattering & BTE Thermal Transport",
        description="Numerical denominator regularization floor (THz) preventing division-by-zero singularities.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Output Files & Visualization Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("report_file", "output_report_file"),
        section="ANHARMONIC",
        category="5. Output Files & Visualization Deliverables",
        description="Destination path for formatted ASCII anharmonic audit report (defaults to {prefix}_report.txt).",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("plot_file", "summary_plot"),
        section="ANHARMONIC",
        category="5. Output Files & Visualization Deliverables",
        description="Destination path for 4-panel publication diagnostic summary PDF (defaults to {prefix}_summary.pdf).",
        is_path=True,
    ),
    ParamSpec(
        name="print_interval",
        default=20,
        type=int,
        aliases=("log_interval",),
        section="ANHARMONIC",
        category="5. Output Files & Visualization Deliverables",
        description="Console logging frequency (number of triplet evaluations between stdout updates).",
    ),
]

SPECS: List[ParamSpec] = ANHARMONIC_SPECS

TRANSPORT_OPTIONS = (
    "symmetry_prec", "qpoint_symmetry", "triplet_symmetry", "scattering_memory_mb",
    "ifc3_interpolation", "integration_method", "isotope_scattering", "mass_variances",
    "input_fc4_file", "transport_direction", "boundary_mfp_nm",
    "bte_solver", "bte_tolerance", "bte_max_iterations",
)

DEFAULT_ANHARMONIC_PARAMS: Dict[str, Any] = specs_to_defaults(ANHARMONIC_SPECS)
ANHARMONIC_ALIASES: Dict[str, str] = specs_to_aliases(ANHARMONIC_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in ANHARMONIC_SPECS}


def _parse_3int_list(val: Any, default: Sequence[int] = (2, 2, 2)) -> List[int]:
    """Normalizes an integer scalar, string, tuple, or diagonal matrix into [Nx, Ny, Nz]."""
    if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
        return list(default)
    if isinstance(val, str):
        text = val.strip("[]() ").lower().replace(",", " ").replace("x", " ")
        val = text.split()
    arr = np.asarray(val, dtype=float)
    if arr.shape == (3, 3):
        if not np.array_equal(arr, np.diag(np.diag(arr))):
            raise ValueError("A mesh matrix must be diagonal.")
        arr = np.diag(arr)
    if arr.size == 1:
        arr = np.repeat(arr.ravel(), 3)
    if (arr.shape != (3,) or not np.isfinite(arr).all()
            or np.any(arr <= 0) or np.any(arr != np.rint(arr))):
        raise ValueError("Specify one or three positive integer divisions.")
    return [int(value) for value in arr]


def _normalize_temperature_list(val: Any) -> List[float]:
    """Normalize finite non-negative temperatures without changing their values."""
    if val is None:
        return [100.0, 300.0, 500.0, 700.0, 1000.0]
    if isinstance(val, (int, float, np.number)):
        temps = [float(val)]
    elif isinstance(val, str):
        temps = [float(t) for t in val.replace(" ", ",").split(",") if t.strip()]
    elif isinstance(val, (list, tuple, np.ndarray)):
        temps = [float(t) for t in val]
    else:
        raise ValueError("temperatures must be a scalar, string, or sequence.")
    if any(not np.isfinite(t) or t < 0 for t in temps):
        raise ValueError("temperatures must be finite and non-negative.")
    return sorted(set(temps)) if temps else [300.0]


def resolve_anharmonic_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Validates and canonicalizes user parameters against anharmonic defaults,
    resolves aliases, standardizes supercells/grids, and enforces deterministic typing.
    """
    resolved = DEFAULT_ANHARMONIC_PARAMS.copy()
    if not user_params:
        user_params = {}

    for key, val in user_params.items():
        canonical = ANHARMONIC_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

        if canonical == 'ifc2_supercell' and val is None:
            resolved[canonical] = None
        elif canonical in ("supercell_matrix", "ifc2_supercell") and (
            np.shape(val) == (3, 3)
        ):
            matrix = np.asarray(val, dtype=float)
            if (not np.isfinite(matrix).all() or not np.equal(matrix, np.rint(matrix)).all()
                    or np.linalg.det(matrix) <= 0):
                raise ValueError(f"{canonical} requires an invertible integer 3×3 matrix.")
            if (np.array_equal(matrix, np.diag(np.diag(matrix)))
                    and np.all(np.diag(matrix) > 0)):
                resolved[canonical] = _parse_3int_list(matrix)
            else:
                resolved[canonical] = matrix.astype(int).tolist()
        elif canonical in ("supercell_matrix", "ifc2_supercell", "qpoint_mesh"):
            resolved[canonical] = _parse_3int_list(
                val, default=DEFAULT_ANHARMONIC_PARAMS.get(canonical, [2, 2, 2])
            )
        elif canonical == "temperatures":
            resolved[canonical] = _normalize_temperature_list(val)
        elif canonical in (
            "displacement_symmetry", "symmetry_check", "qpoint_symmetry",
            "triplet_symmetry", "isotope_scattering", "s3_symmetrize", "auto_plot",
        ):
            from canvas.io.values import parse_bool as _parse_bool

            resolved[canonical] = _parse_bool(val, canonical)
        elif canonical in ("scattering_memory_mb", "bte_max_iterations"):
            try:
                number = float(val)
            except (ValueError, TypeError):
                number = 0
            if (
                isinstance(val, (bool, np.bool_)) or not number.is_integer()
                or number < 1
            ):
                raise ValueError(f"{canonical} must be a positive integer.")
            resolved[canonical] = int(number)
        elif canonical == "asr_mode":
            mode = str(val).strip().lower()
            if mode in ("off", "false"):
                mode = "none"
            if mode not in _SPEC_MAP[canonical].choices:
                raise ValueError("asr_mode must be none, simple or iterative.")
            resolved[canonical] = mode
        elif canonical == "transport_direction" and val is not None:
            axis = np.asarray(_SPEC_MAP[canonical].cast(val), dtype=float)
            if (axis.shape != (3,) or not np.isfinite(axis).all()
                    or not np.max(np.abs(axis))):
                raise ValueError(
                    "transport_direction requires a nonzero Cartesian vector."
                )
            resolved[canonical] = axis.tolist()
        elif canonical == "boundary_mfp_nm":
            if str(val).strip().lower() in ("none", "null"):
                resolved[canonical] = None
                continue
            try:
                length = float(val)
            except (ValueError, TypeError):
                length = 0
            if (
                isinstance(val, (bool, np.bool_))
                or not np.isfinite(length)
                or length <= 0
            ):
                raise ValueError("boundary_mfp_nm must be finite and positive.")
            resolved[canonical] = length
        elif canonical == "bte_tolerance":
            try:
                value = float(val)
            except (ValueError, TypeError):
                value = 0.0
            if not 0.0 < value < 1.0:
                raise ValueError("bte_tolerance must lie strictly between 0 and 1.")
            resolved[canonical] = value
        elif canonical in (
            "ifc3_interpolation", "integration_method", "q_grid_type", "bte_solver"
        ):
            value = str(val).strip().lower()
            choices = _SPEC_MAP[canonical].choices
            if value not in choices:
                raise ValueError(f"Choose {canonical} from {choices}.")
            resolved[canonical] = value
        elif canonical == "mass_variances":
            if val is None or str(val).strip().lower() in ("none", "null"):
                resolved[canonical] = None
            else:
                if isinstance(val, str):
                    val = val.strip("()[] ").replace(",", " ").split()
                values = np.atleast_1d(np.asarray(val, dtype=float))
                if (
                    values.ndim != 1 or not values.size
                    or not np.isfinite(values).all() or (values < 0).any()
                ):
                    raise ValueError("Specify finite non-negative mass_variances.")
                resolved[canonical] = values.tolist()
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

    # Default fallback: ifc2_supercell inherits supercell_matrix if not explicitly configured
    if resolved.get("ifc2_supercell") is None:
        resolved["ifc2_supercell"] = list(resolved["supercell_matrix"])

    for order in (2, 3):
        if bool(resolved[f"input_fc{order}_file"]) != bool(
            resolved[f"fc{order}_supercell_file"]
        ):
            raise ValueError(
                f"Specify input_fc{order}_file and fc{order}_supercell_file together."
            )
    if resolved["input_fc2_file"] or resolved["input_fc3_file"]:
        # Imported force constants refer to the supplied geometry.
        resolved["auto_relax"] = False

    for key in ("checkpoint_interval", "print_interval", "asr_iters"):
        if resolved[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("asr_tol", "sparse_threshold", "calc_sparse_tol"):
        if not np.isfinite(resolved[key]) or resolved[key] < 0:
            raise ValueError(f"{key} must be finite and non-negative.")
    for key in ("ifc2_disp", "force_tol"):
        if not np.isfinite(resolved[key]) or resolved[key] <= 0:
            raise ValueError(f"{key} must be finite and positive.")

    if (
        resolved["calculate_scattering"]
        and resolved["integration_method"] == "tetrahedron"
        and min(resolved["qpoint_mesh"]) < 2
    ):
        raise ValueError(
            "Tetrahedron integration requires a 3D mesh with every axis >= 2. "
            "Use integration_method=gaussian for a plane or line."
        )

    if (
        resolved["calculate_scattering"] and resolved["bte_solver"] == "iterative"
        and resolved["q_grid_type"] == "mp"
        and any(n % 2 == 0 for n in resolved["qpoint_mesh"])
    ):
        raise ValueError(
            "Iterative BTE needs a mesh closed under momentum addition. "
            "Use q_grid_type=gamma or odd mesh divisions."
        )

    if resolved["input_fc4_file"]:
        if not any(
            ANHARMONIC_ALIASES.get(key, key) == "qpoint_mesh"
            for key in (str(k).strip().lower() for k in user_params)
        ):
            raise ValueError(
                "Direct IFC4 summation scales as Nq^3. Set a small explicit "
                "qpoint_mesh, e.g. [2, 2, 2]."
            )
        if (not resolved["calculate_scattering"] or resolved["bte_solver"] != "rta"
                or resolved["q_grid_type"] != "gamma"
                or resolved["integration_method"] != "gaussian"):
            raise ValueError(
                "input_fc4_file requires calculate_scattering, bte_solver=rta, "
                "q_grid_type=gamma and integration_method=gaussian."
            )
        resolved["auto_relax"] = False

    if resolved["transport_direction"] and not resolved["calculate_scattering"]:
        raise ValueError("transport_direction requires calculate_scattering.")

    # Physical boundary validations
    if not np.isfinite(resolved["symmetry_prec"]) or resolved["symmetry_prec"] <= 0:
        raise ValueError("[Anharmonic Schema] 'symmetry_prec' must be finite and positive.")
    if not np.isfinite(resolved["pair_cutoff"]) or resolved["pair_cutoff"] <= 0.5:
        raise ValueError(
            f"[Anharmonic Schema] 'pair_cutoff' must be > 0.5 Å (got {resolved['pair_cutoff']})."
        )
    if resolved.get("triplet_cutoff") is not None and (
        not np.isfinite(resolved["triplet_cutoff"]) or resolved["triplet_cutoff"] <= 0.5
    ):
        raise ValueError(
            f"[Anharmonic Schema] 'triplet_cutoff' must be > 0.5 Å (got {resolved['triplet_cutoff']})."
        )
    if not (1e-4 <= resolved["disp_step"] <= 0.25):
        raise ValueError(
            f"[Anharmonic Schema] 'disp_step' must be in [1e-4, 0.25] Å (got {resolved['disp_step']})."
        )
    if not np.isfinite(resolved["smearing_width"]) or resolved["smearing_width"] <= 0.0:
        raise ValueError(
            f"[Anharmonic Schema] 'smearing_width' must be strictly positive (got {resolved['smearing_width']})."
        )
    if not np.isfinite(resolved["freq_cutoff_thz"]) or resolved["freq_cutoff_thz"] <= 0.0:
        raise ValueError(
            f"[Anharmonic Schema] 'freq_cutoff_thz' must be strictly positive (got {resolved['freq_cutoff_thz']})."
        )
    if (not np.isfinite(resolved["freq_regularization_thz"])
            or resolved["freq_regularization_thz"] <= 0.0):
        raise ValueError(
            f"[Anharmonic Schema] 'freq_regularization_thz' must be strictly positive (got {resolved['freq_regularization_thz']})."
        )

    # Ensure reference_temperature is present in the temperatures list
    ref_t = float(resolved.get("reference_temperature", 300.0))
    if not np.isfinite(ref_t) or ref_t < 0:
        raise ValueError("reference_temperature must be finite and non-negative.")
    temps = resolved["temperatures"]
    if ref_t not in temps:
        temps = sorted(temps + [ref_t])
    resolved["temperatures"] = temps
    resolved["reference_temperature"] = ref_t

    # Backward-compatibility bridge for legacy sub-solvers and engine references
    resolved["cutoff"] = resolved["pair_cutoff"]
    resolved["r_cut"] = resolved["pair_cutoff"]
    resolved["rcut"] = resolved["pair_cutoff"]
    resolved["h"] = resolved["disp_step"]
    resolved["delta"] = resolved["disp_step"]
    resolved["finite_disp"] = resolved["disp_step"]
    resolved["displacement"] = resolved["disp_step"]
    resolved["supercell"] = resolved["supercell_matrix"]
    resolved["sc_matrix"] = resolved["supercell_matrix"]
    resolved["q_mesh"] = resolved["qpoint_mesh"]
    resolved["mesh"] = resolved["qpoint_mesh"]
    resolved["qmesh"] = resolved["qpoint_mesh"]
    resolved["sigma"] = resolved["smearing_width"]
    resolved["smearing"] = resolved["smearing_width"]
    resolved["temp"] = resolved["reference_temperature"]
    resolved["temperature"] = resolved["reference_temperature"]
    resolved["symprec"] = resolved["symmetry_prec"]
    resolved["fmax"] = resolved["force_tol"]
    resolved["bte"] = resolved["calculate_scattering"]

    if (resolved["ifc3_interpolation"] == "r0_average"
            and resolved["triplet_cutoff"] is not None):
        raise ValueError("A finite triplet_cutoff requires ifc3_interpolation=joint.")
    resolved["derivative_method"] = requested_method(resolved)
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for Anharmonic calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="anharmonic", output_filename=output_filename, custom_specs=ANHARMONIC_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "ANHARMONIC_SPECS",
    "SPECS",
    "ANHARMONIC_ALIASES",
    "DEFAULT_ANHARMONIC_PARAMS",
    "resolve_anharmonic_params",
    "generate_template",
]
