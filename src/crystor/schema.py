r"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on lattice_dim, target_phases, target_pressure, symmetry_groups,
     random_seed, relax_atoms, relax_cell, force_tol, energy_tol, similarity_tol,
     while retaining legacy aliases (dimension, spatial_dim, target_count, fmax).
   - Categorizes parameters into 6 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Mathematical Formulations for Stoichiometry & Multiplicity Scaling:
   - Greatest Common Divisor (GCD) Empirical Formula Reduction:
     Given raw stoichiometric counts $\{n_1, n_2, \dots, n_k\}$, the irreducible
     empirical formula unit is obtained via:
         g = \gcd(n_1, n_2, \dots, n_k), \quad n_i^{\text{red}} = \frac{n_i}{g}
   - Inverse Power-Law Multiplicity Sampling Bias:
     To favor computationally tractable primitive unit cells while exploring
     larger supercells, formula unit multiplicities $Z \in \mathcal{Z}$ are
     sampled with probability:
         P(Z) = \frac{Z^{-\gamma}}{\sum_{Z' \in \mathcal{Z}} (Z')^{-\gamma}}
     where $\gamma =$ z_bias_power.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from canvas.constants import ATOMIC_NUMBER_MAP

from canvas.io.logger import resolve_output_logfile
from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "crystor"
TASK_ALIASES = ('crystal_predictor', 'csp')
TASK_DESCRIPTION: str = "Global crystal structure prediction (AIRSS with symmetry constraints)"

# ==============================================================================
# Canonical Standardized Parameter Specifications for Crystor
# ==============================================================================

CRYSTOR_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Target Stoichiometry & Spatial Topology
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="crystor",
        type=str,
        aliases=("prefix",),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Prefix prepended to generated crystal structures, logs, and summary reports.",
        is_path=False,
    ),
    *[
        ParamSpec(key, value, type(value), section="CRYSTOR", description=help_text)
        for key, value, help_text in (
            ("stress_tol", 0.01, "Maximum residual stress in GPa."),
            ("optimizer_type", "lbfgs", "Native optimizer for single-stage relaxation."),
            ("max_step", 0.20, "Maximum optimization step in Angstrom."),
            ("grad_tol", 1e-6, "Projected gradient stopping threshold."),
            ("min_distance", 0.5, "Relaxation contact distance in Angstrom."),
            ("composition_elements", [], "Enumerate these elements and their mixtures."),
            ("formula_atom_limit", 4, "Largest reduced formula in the composition grid."),
            ("search_seeds", [], "Independent integer seeds including the primary run."),
            ("search_patience", 0, "Stop after this many repeated converged basins."),
            ("skip_duplicates", False, "Skip identical initial periodic structures."),
            ("energy_window_ev_atom", -1.0, "Retain phases within this enthalpy window."),
            ("resume_search", False, "Reuse matching complete composition/seed searches."),
            ("save_database", False, "Store candidate snapshots in materials.sqlite."),
            ("screen_temp_max", 300.0, "Upper QHA temperature in K."),
            ("screen_volume_range", 0.06, "Symmetric QHA volume fraction."),
            ("screen_tasks", [], "Ordered bulk checks: soec, phonon, qha."),
            ("screen_limit", 1, "Maximum candidates evaluated by the property stages."),
            ("hull_limit_ev_atom", 0.05, "Maximum hull distance for downstream checks."),
            ("screen_supercell", [2, 2, 2], "Displacement cell for phonons and QHA."),
            ("screen_mesh", [8, 8, 8], "Integration mesh for phonons and QHA."),
        )
    ],
    ParamSpec(
        name="additional_formulas", default=[], type=list, section="CRYSTOR",
        description="Extra independent compositions under the same search settings.",
    ),
    ParamSpec(
        name="target_formula",
        default="",
        type=str,
        aliases=("composition", "formula", "compound", "stoichiometry"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Target chemical stoichiometry formula (e.g., 'TiO2', 'Ga2O3', 'MoS2').",
    ),
    ParamSpec(
        name="lattice_dim",
        default="3D",
        type=str,
        choices=["0D", "1D", "2D", "3D", "0d", "1d", "2d", "3d"],
        aliases=("dimension", "spatial_dim", "spatial_dimension", "dim", "lattice_dimension"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Lattice periodicity dimension: '3D' (Bulk), '2D' (Slab), '1D' (Rod), or '0D' (Cluster).",
    ),
    ParamSpec(
        name="formula_units",
        default=None,
        type=str,
        aliases=("num_formula_units", "z_value", "z"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Formula unit multiplicity Z strictly scaling the GCD-reduced empirical formula.",
    ),
    ParamSpec(
        name="min_atoms",
        default=None,
        type=int,
        aliases=("min_atom_count", "min_natoms"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Minimum total atom count in unit cell (dynamically constrains allowable Z).",
    ),
    ParamSpec(
        name="max_atoms",
        default=None,
        type=int,
        aliases=("max_atom_count", "max_natoms"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Maximum total atom count in unit cell (dynamically constrains allowable Z).",
    ),
    ParamSpec(
        name="z_bias_power",
        default=1.0,
        type=float,
        aliases=("bias_power", "small_z_bias", "z_decay"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Weight each compatible group/Z pair by Z^(-z_bias_power).",
    ),
    ParamSpec(
        name="symmetry_groups",
        default="1-230",
        type=str,
        aliases=("space_groups", "groups", "spg", "symmetry_range", "layer_groups", "point_groups", "rod_groups"),
        section="CRYSTOR",
        category="1. Target Stoichiometry & Spatial Topology",
        description="Candidate symmetry groups (3D Space Groups 1-230, 2D Layer Groups 1-80, 1D Rod Groups 1-75, 0D Point Groups 1-56).",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Search Budget & Target Population
    # --------------------------------------------------------------------------
    ParamSpec(
        name="target_phases",
        default=10,
        type=int,
        aliases=("target_count", "num_structures", "target_structures", "n_structures", "count"),
        section="CRYSTOR",
        category="2. Search Budget & Target Population",
        description="Target number of unique, deduplicated polymorphs to collect before terminating.",
    ),
    ParamSpec(
        name="max_trials",
        default=30,
        type=int,
        aliases=("max_structures", "max_samples", "struct_attempts"),
        section="CRYSTOR",
        category="2. Search Budget & Target Population",
        description="Maximum local quenching trials allowed before computational budget termination.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Morphological Scaling & External Thermodynamics
    # --------------------------------------------------------------------------
    ParamSpec(
        name="volume_factor",
        default=1.0,
        type=float,
        aliases=("volume_scale", "vol_factor", "packing_factor"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="Scale multiplier applied to empirical atomic covalent packing volumes.",
    ),
    ParamSpec(
        name="volume_fluctuation",
        default=0.15,
        type=float,
        aliases=("volume_jitter", "vol_fluct", "vol_range"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="Random volume perturbation ratio around volume_factor (e.g., 0.15 gives [0.85, 1.15]).",
    ),
    ParamSpec(
        name="target_pressure",
        default=0.0,
        type=float,
        aliases=("pressure", "external_pressure", "pressure_gpa"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="External hydrostatic pressure in GPa (optimizes enthalpy H = E + P*V when > 0).",
    ),
    ParamSpec(
        name="vacuum_buffer",
        default=18.0,
        type=float,
        aliases=("vacuum", "vac", "vacuum_thickness"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="Vacuum padding buffer (Angstroms) for 0D (box), 1D (transverse), and 2D (axial). [Active for 0D, 1D, 2D].",
    ),
    ParamSpec(
        name="cluster_radius",
        default=None,
        type=float,
        aliases=("max_cluster_radius", "radius_0d"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="Maximum bounding sphere radius (Angstroms) for 0D molecular/cluster sampling. [Active only when lattice_dim='0D'].",
    ),
    ParamSpec(
        name="wire_radius",
        default=None,
        type=float,
        aliases=("rod_radius", "nanowire_radius", "cross_section_radius", "radius_1d"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="Maximum cross-sectional cylindrical radius (Angstroms) for 1D nanowire sampling. [Active only when lattice_dim='1D'].",
    ),
    ParamSpec(
        name="layer_thickness",
        default=None,
        type=float,
        aliases=("slab_thickness", "max_thickness", "thickness_2d"),
        section="CRYSTOR",
        category="3. Morphological Scaling & Thermodynamics",
        description="Maximum out-of-plane physical thickness (Angstroms) for 2D layer/slab sampling. [Active only when lattice_dim='2D'].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Steric Exclusion & Random Rejection Sampling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="min_distance_ratio",
        default=0.70,
        type=float,
        aliases=("distance_ratio", "clash_ratio", "contact_ratio"),
        section="CRYSTOR",
        category="4. Steric Exclusion & Rejection Sampling",
        description="Scale factor of covalent bond limits defining hard-sphere exclusion threshold.",
    ),
    ParamSpec(
        name="max_attempts_per_site",
        default=50,
        type=int,
        aliases=("site_attempts", "max_site_attempts"),
        section="CRYSTOR",
        category="4. Steric Exclusion & Rejection Sampling",
        description="Maximum coordinate sampling trials before declaring a Wyckoff site orbit blocked.",
    ),
    ParamSpec(
        name="max_attempts_per_structure",
        default=100,
        type=int,
        aliases=("structure_attempts", "max_trials_per_structure"),
        section="CRYSTOR",
        category="4. Steric Exclusion & Rejection Sampling",
        description="Maximum macro-trials to synthesize a complete collision-free configuration.",
    ),
    ParamSpec(
        name="random_seed",
        default=42,
        type=int,
        aliases=("seed",),
        section="CRYSTOR",
        category="4. Steric Exclusion & Rejection Sampling",
        description="Deterministic pseudo-random state seed for reproducible structure synthesis.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Potential Energy Surface Quenching & Local Relaxation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_atoms",
        default=True,
        type=bool,
        aliases=("quench_relaxation", "quench", "quench_pes", "optimize", "relax", "local_quench"),
        section="CRYSTOR",
        category="5. Potential Energy Surface Quenching",
        description="Enable local potential energy surface quenching via interatomic potential.",
    ),
    ParamSpec(
        name="relax_cell",
        default=True,
        type=bool,
        aliases=("opt_cell", "variable_cell", "vc_relax"),
        section="CRYSTOR",
        category="5. Potential Energy Surface Quenching",
        description="Allow unit cell lattice vectors to deform (auto-adapted by spatial dimension). [Active only when relax_atoms=True].",
    ),
    ParamSpec(
        name="relax_axes",
        default=None,
        type=str,
        choices=["xyz", "xy", "z", "x", "y"],
        aliases=("axes", "deform_axes"),
        section="CRYSTOR",
        category="5. Potential Energy Surface Quenching",
        description="Axes along which cell relaxation is allowed (auto 'xy' for 2D, 'z' for 1D, 'xyz' for 3D). [Active only when relax_cell=True].",
    ),
    ParamSpec(
        name="relax_steps",
        default=60,
        type=int,
        aliases=("max_iters", "quench_steps", "max_quench_steps", "nsteps_quench"),
        section="CRYSTOR",
        category="5. Potential Energy Surface Quenching",
        description="Total optimization update budget shared across all relaxation stages. [Active only when relax_atoms=True].",
    ),
    ParamSpec(
        name="force_tol",
        default=0.02,
        type=float,
        aliases=("force_tolerance", "quench_fmax", "fmax_quench", "fmax"),
        section="CRYSTOR",
        category="5. Potential Energy Surface Quenching",
        description="Maximum atomic force residual threshold (eV/Angstrom) terminating relaxation. [Active only when relax_atoms=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 6: Polymorph Deduplication & Deliverable Exports
    # --------------------------------------------------------------------------
    ParamSpec(
        name="phase_deduplication",
        default=True,
        type=bool,
        aliases=("dedup", "phase_dedup", "deduplicate", "cluster_phases"),
        section="CRYSTOR",
        category="6. Polymorph Deduplication & Deliverables",
        description="Cluster equivalent polymorphs and eliminate duplicate potential energy basins.",
    ),
    ParamSpec(
        name="energy_tol",
        default=0.005,
        type=float,
        aliases=("energy_tolerance", "etol", "energy_window"),
        section="CRYSTOR",
        category="6. Polymorph Deduplication & Deliverables",
        description="Energy/enthalpy per atom window (eV/atom) for clustering identical polymorphs. [Active only when phase_deduplication=True].",
    ),
    ParamSpec(
        name="similarity_tol",
        default=0.95,
        type=float,
        aliases=("similarity_tolerance", "sim_tol", "sim_threshold", "rdf_tol"),
        section="CRYSTOR",
        category="6. Polymorph Deduplication & Deliverables",
        description="RDF cosine threshold for prioritizing comparisons; geometry confirms equivalence. [Active only when phase_deduplication=True].",
    ),
    ParamSpec(
        name="output_directory",
        default="./crystor_output",
        type=str,
        aliases=("output_dir", "outdir", "destination"),
        section="CRYSTOR",
        category="6. Polymorph Deduplication & Deliverables",
        description="Destination folder path for exported structure files and summary reports.",
        is_path=True,
    ),
    ParamSpec(
        name="export_format",
        default="poscar",
        type=str,
        choices=["poscar", "extxyz", "both"],
        aliases=("output_format", "format", "file_format"),
        section="CRYSTOR",
        category="6. Polymorph Deduplication & Deliverables",
        description="Exported structure format: 'poscar' (individual files), 'extxyz' (trajectory), or 'both'.",
    ),

    ParamSpec(name="relax_method", aliases=("quench_strategy",), default="single", type=str,
              choices=["single", "fire_lbfgs"], section="CRYSTOR",
              description="Relaxation method: single uses optimizer_type; fire_lbfgs combines FIRE and guarded L-BFGS."),
    ParamSpec(name="fire_steps", default=50, type=int, section="CRYSTOR",
              description="Maximum FIRE warm-up/recovery steps within the total iteration budget."),
    ParamSpec(name="fire_fmax", aliases=("switch_force_tol",), default=0.5, type=float, section="CRYSTOR",
              description="Atomic force threshold (eV/Angstrom) for leaving FIRE warm-up."),
    ParamSpec(name="relax_restarts", aliases=("max_restarts",), default=1, type=int, section="CRYSTOR",
              description="Maximum recovery attempts for fire_lbfgs; no extra total iterations."),
    ParamSpec(name="stall_window", default=20, type=int, section="CRYSTOR",
              description="Accepted iterations used to detect stalled scaled force/stress residual."),
    ParamSpec(name="stall_relative_improvement", default=0.01, type=float, section="CRYSTOR",
              description="Minimum relative residual improvement over a stall window."),
]

# Additional public controls consumed by the existing engine.
CRYSTOR_SPECS.extend([
    ParamSpec(
        name="in_plane_stress_tol", default=None, type=float, section="CRYSTOR",
        description="Optional surface stress convergence threshold for 2D cells (N/m).",
    ),
    ParamSpec(
        name="axial_force_tol", default=None, type=float, section="CRYSTOR",
        description="Optional axial force convergence threshold for 1D cells (nN).",
    ),
    ParamSpec(
        name="search_strategy", default="airss", type=str, section="CRYSTOR",
        choices=("airss", "airss_basin_hopping", "airss_staged_basin_hopping",
                 "airss_genetic", "airss_pso"),
        description="Use AIRSS, mixed hops, or defer hops until half the budget.",
    ),
    ParamSpec(
        name="group_sampling", default="random", type=str, section="CRYSTOR",
        choices=("random", "stratified", "adaptive"),
        description="Random, stratified or adaptive coverage of feasible group/Z pairs.",
    ),
    ParamSpec(
        name="quench_workers", default=1, type=int, section="CRYSTOR",
        description="Independent CPU processes for fixed-budget AIRSS quenching.",
    ),
    ParamSpec(
        name="mapping_retry_budget", default=4_000_000, type=int,
        section="CRYSTOR",
        description="Mapping steps per finalist retry; zero disables retries.",
    ),
    ParamSpec(
        name="review_candidates", default=0, type=int, section="CRYSTOR",
        description="Number of candidates to export in VASP review priority order.",
    ),
    ParamSpec(
        name="basin_hopping_fraction", default=0.5, type=float, section="CRYSTOR",
        description="Probability of attempting a local hop once a basin is available.",
    ),
    ParamSpec(
        name="basin_hopping_step", default=0.15, type=float, section="CRYSTOR",
        description="Maximum Cartesian displacement in a basin hop (Angstrom).",
    ),
    ParamSpec(
        name="basin_hopping_temperature", default=1000.0, type=float,
        section="CRYSTOR",
        description="Metropolis search temperature (K), zero accepts only downhill or equal hops.",
    ),
    ParamSpec(
        name="stop_on_target_phases", default=True, type=bool, section="CRYSTOR",
        description="Stop once the deduplicated phase quota is reached. Set false to use the full trial budget.",
    ),
    ParamSpec(
        name='preserve_symmetry', default=False, type=bool,
        section='CRYSTOR',
        description='Preserve initial symmetry during local relaxation.',
    ),
])

SPECS: List[ParamSpec] = CRYSTOR_SPECS
DEFAULT_CRYSTOR_PARAMS: Dict[str, Any] = specs_to_defaults(CRYSTOR_SPECS)
CRYSTOR_ALIASES: Dict[str, str] = specs_to_aliases(CRYSTOR_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in CRYSTOR_SPECS}


def parse_composition(formula: str) -> Dict[str, int]:
    """
    Parses chemical formula strings into raw stoichiometric atom count mappings.
    Example: 'TiO2' -> {'Ti': 1, 'O': 2}, 'MoS2' -> {'Mo': 1, 'S': 2}
    """
    clean_formula = formula.replace(" ", "")
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", clean_formula):
        raise ValueError(f"Unsupported chemical formula syntax: {formula!r}; use integer stoichiometry.")
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", clean_formula)
    counts: Dict[str, int] = {}
    for elem, num_str in tokens:
        if not elem:
            continue
        c = int(num_str) if num_str else 1
        if elem not in ATOMIC_NUMBER_MAP or c <= 0:
            raise ValueError(f"Invalid element or atom count in formula: {formula!r}")
        counts[elem] = counts.get(elem, 0) + c

    if not counts:
        raise ValueError(f"[Crystor Schema] Unable to parse chemical stoichiometry: '{formula}'.")
    return counts


def parse_group_selection(selection: Any) -> List[int]:
    """
    Expands symmetry group selection syntax into a sorted list of unique group indices.
    Supports integers, collections, ranges ('1-230', '1-80'), and lists ('[69, 78]').
    """
    if isinstance(selection, int):
        return [selection]

    if isinstance(selection, (list, tuple, set)):
        groups: List[int] = []
        for item in selection:
            groups.extend(parse_group_selection(item))
        return sorted(list(set(groups)))

    clean_str = str(selection).strip()
    for ch in "[](){}\"'":
        clean_str = clean_str.replace(ch, " ")
    clean_str = clean_str.replace(",", " ")

    groups: List[int] = []
    tokens = clean_str.split()
    for token in tokens:
        if "-" in token:
            parts = token.split("-")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                start, end = int(parts[0]), int(parts[1])
                groups.extend(range(min(start, end), max(start, end) + 1))
        elif token.isdigit():
            groups.append(int(token))

    return sorted(list(set(groups)))


def resolve_stoichiometry_and_multiplicity(
    formula_str: str,
    raw_z_input: Any,
    min_atoms: Optional[int] = None,
    max_atoms: Optional[int] = None,
) -> Tuple[Dict[str, int], List[int], str, int]:
    """
    Enforces that formula unit multiplicity Z strictly operates on the GCD-reduced
    empirical stoichiometry:
        N_total(Z) = Z * sum_i (n_i / gcd(n_1, ..., n_k))
    """
    raw_counts = parse_composition(formula_str)

    # Calculate greatest common divisor across all species
    gcd_val = math.gcd(*raw_counts.values())

    # Derive irreducible empirical composition
    base_composition = {elem: count // gcd_val for elem, count in raw_counts.items()}
    natoms_per_fu = sum(base_composition.values())

    # Format standardized reduced formula representation
    reduced_formula = "".join(
        f"{elem}{count if count > 1 else ''}" for elem, count in base_composition.items()
    )

    # Resolve candidate Z multiplicity pool
    z_candidates: List[int] = []
    has_explicit_z = False

    if raw_z_input is not None and str(raw_z_input).strip().lower() not in ("", "none", "null"):
        has_explicit_z = True
        if isinstance(raw_z_input, (int, float)):
            if not math.isfinite(float(raw_z_input)) or int(raw_z_input) != raw_z_input:
                raise ValueError("Formula multiplicity must contain positive integers.")
            z_candidates.append(int(raw_z_input))
        elif isinstance(raw_z_input, (list, tuple, set)):
            for item in raw_z_input:
                if not math.isfinite(float(item)) or int(item) != float(item):
                    raise ValueError("Formula multiplicity must contain positive integers.")
                z_candidates.append(int(item))
        else:
            clean_z = str(raw_z_input).replace(",", " ")
            for ch in "[](){}":
                clean_z = clean_z.replace(ch, " ")
            for token in clean_z.split():
                if "-" in token:
                    parts = token.split("-")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        first,last = sorted(map(int,parts))
                        z_candidates.extend(range(first,last+1))
                    else:
                        raise ValueError(f"Invalid formula multiplicity range: {token!r}")
                elif token.isdigit():
                    z_candidates.append(int(token))
                else:
                    raise ValueError(f"Invalid formula multiplicity token: {token!r}")

    if not has_explicit_z:
        if min_atoms is not None or max_atoms is not None:
            min_a = min_atoms if min_atoms is not None else natoms_per_fu
            max_a = max_atoms if max_atoms is not None else min_a * 4
            z_start = max(1, math.ceil(min_a / natoms_per_fu))
            z_end = max(z_start, math.floor(max_a / natoms_per_fu))
            z_candidates = list(range(z_start, z_end + 1))
        else:
            z_candidates = [gcd_val]

    # Filter through atomic constraints [min_atoms, max_atoms]
    valid_z_pool: List[int] = []
    for z in sorted(list(set(z_candidates))):
        if z < 1:
            continue
        total_atoms = z * natoms_per_fu
        if min_atoms is not None and total_atoms < min_atoms:
            continue
        if max_atoms is not None and total_atoms > max_atoms:
            continue
        valid_z_pool.append(z)

    if not valid_z_pool:
        raise ValueError(
            f"[Crystor Schema] No valid multiplicity Z satisfies constraints for reduced '{reduced_formula}' "
            f"({natoms_per_fu} atoms/f.u.). Provided Z candidates: {z_candidates}, "
            f"Atom bounds: [min={min_atoms}, max={max_atoms}]."
        )

    return base_composition, valid_z_pool, reduced_formula, gcd_val


def resolve_crystor_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Resolves, standardizes, and validates user configuration parameters against specs.
    Ensures seamless bidirectional bridging between canonical keys and legacy engine keys.
    """
    resolved = DEFAULT_CRYSTOR_PARAMS.copy()
    if not user_params:
        user_params = {}

    user_explicitly_set_groups = False
    explicit_prefix = False
    for key, val in user_params.items():
        raw_k = str(key).strip().lower()
        canonical = CRYSTOR_ALIASES.get(raw_k, raw_k)
        renamed_controls = {"relax_method", "relax_steps", "fire_fmax", "relax_restarts"}
        if canonical in renamed_controls and str(key).strip().lower() != canonical and canonical in user_params:
            continue
        if canonical == "symmetry_groups":
            user_explicitly_set_groups = True
        if canonical == "output_prefix":
            explicit_prefix = True

        if canonical in _SPEC_MAP:
            spec = _SPEC_MAP[canonical]
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                resolved[canonical] = None
            elif spec.type in (int, float):
                try:
                    number = float(val)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid numeric value for {canonical}: {val!r}") from exc
                if not math.isfinite(number) or (spec.type is int and number != round(number)):
                    raise ValueError(f"Invalid numeric value for {canonical}: {val!r}")
                resolved[canonical] = spec.type(number)
            elif spec.type is bool:
                if isinstance(val, str) and val.strip().lower() not in ("true","false","yes","no","1","0","on","off","t","f"):
                    raise ValueError(f"Invalid boolean value for {canonical}: {val!r}")
                resolved[canonical] = spec.cast(val)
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

    for spec in CRYSTOR_SPECS:
        if spec.type in (int,float,bool) and spec.default is not None and resolved.get(spec.name) is None:
            raise ValueError(f"{spec.name} cannot be None.")
    # Validate and standardize spatial lattice dimension
    dim_str = str(resolved["lattice_dim"]).strip().upper()
    if not dim_str.endswith("D"):
        dim_str += "D"
    if dim_str not in ("0D","1D","2D","3D"):
        raise ValueError(f"Invalid lattice dimension: {dim_str!r}")
    resolved["lattice_dim"] = dim_str
    for key in ("target_phases","max_trials","relax_steps","max_attempts_per_site","max_attempts_per_structure","min_atoms","max_atoms"):
        if resolved.get(key) is not None and resolved[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("volume_factor","min_distance_ratio","vacuum_buffer","force_tol","cluster_radius","wire_radius","layer_thickness"):
        value = resolved.get(key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be finite and positive.")
    if not 0 <= resolved["volume_fluctuation"] < 1:
        raise ValueError("volume_fluctuation must be in [0,1).")
    if not 0 < resolved["similarity_tol"] <= 1 or resolved["energy_tol"] < 0:
        raise ValueError("Require 0 < similarity_tol <= 1 and energy_tol >= 0.")
    if not math.isfinite(resolved["z_bias_power"]):
        raise ValueError("z_bias_power must be finite.")
    if resolved["random_seed"] < 0:
        raise ValueError("random_seed must be nonnegative.")
    if dim_str != "3D" and resolved["target_pressure"] != 0:
        raise ValueError("Low-dimensional hydrostatic PV with vacuum is undefined; use target_pressure=0.")
    if resolved.get("min_atoms") and resolved.get("max_atoms") and resolved["min_atoms"] > resolved["max_atoms"]:
        raise ValueError("min_atoms cannot exceed max_atoms.")
    strategy = str(resolved["search_strategy"]).strip().lower()
    if strategy not in _SPEC_MAP["search_strategy"].choices:
        raise ValueError(f"Unknown Crystor search_strategy: {strategy!r}.")
    resolved["search_strategy"] = strategy
    if strategy != "airss" and not resolved["relax_atoms"]:
        raise ValueError("Parent-based searches require local quenching.")
    group_sampling = str(resolved["group_sampling"]).strip().lower()
    if group_sampling not in _SPEC_MAP["group_sampling"].choices:
        raise ValueError(f"Unknown Crystor group_sampling: {group_sampling!r}.")
    resolved["group_sampling"] = group_sampling
    if resolved["quench_workers"] < 1:
        raise ValueError("quench_workers must be positive.")
    from canvas.core.execution import current_execution, validate_execution_support

    resources = current_execution(resolved)
    if resources["num_workers"] == 1:
        resources["num_workers"] = resolved["quench_workers"]
    validate_execution_support({**resolved, **resources}, "crystor")
    resolved["quench_workers"] = resources["num_workers"]
    if (
        resolved["mapping_retry_budget"] != 0
        and resolved["mapping_retry_budget"] <= 2_000_000
    ):
        raise ValueError("mapping_retry_budget must be zero or exceed 2,000,000.")
    if resolved["review_candidates"] < 0:
        raise ValueError("review_candidates cannot be negative.")
    if resolved["review_candidates"] and (
        dim_str != "3D" or not resolved["relax_atoms"]
    ):
        raise ValueError("VASP review export requires quenched 3D candidates.")
    for key in ("basin_hopping_fraction", "basin_hopping_step",
                "basin_hopping_temperature"):
        if resolved[key] is None:
            raise ValueError(f"{key} requires a finite numeric value.")
    if not 0 < resolved["basin_hopping_fraction"] < 1:
        raise ValueError("basin_hopping_fraction must lie strictly between 0 and 1.")
    if resolved["basin_hopping_step"] <= 0 or resolved["basin_hopping_temperature"] < 0:
        raise ValueError("Basin hopping requires a positive step and nonnegative temperature.")
    for key in ("export_format","relax_axes"):
        value = resolved.get(key)
        if value is not None:
            value = str(value).strip().lower()
            if value not in _SPEC_MAP[key].choices:
                raise ValueError(f"Invalid {key}: {value!r}")
            resolved[key] = value
    for key, dimension in (("in_plane_stress_tol", "2D"), ("axial_force_tol", "1D")):
        value = resolved[key]
        if value is not None and (
            value <= 0 or dim_str != dimension or not resolved["relax_cell"]
            or not resolved["relax_atoms"]
        ):
            raise ValueError(f"{key} requires a positive value and a {dimension} variable-cell quench.")

    allowed_axes = {"0D":"xyz", "1D":"z", "2D":"xy", "3D":"xyz"}[dim_str]
    if resolved.get("relax_axes") and not set(resolved["relax_axes"]) <= set(allowed_axes):
        raise ValueError("Cell relaxation cannot deform the non-periodic vacuum axes.")

    if resolved["target_phases"] < 1:
        raise ValueError("[Crystor Schema] target_phases must be >= 1.")
    if resolved["max_trials"] < 1:
        raise ValueError("[Crystor Schema] max_trials must be >= 1.")
    if resolved["volume_factor"] <= 0.0:
        raise ValueError("[Crystor Schema] volume_factor must be > 0.")
    if resolved["min_distance_ratio"] <= 0.0:
        raise ValueError("[Crystor Schema] min_distance_ratio must be > 0.")

    target_formula = resolved.get("target_formula")
    from canvas.crystor.campaign import validate_campaign

    validate_campaign(resolved)
    extras = resolved["additional_formulas"]
    if extras:
        if any(not isinstance(f, str) or not f.strip() for f in extras):
            raise ValueError("Additional formulas must be nonempty strings.")
        if len(set([target_formula, *extras])) != len(extras) + 1:
            raise ValueError("Each formula must occur only once.")
        for formula in extras:
            parse_composition(formula)
    if not target_formula:
        raise ValueError("[Crystor Schema] Missing mandatory parameter 'target_formula' (or 'composition').")

    # Bug Fix: Read from canonical 'formula_units' (with fallback to 'num_formula_units')
    raw_z = resolved.get("formula_units")
    if raw_z is None:
        raw_z = resolved.get("num_formula_units")

    base_comp, z_pool, reduced_formula, gcd_val = resolve_stoichiometry_and_multiplicity(
        formula_str=target_formula,
        raw_z_input=raw_z,
        min_atoms=resolved.get("min_atoms"),
        max_atoms=resolved.get("max_atoms"),
    )
    resolved["parsed_composition"] = base_comp
    resolved["allowable_z_pool"] = z_pool
    resolved["reduced_formula"] = reduced_formula
    resolved["gcd_multiplier"] = gcd_val

    # Bug Fix: Auto-adapt default group bounds when dimension is 0D/1D/2D and user did not specify symmetry_groups
    DimensionMaxGroup = {"0D": 56, "1D": 75, "2D": 80, "3D": 230}
    max_g = DimensionMaxGroup.get(dim_str, 230)
    if not user_explicitly_set_groups and resolved["symmetry_groups"] == "1-230" and dim_str != "3D":
        resolved["symmetry_groups"] = f"1-{max_g}"

    raw_parsed_groups = parse_group_selection(resolved["symmetry_groups"])
    # Filter out any out-of-range group indices for the active dimension
    resolved["parsed_groups"] = [g for g in raw_parsed_groups if 1 <= g <= max_g]

    if not resolved["parsed_groups"]:
        raise ValueError(
            f"[Crystor Schema] No valid symmetry groups in range [1, {max_g}] for dimension {dim_str} "
            f"from 'symmetry_groups = {resolved['symmetry_groups']}'."
        )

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

    # Comprehensive compatibility bridge for CrystorEngine & RelaxEngine
    resolved["lattice_dimension"] = resolved["lattice_dim"]
    resolved["dimension"] = resolved["lattice_dim"]
    resolved["dim"] = resolved["lattice_dim"]
    resolved["composition"] = resolved["target_formula"]
    resolved["formula"] = resolved["target_formula"]
    resolved["num_formula_units"] = resolved["formula_units"]
    resolved["target_count"] = resolved["target_phases"]
    resolved["num_structures"] = resolved["target_phases"]
    resolved["max_structures"] = resolved["max_trials"]
    resolved["quench_relaxation"] = resolved["relax_atoms"]
    resolved["quench"] = resolved["relax_atoms"]
    resolved["quench_steps"] = resolved["relax_steps"]
    resolved["max_quench_steps"] = resolved["relax_steps"]
    resolved["force_tolerance"] = resolved["force_tol"]
    resolved["fmax"] = resolved["force_tol"]
    resolved["quench_fmax"] = resolved["force_tol"]
    resolved["seed"] = resolved["random_seed"]
    resolved["dedup"] = resolved["phase_deduplication"]
    resolved["energy_tolerance"] = resolved["energy_tol"]
    resolved["similarity_tolerance"] = resolved["similarity_tol"]
    resolved["output_dir"] = resolved["output_directory"]
    resolved["output_format"] = resolved["export_format"]

    resolved["output_logfile"] = resolve_output_logfile({
        **resolved,
        "output_prefix": resolved["output_prefix"] if explicit_prefix else None,
    })
    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """Emits self-documenting INI template for Crystor calculations."""
    from canvas.io.template import generate_template as _generate
    return _generate(task="crystor", output_filename=output_filename, custom_specs=CRYSTOR_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "CRYSTOR_SPECS",
    "SPECS",
    "CRYSTOR_ALIASES",
    "DEFAULT_CRYSTOR_PARAMS",
    "parse_composition",
    "parse_group_selection",
    "resolve_stoichiometry_and_multiplicity",
    "resolve_crystor_params",
    "generate_template",
]
