"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.io.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Foundational Single Source of Truth (SSOT):
   - Re-exports the shared ParamSpec dataclass holding parameter specifications,
     type conversions, choice restrictions, category tags, and backward-compatible aliases.
   - Enforces the universal naming design rule across the CANVAS ecosystem:
     canonical parameter names MUST follow a clean 'word1_word2' snake_case structure
     (e.g., 'lattice_dim', 'force_tol', 'random_seed', 'resume_calc').

2. Semantic Sub-Categorization Metadata:
   - ParamSpec.category facilitates hierarchical subgroup rendering within configuration
     sections, transforming flat INI decks into self-documenting structured guides.

3. Universal System & Potential Specifications:
   - Universal infrastructure settings ([SYSTEM]) and MLIP interaction parameters ([POTENTIAL]).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from canvas.core.parameters import EXECUTION_SPECS, ParamSpec
from canvas.potentials.mlip.ml import INFERENCE_TYPES
from canvas.settings import DEFAULT_OUTPUT_LOG


def specs_to_defaults(specs: Sequence[ParamSpec]) -> Dict[str, Any]:
    """Extracts a dictionary mapping canonical parameter names to default values."""
    return {spec.name: spec.default for spec in specs}


def specs_to_aliases(specs: Sequence[ParamSpec]) -> Dict[str, str]:
    """Builds a case-insensitive lookup table mapping all aliases to canonical names."""
    lookup: Dict[str, str] = {}
    for spec in specs:
        lookup[spec.name.lower()] = spec.name
        for alias in spec.aliases:
            lookup[alias.lower()] = spec.name
    return lookup


# ==============================================================================
# Universal Infrastructure System Specifications [SYSTEM]
# ==============================================================================

def periodic_dimension(value):
    """Convert a public lattice label or legacy count to the internal PBC count."""
    if type(value) is int and value in range(4):
        return value
    if isinstance(value, str):
        token = value.strip().upper()
        if token in ("0", "1", "2", "3", "0D", "1D", "2D", "3D"):
            return int(token[0])
    raise ValueError("lattice_dim must be 0D, 1D, 2D or 3D")


SYSTEM_SPECS: List[ParamSpec] = [
    ParamSpec(
        name="task_type",
        default="opt",
        type=str,
        aliases=("task", "run_type", "tasks"),
        section="SYSTEM",
        description="Calculation workflow task(s) to execute (e.g., 'opt', 'phonon', 'crystor').",
    ),
    ParamSpec(
        name="input_structure",
        default="POSCAR",
        type=str,
        aliases=(
            "structure",
            "structure_file",
            "poscar",
            "poscar_file",
            "initial_structure",
        ),
        section="SYSTEM",
        description="Path to initial structure configuration file (POSCAR, CIF, ExtXYZ).",
        is_path=True,
    ),
    ParamSpec(
        name="final_structure",
        default="relax.vasp",
        type=str,
        aliases=("final_poscar", "fs"),
        section="SYSTEM",
        description="Destination path for relaxed or final output structure.",
        is_path=True,
    ),
    ParamSpec(
        name="output_prefix",
        default="canvas",
        type=str,
        aliases=("prefix",),
        section="SYSTEM",
        description="Common prefix prepended to all output logs and data files.",
        is_path=True,
    ),
    ParamSpec(
        name="overwrite_results", default=True, type=bool, aliases=("overwrite",),
        section="SYSTEM",
        description="Replace previous results while preserving restart state.",
    ),
    ParamSpec(
        name="result_json_file", default=None, type=str, section="SYSTEM",
        description="Optional JSON calculation receipt and plot-data export.",
        is_path=True,
    ),
    ParamSpec(
        name="output_logfile",
        default=None,
        type=str,
        aliases=("logfile", "output_filename"),
        section="SYSTEM",
        description=(
            "Primary calculation log override. If unset, use "
            f"<output_prefix>_{DEFAULT_OUTPUT_LOG} for an explicit prefix, "
            f"or {DEFAULT_OUTPUT_LOG} otherwise."
        ),
        is_path=True,
    ),
]


# ==============================================================================
# Universal Potential Specifications [POTENTIAL]
# ==============================================================================

POTENTIAL_SPECS: List[ParamSpec] = [
    ParamSpec(
        name="potential_type",
        default="mace",
        type=str,
        choices=[
            "mace", "mace_field", "vasp", "gpw", "lj", "eam", "sw", "tersoff",
            "meam", *INFERENCE_TYPES,
        ],
        aliases=("potential", "model_type"),
        section="POTENTIAL",
        description="Energy provider including VASP static electronic calculations.",
    ),
    *[
        ParamSpec(name=key, default=None, type=str, section="POTENTIAL",
                  description=description, is_path=True)
        for key, description in (
            ("gpw_basis_file", "CP2K Gaussian basis data file for GPW."),
            ("gpw_potential_file", "CP2K GTH pseudopotential data file for GPW."),
            ("vasp_binary", "Local VASP executable for static calculations."),
            ("incar_file", "Static INCAR with NSW=0, IBRION=-1, ISIF=2."),
            ("kpoints_file", "VASP Gamma or Monkhorst-Pack integration mesh."),
            ("potcar_file", "POTCAR in POSCAR species order, supplied locally."),
            ("vasp_mpi_launcher", "Path to mpirun, required for multiple ranks."),
        )
    ],
    ParamSpec(name="gpw_element", default="Si", type=str, choices=["Si", "C"],
              section="POTENTIAL", description="Single element in both GPW data files."),
    ParamSpec(name="gpw_basis", default="DZVP-MOLOPT-SR-GTH-q4", type=str,
              section="POTENTIAL", description="Basis entry in gpw_basis_file."),
    ParamSpec(name="gpw_potential", default="GTH-PBE-q4", type=str,
              section="POTENTIAL", description="GTH entry in gpw_potential_file."),
    ParamSpec(name="gpw_kmesh", default=None, type=str,
              section="POTENTIAL", description="Monkhorst-Pack mesh, e.g. 2 2 2. Default is Gamma."),
    ParamSpec(name="gpw_temperature", default=0., type=float, section="POTENTIAL",
              description="Fermi-Dirac electronic temperature in kelvin."),
    ParamSpec(name="gpw_warm_start", default=None, type=str, choices=["previous", "extrapolate"],
              section="POTENTIAL", description="Reuse only accepted GPW electronic states in relax."),
    *[
        ParamSpec(name=key, default=None, type=str, section="POTENTIAL", description=description)
        for key, description in (
            ("gpw_kpoints", "Explicit fractional [kx,ky,kz,weight] rows as JSON."),
            ("gpw_kinds", "JSON map from KIND labels to element, basis and potential."),
            ("gpw_site_kinds", "Space-separated KIND labels in input atom order."),
            ("gpw_magnetization", "Fixed moment in Bohr magnetons or free at positive temperature."),
            ("gpw_moments", "Initial moments in atom order, separated by spaces."),
            ("gpw_local", "Local integral settings as JSON for cold single-element Si or C."),
        )
    ],
    ParamSpec(name="gpw_cutoff", default=None, type=float,
              section="POTENTIAL", description="Positive GPW density grid cutoff in Ry."),
    ParamSpec(name="vasp_timeout_seconds", default=1800, type=int,
              section="POTENTIAL", description="Positive timeout per VASP job in s."),
    ParamSpec(name="vasp_mpi_ranks", default=1, type=int, section="POTENTIAL",
              description="Positive MPI ranks per job, one CPU thread per rank."),
    ParamSpec(
        name="electric_field", default=[0.0, 0.0, 0.0], type=list,
        section="POTENTIAL",
        description="Uniform Cartesian [Ex, Ey, Ez] in V/Angstrom for mace_field.",
    ),
    ParamSpec(
        name="potential_file",
        default="mace_model.model",
        type=str,
        aliases=("model_path", "model_file", "potential_path"),
        section="POTENTIAL",
        description="Local ML checkpoint or LAMMPS EAM, SW, Tersoff or MEAM file.",
        is_path=True,
    ),
    ParamSpec(
        name="library_file", default=None, type=str, section="POTENTIAL",
        description="MEAM element library path.", is_path=True,
    ),
    ParamSpec(
        name="meam_elements", default=None, type=str, section="POTENTIAL",
        description="Ordered MEAM symbols or symbol:label pairs.",
    ),
    ParamSpec(
        name="pair_style",
        default=None,
        type=str,
        choices=["eam", "eam/alloy", "eam/fs"],
        section="POTENTIAL",
        description="Optional LAMMPS table format for native EAM.",
    ),
    ParamSpec(
        name="compute_device",
        default="cpu",
        type=str,
        choices=["cpu", "cuda", "mps"],
        aliases=("device",),
        section="POTENTIAL",
        description="Hardware acceleration compute device ('cpu', 'cuda', 'mps').",
    ),
    ParamSpec(
        name="tensor_dtype",
        default="auto",
        type=str,
        choices=["auto", "float32", "float64"],
        aliases=("dtype",),
        section="POTENTIAL",
        description="Potential precision. Use auto to retain the backend default.",
    ),
    ParamSpec(
        name="dataset_type",
        default=None,
        type=str,
        aliases=("dataset", "target_dataset", "model_head", "head", "model_task"),
        section="POTENTIAL",
        description=(
            "SevenNet modality or DeepMD/MACE head, for example 'omat_pbe' or 'matpes_r2scan'. "
            "Leave unset for automatic selection. An explicit head must exist "
            "in the selected model."
        ),
    ),
]


SYSTEM_SPECS.extend(
    [
        ParamSpec(
            "resume_calc",
            False,
            bool,
            section="SYSTEM",
            aliases=("resume", "restart", "continue"),
            description="Resume a compatible calculation checkpoint.",
        ),
        ParamSpec(
            "print_interval",
            1,
            int,
            aliases=("nprint",),
            section="SYSTEM",
            description="Number of integration steps between log records.",
        ),
        ParamSpec(
            "traj_interval",
            None,
            int,
            aliases=("ntraj",),
            section="SYSTEM",
            description="Number of integration steps between trajectory frames.",
        ),
        ParamSpec(
            "execution_mode",
            "serial",
            str,
            section="SYSTEM",
            choices=["serial", "parallel"],
            description="Task execution mode.",
        ),
        ParamSpec(
            "parallel_workers",
            2,
            int,
            section="SYSTEM",
            description="Number of parallel workers.",
        ),
        ParamSpec(
            "lattice_dim",
            "3D",
            str,
            aliases=("pbc_dimension", "dimension"),
            section="SYSTEM",
            choices=["0D", "1D", "2D", "3D"],
            description="Periodic dimensions: 0D cluster, 1D wire, 2D layer, 3D bulk.",
        ),
    ]
)
POTENTIAL_SPECS.extend(
    [
        ParamSpec(
            "lj_epsilon",
            0.01032,
            float,
            section="POTENTIAL",
            description="Lennard-Jones energy scale in eV.",
        ),
        ParamSpec(
            "lj_sigma",
            3.405,
            float,
            section="POTENTIAL",
            description="Lennard-Jones length scale in Angstrom.",
        ),
        ParamSpec(
            "zbl_inner", 0.0, float, section="POTENTIAL",
            description="Inner ZBL radius in Angstrom for a residual model.",
        ),
        ParamSpec(
            "zbl_outer", 0.0, float, section="POTENTIAL",
            description="Outer radius for additive ZBL, zero disables correction.",
        ),
        ParamSpec(
            "lj_cutoff",
            5.50,
            float,
            section="POTENTIAL",
            description="Lennard-Jones cutoff in Angstrom.",
        ),
    ]
)


__all__ = [
    "ParamSpec",
    "specs_to_defaults",
    "specs_to_aliases",
    "SYSTEM_SPECS",
    "POTENTIAL_SPECS",
    "EXECUTION_SPECS",
]
