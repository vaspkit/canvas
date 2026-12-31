"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.io.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Foundational Single Source of Truth (SSOT):
   - Defines the authoritative ParamSpec dataclass holding parameter specifications,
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

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from canvas.potentials.ml import ML_TYPES
from canvas.settings import DEFAULT_OUTPUT_LOG


@dataclass
class ParamSpec:
    """
    Authoritative declaration of a single configuration parameter specification.
    """

    name: str
    default: Any
    type: type = str
    choices: Optional[List[Any]] = None
    aliases: Tuple[str, ...] = field(default_factory=tuple)
    section: str = "SYSTEM"
    category: str = ""
    description: str = ""
    is_path: bool = False

    def cast(self, raw_val: Any) -> Any:
        """
        Safely converts raw input objects/strings to target typed representations.
        """
        if raw_val is None:
            return None

        # Return directly if value already matches target type
        if isinstance(raw_val, self.type) and not (
            self.type is int and isinstance(raw_val, bool)
        ):
            return raw_val

        # Handle boolean conversion
        if self.type is bool:
            if isinstance(raw_val, str):
                value = raw_val.strip().lower()
                if value in (".true.", ".false."):
                    value = value[1:-1]
                return value in ("true", "1", "yes", "on", "t")
            return bool(raw_val)

        # Handle filesystem Path conversion
        if self.type is Path:
            return Path(str(raw_val).strip())

        # Handle list/tuple sequence parsing
        if self.type is list:
            if isinstance(raw_val, (list, tuple)):
                return list(raw_val)
            if isinstance(raw_val, str):
                cleaned = raw_val.strip("[](), ")
                tokens = cleaned.replace(",", " ").split()
                return tokens
            return [raw_val]

        # Handle numerical scalar conversions
        if self.type in (int, float):
            try:
                return self.type(raw_val)
            except (ValueError, TypeError):
                return self.default

        # Fallback to stripped string representation
        return str(raw_val).strip()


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
        choices=["mace", "hyff", "lj", "eam", "sw", "tersoff", "meam", *ML_TYPES],
        aliases=("potential", "model_type"),
        section="POTENTIAL",
        description="Machine-learning or empirical potential architecture.",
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
            "pbc_dimension",
            3,
            int,
            aliases=("dimension",),
            section="SYSTEM",
            choices=[0, 1, 2, 3],
            description="Number of periodic dimensions.",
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


EXECUTION_SPECS: List[ParamSpec] = [
    ParamSpec(
        name="cpu_threads",
        default=None,
        type=int,
        section="EXECUTION",
        description="CPU threads per process. None preserves environment settings; "
        "parallel force workers default to one thread each.",
    ),
    ParamSpec(
        name="num_workers",
        default=1,
        type=int,
        section="EXECUTION",
        description="CPU force-evaluation processes for finite-displacement "
        "phonon, QHA and unfolding. GPU execution requires one worker.",
    ),
    ParamSpec(
        name="inference_batch",
        default=1,
        type=int,
        section="EXECUTION",
        description="Independent frames per batch for validation, NEB or finite-displacement "
        "phonon, QHA and unfolding. One preserves serial evaluation.",
    ),
]
