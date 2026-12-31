"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.io.template
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Subpackage Introspection & Dynamic Task Discovery:
   - Traverses the entire `canvas` namespace at runtime using standard library
     introspection tools (`pkgutil`, `importlib`).
   - Automatically detects subpackages providing a compliant `schema.py`
     specification registry without relying on centralized hard-coded lists.
   - Strictly verifies underlying filesystem physical source existence to
     prevent phantom module leakage originating from orphaned bytecode caches
     (`__pycache__` / `.pyc`).
   - Extracts localized `TASK_DESCRIPTION` and `TASK_NAME` constants declared
     directly within each module to deliver self-documenting CLI task catalogs.

2. Context-Aware Section Composition & Sub-Category Rendering:
   - Dynamically binds universal infrastructure specifications (`[SYSTEM]`,
     `[POTENTIAL]`) with task-specific parameter blocks.
   - Automatically tailors execution pipelines for physical simulation tasks,
     crystal structure prediction (`crystor`), and potential training (`train`).
   - Renders visual sub-category banner dividers and inline activation
     preconditions (`[Active only when ...]`).

3. Production-Grade Configuration Emitters:
   - INI Format (`task.in`): Renders global columnar alignment across all
     sections, sanitized single-line annotations, and sub-category banners.
   - YAML Format (`*.yaml` / `*.yml`): Outputs hierarchical manifests with
     structured comments.
   - JSON Format (`*.json`): Outputs typed section mappings without comments.
"""

from __future__ import annotations

import copy
from dataclasses import is_dataclass, replace
import importlib
import json
from pathlib import Path
import pkgutil
import sys
from typing import Dict, List, Optional, Sequence, Union

from canvas.io.schema import EXECUTION_SPECS, POTENTIAL_SPECS, SYSTEM_SPECS, ParamSpec


def _yaml_default(value: Any) -> str:
    """Preserve schema scalar types in YAML 1.1 and YAML 1.2 readers."""
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_yaml_default(item) for item in value) + "]"
    if isinstance(value, dict):
        items = (
            json.dumps(str(key), ensure_ascii=False) + ": " + _yaml_default(item)
            for key, item in value.items()
        )
        return "{" + ", ".join(items) + "}"
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, float) and "e" in text.lower():
        mantissa, exponent = text.lower().split("e")
        if "." not in mantissa:
            mantissa += ".0"
        return mantissa + "e" + exponent
    return text


def discover_available_tasks() -> Dict[str, str]:
    """
    Dynamically scans the `canvas` package root to detect all calculation
    modules that provide a compliant `schema.py` parameter registry, pairing
    each with its localized `TASK_DESCRIPTION`.

    Guards against orphaned bytecode (`.pyc`) files by verifying physical
    source file existence on the host filesystem.

    Returns:
        Dict[str, str]: Mapping of canonical task names to brief descriptions.
    """
    import canvas

    discovered_tasks: Dict[str, str] = {}
    pkg_path = getattr(canvas, "__path__", None)
    if not pkg_path:
        return discovered_tasks

    # Iterate over all submodules and subpackages located in the canvas namespace
    for _, modname, ispkg in pkgutil.iter_modules(pkg_path):
        if not ispkg or modname in ("io", "core", "utils", "settings"):
            continue

        schema_module_path = f"canvas.{modname}.schema"
        try:
            schema_mod = importlib.import_module(schema_module_path)

            # Defensive verification: Ensure the backing source file exists
            # on disk to avoid registering phantom packages from leftover .pyc caches
            mod_file = getattr(schema_mod, "__file__", None)
            if not mod_file or not Path(mod_file).is_file():
                continue
        except (ModuleNotFoundError, ImportError):
            continue

        # Inspect candidate registry identifiers
        candidate_attr_names = [
            f"{modname.upper()}_SPECS",
            f"{modname.lower()}_specs",
            "SPECS",
            "TASK_SPECS",
            "DEFAULT_SPECS",
        ]

        has_specs = any(
            isinstance(getattr(schema_mod, attr, None), (list, tuple))
            for attr in candidate_attr_names
        )

        if not has_specs:
            continue

        # Resolve explicit task identifier or fallback to folder name
        task_key = getattr(schema_mod, "TASK_NAME", modname.lower()).strip().lower()

        # Priority 1: Explicit TASK_DESCRIPTION declared directly in schema.py
        task_desc = getattr(schema_mod, "TASK_DESCRIPTION", None)

        # Priority 2: Extract clean description from module docstring
        if not task_desc and schema_mod.__doc__:
            skip_prefixes = (
                "canvas:",
                "module:",
                "author:",
                "====",
                "----",
                "****",
                "copyright",
                "description:",
                "module functionality",
                "file capabilities",
                "theoretical foundations",
                "architectural specifications",
            )
            for line in schema_mod.__doc__.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                lower_line = stripped.lower()
                if any(lower_line.startswith(p) for p in skip_prefixes):
                    continue
                # Skip sub-heading lines ending with a colon or separator banners
                if stripped.endswith(":") or set(stripped) <= {"=", "-", "*"}:
                    continue
                task_desc = stripped.lstrip("-*#0123456789. ")
                if task_desc:
                    break

        if not task_desc:
            task_desc = f"Simulation workflow and post-processing for {task_key.upper()}"

        discovered_tasks[task_key] = str(task_desc)

    return dict(sorted(discovered_tasks.items()))


class TemplateEmitter:
    """
    Generate schema-derived INI, YAML, and typed JSON configuration templates.
    """

    def __init__(
        self,
        task: str,
        custom_specs: Optional[Sequence[ParamSpec]] = None,
        include_aliases: bool = False,
    ) -> None:
        """
        Initializes the template emitter for a target physics task.

        Parameters:
            task (str): Target task identifier (e.g., 'phonon', 'relax', 'soec').
            custom_specs (Optional[Sequence[ParamSpec]]): Explicit specifications
                overriding automated module discovery.
            include_aliases (bool): Whether to include runtime aliases in comments.
        """
        from canvas.io.json_config import canonical_task, task_specs

        self.task = (
            task.lower().strip() if custom_specs else canonical_task(task)
        )
        self.include_aliases = include_aliases
        self.specs = list(custom_specs) if custom_specs else task_specs(self.task)

    @staticmethod
    def _discover_specs(task: str) -> List[ParamSpec]:
        """
        Reflectively imports the schema module for a given task and extracts
        its ParamSpec registry.
        """
        module_path = f"canvas.{task}.schema"
        try:
            mod = importlib.import_module(module_path)
        except ModuleNotFoundError as err:
            available = list(discover_available_tasks().keys())
            raise ValueError(
                f"Cannot generate template for unknown task '{task}'. "
                f"Module '{module_path}' does not exist.\n"
                f"Available tasks: {', '.join(available)}"
            ) from err

        candidate_attr_names = [
            f"{task.upper()}_SPECS",
            f"{task.lower()}_specs",
            "SPECS",
            "TASK_SPECS",
            "DEFAULT_SPECS",
        ]

        for attr in candidate_attr_names:
            if hasattr(mod, attr):
                specs_obj = getattr(mod, attr)
                if isinstance(specs_obj, (list, tuple)):
                    return list(specs_obj)

        raise ValueError(
            f"Schema module '{module_path}' was loaded successfully, but does not define "
            f"a ParamSpec registry. Expected one of: {candidate_attr_names}."
        )

    def _assemble_sections(self) -> Dict[str, List[ParamSpec]]:
        """
        Aggregates parameter specs into structured sections with task-specific filtering.
        """
        # Specialized Assembly for Neural Network Training / Fine-Tuning
        if self.task in ("train", "training", "finetune"):
            system_train_specs: List[ParamSpec] = []
            for s in SYSTEM_SPECS:
                if s.name == "task_type":
                    try:
                        cloned_s = replace(s, default=self.task)
                    except Exception:
                        cloned_s = copy.copy(s)
                        cloned_s.default = self.task
                    system_train_specs.append(cloned_s)
                elif s.name in ("output_prefix", "output_logfile"):
                    system_train_specs.append(s)

            potential_train_specs = [
                s for s in POTENTIAL_SPECS if s.name in ("potential_type", "compute_device", "tensor_dtype")
            ]
            from canvas.io.json_config import calculation_sections

            potential_train_specs.extend(
                spec for spec in calculation_sections(["train"])["potential"]
                if spec.name == "potential_path"
            )

            return {
                "SYSTEM": system_train_specs,
                "EXECUTION": list(EXECUTION_SPECS),
                "POTENTIAL": potential_train_specs,
                "TRAIN": self.specs,
            }

        # Specialized Assembly for Crystal Structure Prediction (Crystor)
        if self.task in ("crystor", "crystal_predictor", "csp"):
            system_crystor_specs: List[ParamSpec] = []
            for s in SYSTEM_SPECS:
                if s.name == "task_type":
                    try:
                        cloned_s = replace(s, default=self.task)
                    except Exception:
                        cloned_s = copy.copy(s)
                        cloned_s.default = self.task
                    system_crystor_specs.append(cloned_s)
                elif s.name in ("output_prefix", "output_logfile", "lattice_dim"):
                    system_crystor_specs.append(s)

            return {
                "SYSTEM": system_crystor_specs,
                "EXECUTION": list(EXECUTION_SPECS),
                "CRYSTOR": self.specs,
            }

        # Standard Physical Simulation Tasks (Relax, Phonon, Elastic, etc.)
        local_prefix = any(spec.name == "output_prefix" for spec in self.specs)
        system_specs: List[ParamSpec] = []
        for s in SYSTEM_SPECS:
            if s.name == "task_type":
                try:
                    cloned_s = replace(s, default=self.task)
                except Exception:
                    cloned_s = copy.copy(s)
                    cloned_s.default = self.task
                system_specs.append(cloned_s)
            elif s.name != "output_prefix" or not local_prefix:
                system_specs.append(s)

        potential_specs = list(POTENTIAL_SPECS)
        if self.task in ("polarization", "ferroelectricity", "piezoelectricity"):
            defaults = dict(
                potential_type="mace_field", potential_file="MACEField-MH-1.model",
                dataset_type="pt_head", tensor_dtype="float64",
            )
            potential_specs = [
                replace(s, default=defaults[s.name]) if s.name in defaults else s
                for s in potential_specs
            ]
        return {
            "SYSTEM": system_specs,
            "EXECUTION": list(EXECUTION_SPECS),
            "POTENTIAL": potential_specs,
            self.task.upper(): self.specs,
        }

    def _template_sections(self):
        """Show the common dimension once while accepting legacy local keys."""
        from canvas.io.json_config import task_specs

        sections = self._assemble_sections()
        if (self.task in discover_available_tasks()
                and self.specs == self._discover_specs(self.task)):
            sections[self.task.upper()] = task_specs(self.task)
        if any(s.name == "lattice_dim" for s in sections["SYSTEM"]):
            sections[self.task.upper()] = [
                s for s in sections[self.task.upper()] if s.name != "lattice_dim"
            ]
        return sections

    def render_ini(self, width: int = 80) -> str:
        """
        Renders an authoritative INI template (task.in) with globally aligned
        columns, sanitized single-line annotations, and sub-category banners.

        Parameters:
            width (int): Horizontal character width for major headers and dividers.

        Returns:
            str: Pristine, fully formatted INI text deck ready to be saved to disk.
        """
        sections = self._template_sections()
        lines: List[str] = [
            "#" * width,
            f"# CANVAS SIMULATION CONFIGURATION DECK: {self.task.upper()}",
            f"# Auto-generated from canonical schema specifications (SSOT).",
            "#" * width,
            "",
        ]

        # ----------------------------------------------------------------------
        # Step 1: Global Column Width Determination across All Sections
        # ----------------------------------------------------------------------
        all_specs = [s for spec_list in sections.values() for s in spec_list]
        max_key_len = max((len(s.name) for s in all_specs), default=20)

        def _get_val_str(s: ParamSpec) -> str:
            """Serializes parameter default values into canonical INI string representations."""
            if isinstance(s.default, bool):
                return "true" if s.default else "false"
            elif s.default is None:
                return "none"
            elif isinstance(s.default, str) and (
                s.name == "lattice_dim" or "#" in s.default
                or s.default.lower() in {"none", "null", "true", "false"}
            ):
                # Preserve string defaults through the comment-aware INI
                # reader and smart scalar caster (e.g. colors and "none").
                return repr(s.default)
            return str(s.default)

        # Evaluate maximum serialized value length to prevent comment column collision
        max_val_len = max((len(_get_val_str(s)) for s in all_specs), default=10)

        # Establish fixed column boundaries with clean spacing margins
        key_col_width = max(26, max_key_len + 2)
        val_col_width = max(16, max_val_len + 3)

        # ----------------------------------------------------------------------
        # Step 2: Hierarchical Section & Sub-Category Block Emission
        # ----------------------------------------------------------------------
        for sec_name, spec_list in sections.items():
            lines.append(f"[{sec_name}]")

            current_category = None
            for s in spec_list:
                # Emit sub-category separator banner upon detecting a new category group
                if s.category and s.category != current_category:
                    current_category = s.category
                    lines.append(f"# --- {current_category} ---")

                val_str = _get_val_str(s)

                # Sanitize description strings by condensing internal newlines/spaces
                # into a single line to prevent layout wrapping or indent breaking
                clean_desc = " ".join(s.description.split())
                annotations = [clean_desc]

                # Serialize option choices strictly into an inline single-line format
                if s.choices:
                    choices_str = ", ".join(map(str, s.choices))
                    annotations.append(f"Options: [{choices_str}]")

                # Optionally append backward-compatible runtime aliases
                if self.include_aliases and s.aliases:
                    aliases_str = ", ".join(s.aliases)
                    annotations.append(f"Aliases: [{aliases_str}]")

                comment_str = " | ".join(annotations)

                # Format row with strict columnar alignment across key, value, and comment
                lines.append(
                    f"{s.name:<{key_col_width}} = {val_str:<{val_col_width}} # {comment_str}"
                )
            lines.append("")

        return "\n".join(lines)

    def render_yaml(self) -> str:
        """
        Renders a hierarchically annotated YAML template manifest.

        Returns:
            str: Pristine YAML manifest string.
        """
        sections = self._template_sections()
        lines: List[str] = [
            f"# ==============================================================================",
            f"# CANVAS SIMULATION MANIFEST: {self.task.upper()}",
            f"# Auto-generated from canonical schema specifications (SSOT).",
            f"# ==============================================================================",
            "",
        ]

        for sec_name, spec_list in sections.items():
            lines.append(f"# ------------------------------------------------------------------------------")
            lines.append(f"# SECTION: {sec_name}")
            lines.append(f"# ------------------------------------------------------------------------------")
            lines.append(f"{sec_name.lower()}:")

            current_category = None
            for s in spec_list:
                if s.category and s.category != current_category:
                    current_category = s.category
                    lines.append(f"  # --- {current_category} ---")

                # Condense description into single clean line
                clean_desc = " ".join(s.description.split())
                lines.append(f"  # {clean_desc}")

                if s.choices:
                    choices_str = ", ".join(map(str, s.choices))
                    lines.append(f"  # Valid Options : [{choices_str}]")

                if self.include_aliases and s.aliases:
                    lines.append(f"  # Accepted Aliases: {list(s.aliases)}")

                val_str = _yaml_default(s.default)

                lines.append(f"  {s.name}: {val_str}")
                lines.append("")

        return "\n".join(lines)

    def render_json(self) -> str:
        """Render defaults as typed JSON using the existing section structure.

        JSON has no comments, so descriptions and alias annotations remain in
        INI/YAML templates. Canonical names are the only emitted parameter keys.
        Non-finite numbers and unsupported default types are rejected.
        """
        sections = self._template_sections()
        local_names = {spec.name for spec in sections[self.task.upper()]}
        # A task owns its repeated fields (e.g. output_prefix, NEB endpoint).
        sections = {
            name: [s for s in specs if name == self.task.upper()
                   or s.name not in local_names]
            for name, specs in sections.items()
        }
        payload = {'schema_version': '1.0', **{
            name.lower(): {spec.name: spec.default for spec in specs}
            for name, specs in sections.items()
        }}

        def encode_default(value):
            """Represent filesystem defaults without evaluating expressions."""
            if isinstance(value, Path):
                return str(value)
            raise TypeError(
                f'Unsupported JSON template default type: {type(value).__name__}'
            )

        return json.dumps(
            payload, indent=2, ensure_ascii=False, allow_nan=False,
            default=encode_default,
        ) + '\n'

    def write(self, output_path: Union[str, Path]) -> Path:
        """
        Writes rendered template content to disk based on target file extension.

        Parameters:
            output_path (Union[str, Path]): Destination file path.

        Returns:
            Path: Resolved filesystem path of the emitted configuration deck.
        """
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        suffix = out.suffix.lower()
        if suffix == ".json":
            content = self.render_json()
        elif suffix in (".yaml", ".yml"):
            content = self.render_yaml()
        else:
            content = self.render_ini()

        out.write_text(content, encoding="utf-8")
        return out


def generate_template(
    task: str,
    output_filename: Union[str, Path] = "task.in",
    custom_specs: Optional[Sequence[ParamSpec]] = None,
    include_aliases: bool = False,
) -> Path:
    """
    Emits a clean, self-documenting configuration template for a requested task.

    Parameters:
        task (str): Target physical calculation task name.
        output_filename (Union[str, Path]): Destination file path (defaults to 'task.in').
        custom_specs (Optional[Sequence[ParamSpec]]): Explicit specifications override.
        include_aliases (bool): Include recognized aliases in inline comments.

    Returns:
        Path: Resolved filesystem path of the written file.
    """
    emitter = TemplateEmitter(
        task=task,
        custom_specs=custom_specs,
        include_aliases=include_aliases,
    )
    written_path = emitter.write(output_filename)
    sys.stdout.write(
        f">>> [CANVAS Template] Successfully generated '{task.upper()}' template "
        f"-> '{written_path}'\n"
    )
    sys.stdout.flush()
    return written_path


__all__ = [
    "discover_available_tasks",
    "TemplateEmitter",
    "generate_template",
]
