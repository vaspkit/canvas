"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.io.config
Author: CANVAS Core Development Team

Parameter manifest parser and calculation initialization factory.
Acts as a stateless gateway delegating hyperparameters directly to modular schemas.
Supports automated multi-head dataset routing for neural network potential evaluators.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from canvas.core.structure import Structure
from canvas.io.logger import resolve_output_logfile
from canvas.io.plot_config import _uncomment
from canvas.potentials.lennard_jones import LennardJonesPotential
from canvas.potentials.ml import ML_TYPES, from_parameters
from canvas.potentials.mace import MACEPotential
from canvas.potentials.hyff import HyFFPotential


def parse_task_types(raw_val: Any) -> List[str]:
    """
    Parses multi-task execution sequences supporting arbitrary delimiters:
    commas, semicolons, whitespace, brackets, and arrows.
    """
    if isinstance(raw_val, list):
        return [str(item).strip().lower() for item in raw_val if str(item).strip()]

    clean_val = str(raw_val)
    for sep in [",", ";", "[", "]", "(", ")", "->"]:
        clean_val = clean_val.replace(sep, " ")
    return [task.strip().lower() for task in clean_val.split() if task.strip()]


def parse_qpath_segments(raw_lines: List[str]) -> List[Dict[str, Any]]:
    """
    Parses explicit Brillouin-zone reciprocal wavevector path definitions.
    Format per line: 'LABEL qx qy qz -> LABEL qx qy qz [N]'
    """
    segments: List[Dict[str, Any]] = []

    for raw_entry in raw_lines:
        sub_tokens = [tok.strip() for tok in raw_entry.split(";") if tok.strip()]
        for token in sub_tokens:
            if "->" not in token:
                continue
            parts = token.split("->")
            start_part = parts[0].strip().split()
            end_part = parts[1].strip().split()

            if len(start_part) < 4 or len(end_part) < 4:
                raise ValueError(
                    f"Malformed qpath_segment: '{token}'. Expected 'LABEL qx qy qz -> LABEL qx qy qz [N]'"
                )

            label_start = start_part[0]
            q_start = np.array([float(x) for x in start_part[1:4]], dtype=np.float64)

            label_end = end_part[0]
            q_end = np.array([float(x) for x in end_part[1:4]], dtype=np.float64)

            fixed_points: Optional[int] = None
            if len(end_part) >= 5:
                try:
                    fixed_points = int(end_part[4])
                except ValueError:
                    fixed_points = None

            segments.append({
                "label_start": label_start,
                "q_start": q_start,
                "label_end": label_end,
                "q_end": q_end,
                "fixed_points": fixed_points,
            })

    return segments


def _smart_cast(val_str: str) -> Any:
    """
    Infers and casts string values into boolean, integer, float, or list objects.
    """
    lower_str = val_str.lower()
    if lower_str in ("true", "yes", "on", ".true."):
        return True
    if lower_str in ("false", "no", "off", ".false."):
        return False
    if lower_str in ('none', 'null'):
        return None
    if val_str.startswith(('[', '{', '(', '"', "'")):
        try:
            return ast.literal_eval(val_str)
        except (ValueError, SyntaxError):
            pass

    if " " in val_str:
        tokens = val_str.split()
        try:
            return [int(t) for t in tokens]
        except ValueError:
            try:
                return [float(t) for t in tokens]
            except ValueError:
                return val_str

    try:
        return int(val_str)
    except ValueError:
        pass

    try:
        return float(val_str)
    except ValueError:
        pass

    return val_str


def read_input(filename: str = "task.in", *, explicit_only: bool = False) -> Dict[str, Any]:
    """
    Reads and parses a flat or key-value task.in parameter manifest into a configuration dict.
    Maps legacy single-word shortcuts to canonical schema keys.
    Use explicit_only to retrieve supplied INI keys before task-specific validation.
    """
    if Path(filename).suffix.lower() == '.json':
        from canvas.io.json_config import read_json_config

        return read_json_config(filename)

    from canvas.io.schema import (
        EXECUTION_SPECS, POTENTIAL_SPECS, SYSTEM_SPECS, specs_to_aliases,
        specs_to_defaults,
    )

    # Retain the historical minimal INI defaults, deriving their values from
    # the shared registry. A deck without a potential still selects LJ.
    legacy_keys = {
        "task_type", "input_structure", "final_structure", "output_prefix",
        "print_interval", "traj_interval", "pbc_dimension", "resume_calc",
        "potential_type", "lj_epsilon", "lj_sigma", "lj_cutoff",
        "potential_file", "compute_device", "tensor_dtype", "dataset_type",
    }
    shared = [*SYSTEM_SPECS, *POTENTIAL_SPECS]
    defaults = {key: value for key, value in specs_to_defaults(shared).items()
                if key in legacy_keys}
    defaults["task_type"] = parse_task_types(defaults["task_type"])
    defaults["potential_type"] = "lj"

    params: Dict[str, Any] = {}
    raw_qpath_lines: List[str] = []
    global_k_map = specs_to_aliases(shared)
    execution_keys = specs_to_aliases(EXECUTION_SPECS)

    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f_in:
            section = None
            for number, line in enumerate(f_in, 1):
                line = line.strip()
                if line.startswith('[') and line.endswith(']'):
                    section = line[1:-1].strip().lower()
                if line.lower() == '[workflow]' or line.lower().startswith('[job.'):
                    raise ValueError(
                        'This is a multi-job example deck. Execute its Python '
                        'launcher with --format input.'
                    )
                delimiter = "=" if "=" in line else ":" if ":" in line else None
                if not delimiter or line.startswith("#"):
                    continue
                k, v = map(str.strip, line.split(delimiter, 1))
                k = k.lower()
                if section == 'execution':
                    if k not in execution_keys:
                        raise ValueError(
                            f'{filename}:{number}: unknown execution parameter {k!r}'
                        )
                    k = execution_keys[k]

                v = _uncomment(v).strip()

                if k == 'potential_path':
                    # Training owns this field; simulation aliases also retain
                    # their existing canonical potential_file mapping below.
                    params['potential_path'] = _smart_cast(v)

                k = global_k_map.get(k, k)

                if k in ["qpath_segment", "qpath_segments"]:
                    parsed = _smart_cast(v)
                    if isinstance(parsed, (list, tuple)):
                        params['qpath_segments'] = parsed
                    else:
                        raw_qpath_lines.append(str(parsed))
                elif k == "task_type":
                    params["task_type"] = parse_task_types(_smart_cast(v))
                elif k in [
                    "input_structure",
                    "final_structure",
                    "output_prefix",
                    "potential_file",
                    "output_logfile",
                    "dataset_type",
                ]:
                    parsed = _smart_cast(v)
                    params[k] = parsed if isinstance(parsed, str) or parsed is None else v
                elif k in ["potential_type", "compute_device", "tensor_dtype", "execution_mode"]:
                    params[k] = str(_smart_cast(v)).lower()
                else:
                    params[k] = _smart_cast(v)

    if raw_qpath_lines:
        params["qpath_segments"] = parse_qpath_segments(raw_qpath_lines)

    if explicit_only:
        return params

    log_file = resolve_output_logfile(params)
    params = {**defaults, **params, "output_logfile": log_file}

    if params.get("traj_interval") is None:
        from canvas.mc.schema import MC_SPECS, TASK_ALIASES, TASK_NAME

        tasks = params["task_type"]
        mc_tasks = set(tasks).intersection((TASK_NAME, *TASK_ALIASES))
        params["traj_interval"] = params.get("print_interval", 1)
        if mc_tasks:
            mc_interval = next(
                spec.default for spec in MC_SPECS if spec.name == "traj_interval"
            )
            if mc_tasks == set(tasks):
                params["traj_interval"] = mc_interval
            else:
                params["__task_parameters__"] = {
                    task: {"traj_interval": mc_interval} for task in mc_tasks
                }

    from canvas.core.execution import (
        resolve_execution_params, validate_execution_support,
    )

    params.update(resolve_execution_params(params))
    validate_execution_support(params)
    return params


def read_calculation_input(filepath, *, expected_task=None, overrides=None):
    """Read a calculation deck with paths relative to the deck directory."""
    from canvas.io.json_config import (
        calculation_sections, canonical_task, read_json_config,
    )

    path = Path(filepath).expanduser().resolve()
    if path.suffix.lower() == ".json":
        return read_json_config(path, expected_task=expected_task, overrides=overrides)

    params = read_input(str(path))
    tasks = [canonical_task(name) for name in parse_task_types(params["task_type"])]
    if expected_task and tasks != [canonical_task(expected_task)]:
        raise ValueError(f"The manifest must select task_type={expected_task}")
    if params.get("potential_type") in ("eam", "sw", "tersoff", "meam", *ML_TYPES):
        explicit = read_input(str(path), explicit_only=True)
        params["potential_file"] = explicit.get("potential_file")
    for values in (overrides or {}).values():
        params.update(values)
        if "traj_interval" in values:
            for scope in params.get("__task_parameters__", {}).values():
                scope.pop("traj_interval", None)
    specs = [spec for section in calculation_sections(tasks).values()
             for spec in section]
    path_keys = {
        key.lower()
        for spec in specs if spec.is_path
        for key in (spec.name, *spec.aliases)
    }
    path_keys.add("potential_path")
    if tasks in (["train"], ["crystor"]):
        # Both tasks place a filename prefix inside the output directory.
        path_keys.discard("output_prefix")
        path_keys.discard("prefix")
    for key in path_keys.intersection(params):
        value = params[key]
        if isinstance(value, str) and value.strip().lower() not in {"", "none", "null", "off"}:
            params[key] = str((path.parent / Path(value).expanduser()).resolve())
    if tasks == ["validation"] and "output_dir" not in params:
        params["output_dir"] = str(path.parent / "validation_results")
    params["__config_directory__"] = str(path.parent)
    return params


def preflight_calculation(params, manifest, *, receipt=None):
    """Check concrete input files and the explicit result destination."""
    from canvas.controller import _UNFOLDING_TASKS, _requires_no_potential
    from canvas.io.config_paths import check_output_path
    from canvas.io.json_config import (
        canonical_task, validate_legacy_scalars, validate_task_parameters,
    )
    from canvas.unfolding.workflow import unfolding_disabled

    tasks = [canonical_task(name) for name in parse_task_types(params["task_type"])]
    scopes = params.get("__task_parameters__", {})
    inputs = [manifest]

    def input_file(value):
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        inputs.append(path)

    def input_structure(value):
        input_file(value)
        try:
            return Structure.from_file(value, backend=None)
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Invalid structure file {value}: {exc}") from exc

    initial = None
    if tasks == ["validation"]:
        values = {**params, **scopes.get("validation", {})}
        if values.get("reference_file") and str(values["reference_file"]).lower() != "none":
            input_file(values["reference_file"])
        if str(values.get("property_file")).lower() not in ("none", "", "null"):
            input_file(values["property_file"])
        if str(values.get("spectrum_file")).lower() not in ("none", "", "null"):
            input_file(values["spectrum_file"])
        for key in ("committee_files", "compare_files"):
            for member in values.get(key, []):
                input_file(Path(manifest).resolve().parent / Path(member).expanduser())
    if params.get("zbl_inner") or params.get("zbl_outer"):
        if not 0 < params.get("zbl_inner", 0) < params.get("zbl_outer", 0) < float("inf"):
            raise ValueError("Require 0 < zbl_inner < zbl_outer in angstrom")
        if "train" in tasks:
            raise ValueError("ZBL overlay is for evaluating residual potentials")
    if tasks not in (["phase"], ["database"], ["battery"], ["free_energy"]) and tasks[0] not in {"train", "crystor"}:
        initial = input_structure(params["input_structure"])

    use_potential = False
    file_keys = (
        "input_fc_file", "ifc_supercell_file", "nac_born_file",
        "input_fc2_file", "fc2_supercell_file", "input_fc3_file",
        "fc3_supercell_file", "plot_config_file",
    )
    for task in tasks:
        values = {**params, **scopes.get(task, {})}
        if Path(manifest).suffix.lower() == ".in":
            validate_legacy_scalars(task, values)
        resolved = validate_task_parameters(task, values)
        if task == "md" and resolved.get("calculate_thermal_conductivity"):
            if params.get("potential_type", "mace") not in ("lj", "eam"):
                raise ValueError("Heat current requires native LJ or EAM")
            if initial is not None and (
                len(set(initial.elements)) != 1 or initial.num_atoms < 2
                or not all(initial.pbc) or params.get("pbc_dimension", 3) != 3
            ):
                raise ValueError("Heat current requires a single-element 3D cell")
        if task == "neb":
            final = (resolved.get("final_structure") if isinstance(resolved, dict)
                     else resolved.final_structure)
            input_structure(final)
        for key in file_keys:
            if values.get(key) and str(values[key]).lower() not in {"none", "null"}:
                input_file(values[key])
        if task != "train" and not _requires_no_potential(task, values):
            if task not in _UNFOLDING_TASKS or not unfolding_disabled(task, values):
                use_potential = True
    if use_potential and params.get("potential_type") in ML_TYPES:
        from canvas.potentials.base import BasePotential

        path = BasePotential.require_potential_file(
            params.get("potential_file"), owner=params["potential_type"]
        )
        if not path.stat().st_size:
            raise ValueError(f"Empty model checkpoint: {path}")
        if (
            params["potential_type"] != "nep"
            and params.get("compute_device", "cpu") != "cpu"
        ):
            raise ValueError("Optional ML calculators require compute_device=cpu")
        input_file(path)
    if use_potential and params.get("potential_type", "lj") == "mace":
        model = params.get("potential_file", "mace_model.model")
        path = Path(model).expanduser()
        if not path.is_absolute():
            path = Path(manifest).parent / path
        input_file(path)
        if path.stat().st_size == 0:
            raise ValueError(f"Empty MACE model: {path}")

    if use_potential and params.get("potential_type", "lj") == "hyff":
        model = params.get("potential_file")
        if not model:
            raise ValueError(
                "HyFF requires potential_file (a local .safetensors checkpoint)"
            )
        path = Path(model).expanduser()
        if not path.is_absolute():
            path = Path(manifest).parent / path
        input_file(path)
        if path.stat().st_size == 0:
            raise ValueError(f"Empty HyFF model: {path}")

    if use_potential and params.get("potential_type") in ("lj", "eam"):
        if params.get("compute_device", "cpu") != "cpu":
            raise ValueError("Native LJ and EAM require compute_device=cpu")
        if params["potential_type"] == "lj":
            LennardJonesPotential(
                **{k[3:]: params[k] for k in ("lj_sigma", "lj_epsilon", "lj_cutoff")
                   if k in params}
            )

    if use_potential and params.get("potential_type") in ("sw", "tersoff", "meam"):
        from canvas.potentials import BasePotential, check_potential, get_potential

        name = params["potential_type"]
        if params.get("compute_device", "cpu") != "cpu":
            raise ValueError(f"{name} requires compute_device=cpu")
        path = BasePotential.require_potential_file(
            params.get("potential_file"), owner=name
        )
        input_file(path)
        from canvas.potentials.meam import meam_options
        if name == "meam":
            input_file(BasePotential.require_potential_file(
                params.get("library_file"), owner="MEAM library_file"
            ))
        table = get_potential(name, model_path=path, **meam_options(params))
        if initial is not None:
            if tasks[0] == "mc" and "Vac" in initial.elements:
                table.validate_elements(set(initial.elements) - {"Vac"})
            else:
                check_potential(table, initial)

    if use_potential and params.get("potential_type") == "eam":
        from canvas.potentials.eam import EAMPotential

        path = EAMPotential.require_potential_file(params.get("potential_file"), owner="EAMPotential")
        input_file(path)
        table = EAMPotential(path, pair_style=params.get("pair_style"))
        if initial is not None and not (
            tasks[0] == "mc" and "Vac" in initial.elements
        ):
            from canvas.potentials import check_potential

            check_potential(table, initial)

    if receipt:
        check_output_path(receipt, inputs)


def from_config(
    filepath: str = "task.in", struct: Optional[Structure] = None, *, parameters=None
) -> Structure:
    """
    Initializes a Structure instance bound to a configured CalculateController
    using parameters parsed from an task.in manifest.

    Dispatches configuration options to corresponding potential models
    (e.g., forwarding dataset_type to multi-head MACE models).
    """
    params = read_calculation_input(filepath) if parameters is None else parameters
    receipt = params.get("result_json_file")
    if receipt and Path(receipt).expanduser().resolve() == Path(filepath).resolve():
        raise ValueError("Result JSON cannot replace the input manifest")

    raw_tasks = params.get("task_type", ["opt"])
    task_list = raw_tasks if isinstance(raw_tasks, list) else [str(raw_tasks)]
    is_train_task = any(t in task_list for t in ("train", "training", "finetune", "fine_tune"))
    is_train_only = is_train_task and len(task_list) == 1
    if is_train_only and params.get('train_file'):
        if params.get('input_structure') in (None, 'POSCAR'):
            params['input_structure'] = params['train_file']
    is_crystor_first = (len(task_list) > 0 and task_list[0] in ("crystor", "csp", "crystal_predictor"))

    # 1. Structure loading with fallback for pure-generative workflows
    if struct is None:
        struct_path = str(params.get("input_structure", "POSCAR"))
        if task_list not in (["phase"], ["database"], ["battery"], ["free_energy"]) and not is_train_only and Path(struct_path).is_file():
            struct = Structure.from_file(struct_path, backend=None)
        elif is_crystor_first or is_train_only or task_list in (["phase"], ["database"], ["battery"], ["free_energy"]):
            # Crystor will synthesize structures dynamically from stoichiometry; inject placeholder
            struct = Structure._from_native(
                lattice=np.eye(3, dtype=np.float64) * 10.0,
                frac_coords=np.zeros((0, 3), dtype=np.float64),
                elements=[],
                comment="Crystor_Initialization_Placeholder",
            )
        else:
            struct = Structure.from_file(struct_path, backend=None)

    struct = Structure.coerce(struct)

    if Path(filepath).suffix.lower() == ".json":
        explicit_pbc = getattr(params, "sources", {}).get("system.pbc_dimension")
        explicit_pbc = explicit_pbc not in (None, "schema default")
    else:
        explicit_pbc = "pbc_dimension" in read_input(filepath, explicit_only=True)
    if 'pbc_dimension' in params and (explicit_pbc or not hasattr(struct, "_pbc")):
        struct = struct.copy()
        struct.pbc_dimension = int(params['pbc_dimension'])

    # 2. Potential engine initialization
    pot_type = str(params.get("potential_type", "lj")).lower()
    pot = None

    from canvas.controller import _UNFOLDING_TASKS, _requires_no_potential

    scopes = params.get("__task_parameters__", {})
    data_only = bool(task_list) and all(
        _requires_no_potential(task, {**params, **scopes.get(task, {})})
        for task in task_list
    )
    disabled_unfolding = False
    if task_list and all(task in _UNFOLDING_TASKS for task in task_list):
        from canvas.unfolding.workflow import unfolding_disabled

        disabled_unfolding = all(
            unfolding_disabled(task, {**params, **scopes.get(task, {})})
            for task in task_list
        )
    if data_only or disabled_unfolding:
        pot = None
    elif is_train_only:
        # Training owns dataset and model loading; no simulation calculator.
        pot = None
    elif pot_type in ("lj", "eam") and params.get("compute_device", "cpu") != "cpu":
        raise ValueError("Native LJ and EAM require compute_device=cpu")
    elif pot_type == "lj":
        pot = LennardJonesPotential(
            epsilon=float(params.get("lj_epsilon", 0.01032)),
            sigma=float(params.get("lj_sigma", 3.405)),
            cutoff=float(params.get("lj_cutoff", 5.50)),
        )
    elif pot_type in ("sw", "tersoff", "meam"):
        from canvas.potentials import get_potential
        from canvas.potentials.meam import meam_options

        if params.get("compute_device", "cpu") != "cpu":
            raise ValueError(f"{pot_type} requires compute_device=cpu")
        pot = get_potential(
            pot_type, model_path=params.get("potential_file"), **meam_options(params)
        )
    elif pot_type == "eam":
        from canvas.potentials.eam import EAMPotential

        pot = EAMPotential(params.get("potential_file"), pair_style=params.get("pair_style"))
    elif pot_type in ML_TYPES:
        pot = from_parameters(params)
    elif pot_type == "mace":
        model_file = params.get("potential_file", params.get("potential_path", "mace_model.model"))
        if Path(filepath).suffix.lower() == ".json" and model_file == "mace_model.model":
            model_file = str(Path(filepath).resolve().parent / model_file)
        # An explicitly selected file-based potential must initialize or fail,
        # including training and generative workflows. Never continue with None.
        pot = MACEPotential(
            model_path=model_file,
            device=str(params.get("compute_device", "cpu")),
            dtype=str(params.get("tensor_dtype", "float64")),
            dataset_type=params.get("dataset_type", None),
        )
    elif pot_type == "hyff":
        model_file = params.get("potential_file", params.get("potential_path"))
        if Path(filepath).suffix.lower() == ".json" and model_file:
            candidate = Path(str(model_file)).expanduser()
            if not candidate.is_absolute():
                model_file = str(Path(filepath).resolve().parent / candidate)
        pot = HyFFPotential(
            model_path=model_file,
            device=str(params.get("compute_device", "cpu")),
        )
    else:
        if not is_train_task and not (is_crystor_first and len(task_list) == 1):
            raise ValueError(f"Unsupported potential type: '{pot_type}'")

    if pot_type in ("lj", "eam", "sw", "tersoff", "meam") and pot is not None:
        from canvas.potentials.precision import configure_precision

        configure_precision(pot, params.get("tensor_dtype", "auto"))
    if params.get("zbl_outer") or params.get("zbl_inner"):
        from canvas.potentials.zbl import ZBLPotential

        if pot is None:
            raise ValueError("ZBL requires an explicit residual potential")
        pot = ZBLPotential(pot, params.get("zbl_inner", 0), params.get("zbl_outer", 0))

    sources = getattr(params, "sources", None)
    if sources is not None:
        params = {**params, "__config_sources__": sources}
    struct.calculate.setup(potential=pot, **params)
    return struct


__all__ = [
    "read_input",
    "from_config",
    "parse_task_types",
    "parse_qpath_segments",
]
