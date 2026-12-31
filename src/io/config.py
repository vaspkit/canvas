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
from canvas.core.task_policy import OFFLINE_TASKS
from canvas.io.logger import resolve_output_logfile
from canvas.io.plot_config import _uncomment
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.potentials.mlip.ml import INFERENCE_TYPES


_OFFLINE_TASKS = tuple([name] for name in OFFLINE_TASKS)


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
        EXECUTION_SPECS, POTENTIAL_SPECS, SYSTEM_SPECS, periodic_dimension, specs_to_aliases,
        specs_to_defaults,
    )

    # Retain the historical minimal INI defaults, deriving their values from
    # the shared registry. A deck without a potential still selects LJ.
    legacy_keys = {
        "task_type", "input_structure", "final_structure", "output_prefix",
        "print_interval", "traj_interval", "lattice_dim", "resume_calc",
        "potential_type", "lj_epsilon", "lj_sigma", "lj_cutoff",
        "potential_file", "compute_device", "tensor_dtype", "dataset_type",
    }
    shared = [*SYSTEM_SPECS, *POTENTIAL_SPECS]
    defaults = {key: value for key, value in specs_to_defaults(shared).items()
                if key in legacy_keys}
    defaults["pbc_dimension"] = periodic_dimension(defaults.pop("lattice_dim"))
    defaults["task_type"] = parse_task_types(defaults["task_type"])
    defaults["potential_type"] = "lj"

    params: Dict[str, Any] = {}
    raw_qpath_lines: List[str] = []
    system_dim = None
    plot_flags = {}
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

                if k in execution_keys and k in params and params[k] != _smart_cast(v):
                    raise ValueError(f"{filename}:{number}: conflicting values for {k}")
                canonical = global_k_map.get(k, k)
                if canonical == "lattice_dim" and (
                    section == "system" or k == "pbc_dimension"
                    or (section is None and k in ("dimension", "lattice_dim"))
                ):
                    count = periodic_dimension(_smart_cast(v))
                    if "pbc_dimension" in params and params["pbc_dimension"] != count:
                        raise ValueError(f"{filename}:{number}: conflicting dimensions")
                    params["pbc_dimension"] = count
                    if k == "lattice_dim":
                        system_dim = f"{count}D"
                    continue
                if canonical == "overwrite_results" and canonical in params:
                    if params[canonical] != _smart_cast(v):
                        raise ValueError("Conflicting overwrite_results and overwrite")
                k = canonical

                if k in ["qpath_segment", "qpath_segments"]:
                    parsed = _smart_cast(v)
                    if parsed is None:
                        continue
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
                    if k == "auto_plot":
                        plot_flags[section] = params[k]

    # Only explicit canonical labels also select a continuum formalism.
    # Legacy PBC counts alone must not disable automatic vacuum detection.
    if system_dim and not {"lattice_dim", "dim", "spatial_dim"}.intersection(params):
        if set(params.get("task_type", ())) & {"soec", "toec", "tensile", "crystor"}:
            params["lattice_dim"] = system_dim

    if raw_qpath_lines:
        params["qpath_segments"] = parse_qpath_segments(raw_qpath_lines)

    if explicit_only:
        return params

    log_file = resolve_output_logfile(params)
    supplied = params
    params = {**defaults, **params, "output_logfile": log_file}

    tasks = params["task_type"]
    if tasks == ["akmc"] and "output_prefix" not in supplied:
        params.pop("output_prefix", None)
    if params.get("traj_interval") is None:
        params["traj_interval"] = params.get("print_interval", 1)

    # An omitted INI field must not override MC's own observation cadence.
    # Other stages retain the shared defaults, including trajectory fallback.
    from canvas.mc.schema import DEFAULT_MC_PARAMS, MC_ALIASES, TASK_ALIASES, TASK_NAME

    mc_tasks = set(tasks).intersection((TASK_NAME, *TASK_ALIASES))
    if mc_tasks:
        explicit = {MC_ALIASES.get(k, k) for k, v in supplied.items() if v is not None}
        intervals = {
            k: DEFAULT_MC_PARAMS[k]
            for k in ("print_interval", "traj_interval") if k not in explicit
        }
        if mc_tasks == set(tasks):
            params.update(intervals)
        elif intervals:
            params["__task_parameters__"] = {
                task: intervals.copy() for task in mc_tasks
            }

    # Match the per-stage JSON scope without changing flat or single-task decks.
    if len(tasks) > 1 and plot_flags.keys() & set(tasks):
        params.pop("auto_plot", None)
        for section, enabled in plot_flags.items():
            if section in tasks:
                scopes = params.setdefault("__task_parameters__", {})
                scopes.setdefault(section, {})["auto_plot"] = enabled
            else:
                params["auto_plot"] = enabled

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
    if tasks == ["train"] or params.get("polar_grid_file") or params.get("potential_type") in (
        "eam", "sw", "tersoff", "meam", *INFERENCE_TYPES
    ):
        explicit = read_input(str(path), explicit_only=True)
        params["potential_file"] = explicit.get("potential_file")
    for values in (overrides or {}).values():
        params.update(values)
        if "traj_interval" in values:
            for scope in params.get("__task_parameters__", {}).values():
                scope.pop("traj_interval", None)
    if tasks == ["train"]:
        # The training schema uses potential_path for the foundation model.
        params.setdefault("potential_path", params["potential_file"])
        if params.get("additional_heads"):
            from canvas.train.schema import resolve_head_files

            params["additional_heads"] = resolve_head_files(
                params["additional_heads"], path.parent
            )
    specs = [spec for section in calculation_sections(tasks).values()
             for spec in section]
    path_keys = {
        key.lower()
        for spec in specs if spec.is_path
        for key in (spec.name, *spec.aliases)
    }
    if "polarization" in tasks or (
        "ferroelectricity" in tasks
        and params.get("fe_mode") not in ("field_scan", "sliding", "hysteresis", "temperature_scan")
    ):
        params.setdefault("polar_reference", "reference.vasp")
    path_keys.add("potential_path")
    if tasks == ["akmc"]:
        params.setdefault("output_dir", str(path.parent))
    if tasks in (["train"], ["crystor"], ["akmc"]):
        # Place a filename prefix inside the separately resolved output directory.
        path_keys.discard("output_prefix")
        path_keys.discard("prefix")
    for key in path_keys.intersection(params):
        value = params[key]
        if isinstance(value, str) and value.strip().lower() not in {"", "none", "null", "off"}:
            params[key] = str((path.parent / Path(value).expanduser()).resolve())
    if tasks == ["ferroelectricity"] and params.get("polar_trajectory"):
        params["input_structure"] = params["polar_trajectory"]
    if tasks == ["validation"] and "output_dir" not in params:
        params["output_dir"] = str(path.parent / "validation_results")
    params["__config_directory__"] = str(path.parent)
    return params


def preflight_calculation(params, manifest, *, receipt=None, observe=None):
    """Check concrete input files and the explicit result destination."""
    from canvas.core.task_policy import _UNFOLDING_TASKS, _requires_no_potential
    from canvas.io.config_paths import check_output_path
    from canvas.io.json_config import (
        canonical_task, task_specs, validate_legacy_scalars, validate_task_parameters,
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

    if "electric_field" in params:
        from canvas.potentials.mlip.mace_field import field_vector

        if field_vector(params["electric_field"]).any() and params.get("potential_type") != "mace_field":
            raise ValueError("electric_field requires potential_type=mace_field")
    initial = None
    if tasks == ["validation"]:
        values = {**params, **scopes.get("validation", {})}
        if values.get("reference_file") and str(values["reference_file"]).lower() != "none":
            input_file(values["reference_file"])
        if str(values.get("property_file")).lower() not in ("none", "", "null"):
            input_file(values["property_file"])
        if str(values.get("spectrum_file")).lower() not in ("none", "", "null"):
            input_file(values["spectrum_file"])
        if values.get("automation"):
            from canvas.validation.automation import inputs as automation_inputs

            base = Path(manifest).resolve().parent
            for path in automation_inputs(values["automation"], base)[1]:
                input_file(path)
        if values.get("propagation"):
            from canvas.validation.schema import propagation_files

            for path in propagation_files(values["propagation"]).values():
                input_file(Path(manifest).resolve().parent / path)
        for key in ("committee_files", "compare_files"):
            for member in values.get(key, []):
                input_file(Path(manifest).resolve().parent / Path(member).expanduser())
    if params.get("zbl_inner") or params.get("zbl_outer"):
        if not 0 < params.get("zbl_inner", 0) < params.get("zbl_outer", 0) < float("inf"):
            raise ValueError("Require 0 < zbl_inner < zbl_outer in angstrom")
        if "train" in tasks:
            raise ValueError("ZBL overlay is for evaluating residual potentials")
    if tasks not in _OFFLINE_TASKS and tasks[0] not in {"train", "crystor"}:
        try:
            initial = input_structure(params["input_structure"])
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{exc}. Supply [system] input_structure relative to the task "
                "file or use --system.input-structure with an existing structure."
            ) from exc

    if observe is not None and initial is not None:
        observe("structure", initial, params["input_structure"])
    use_potential = False
    file_keys = (
        "acoustic_file", "vibronic_file", "modes_file", "distorted_structure",
        "scattering_file", "receipt_index_file",
        "input_fc_file", "ifc_supercell_file", "nac_born_file",
        "input_fc2_file", "fc2_supercell_file", "input_fc3_file",
        "fc3_supercell_file", "plot_config_file", "polar_reference", "born_file", "switch_start", "wall_start", "wall_final", "slide_surface", "polar_trajectory", "polar_grid_file",
    )
    for task in tasks:
        values = {**params, **scopes.get(task, {})}
        if Path(manifest).suffix.lower() == ".in":
            validate_legacy_scalars(task, values)
        resolved = validate_task_parameters(task, values)
        if observe is not None:
            observe("task", task, resolved, values, initial)
        if task == "train":
            for files in resolved.get("additional_heads", {}).values():
                for filename in files.values():
                    input_file(filename)
        if task == "md" and resolved.get("calculate_thermal_conductivity"):
            if params.get("potential_type", "mace") not in ("lj", "eam", "mace"):
                raise ValueError("Heat current requires native LJ, EAM or local MACE")
            if initial is not None:
                dim = params.get("pbc_dimension", initial.pbc_dimension)
                mode = resolved.get("heat_response", "bulk")
                mixture = len(set(initial.elements)) > 1
                if initial.num_atoms < 2 or dim != (2 if mode == "sheet" else 3):
                    raise ValueError("Check periodic dimension and heat_response")
                if dim == 3 and mixture != (mode == "onsager"):
                    raise ValueError("Use bulk for one species or onsager for mixtures")
        if task == "gsfe" and resolved.get("calc_polarization"):
            if params.get("potential_type") != "mace_field":
                raise ValueError("calc_polarization requires potential_type=mace_field")
            if task == tasks[0] and initial is not None:
                sheet = initial.copy()
                if "pbc_dimension" in params:
                    sheet.pbc_dimension = params["pbc_dimension"]
                axis = "xyz".index(resolved["normal_axis"])
                if sheet.pbc_dimension != 2 or sheet.pbc[axis]:
                    raise ValueError(
                        "Use lattice_dim=2D with a nonperiodic slip normal"
                    )
        if task == "piezoelectricity":
            if params.get("potential_type") != "mace_field":
                raise ValueError("piezoelectricity requires mace_field")
            if task == tasks[0] and initial is not None:
                dim = params.get("pbc_dimension", initial.pbc_dimension)
                if dim not in (2, 3) or (dim == 2 and resolved["calculate_dielectric"]):
                    raise ValueError("Use 2D or 3D and bulk only for g, h and k")
        bias = task == "ferroelectricity" and resolved.get("fe_mode") in (
            "field_scan", "sliding", "hysteresis"
        )
        sampling = task == "ferroelectricity" and resolved.get("fe_mode") in (
            "temperature_scan", "local_polarization", "phase_transition", "electrocaloric"
        )
        if task == "ferroelectricity" and resolved.get("fe_mode") in (
            "domain_wall", "wall_migration"
        ):
            if params.get("potential_type") != "mace_field":
                raise ValueError("Walls require zero-field mace_field")
            if task == tasks[0] and initial is not None:
                from canvas.ferroelectricity.wall_geometry import parent

                parent(initial, resolved)
        elif sampling:
            if resolved["fe_mode"] in ("phase_transition", "electrocaloric"):
                if task == tasks[0] and initial is not None and (
                    params.get("pbc_dimension", 3) != 3 or not all(initial.pbc)
                ):
                    raise ValueError("Thermal polar response requires a 3D cell")
                if resolved.get("polar_grid_file") and params.get("potential_file"):
                    raise ValueError("For replay omit the potential and use polar_grid_file")
            if not _requires_no_potential(task, resolved) and params.get("potential_type") != "mace_field":
                raise ValueError("Polar trajectory inference requires mace_field")
        elif bias:
            if params.get("potential_type") != "mace_field":
                raise ValueError("Field and sliding modes require mace_field")
            if task == tasks[0] and initial is not None:
                dim = params.get("pbc_dimension", initial.pbc_dimension)
                if dim not in (1, 2, 3) or (resolved["fe_mode"] == "sliding" and dim != 2):
                    raise ValueError("Use periodic input, lattice_dim=2D for sliding")
        elif task in ("polarization", "ferroelectricity"):
            if (task == "polarization" and not resolved.get("born_file")
                    and params.get("potential_type") != "mace_field"):
                raise ValueError("polarization requires mace_field or a full born_file")
            if task == tasks[0] and initial is not None:
                from canvas.polarization.engine import mapped_path

                mapped = initial.copy()
                if "pbc_dimension" in params:
                    mapped.pbc_dimension = params["pbc_dimension"]
                if task == "ferroelectricity" and not all(mapped.pbc):
                    raise ValueError("Ferroelectric paths require 3D periodicity")
                mapped_path(mapped, resolved)
        if task == "neb":
            final = (resolved.get("final_structure") if isinstance(resolved, dict)
                     else resolved.final_structure)
            input_structure(final)
        for key in file_keys:
            if key == "polar_reference" and (bias or sampling and not resolved.get(key)):
                continue
            if values.get(key) and str(values[key]).lower() not in {"none", "null"}:
                input_file(values[key])
        if task != "train" and not _requires_no_potential(task, values):
            if task not in _UNFOLDING_TASKS or not unfolding_disabled(task, values):
                use_potential = True
    if params.get("potential_type") == "gpw":
        from canvas.potentials.dft.gpw import GPWPotential

        if not use_potential or set(tasks) - {"single_point", "relax"}:
            raise ValueError("GPW supports single_point and relax")
        for path in GPWPotential.inputs(params).values():
            input_file(path)
        if initial is not None:
            GPWPotential.check_structure(_configured_periodicity(manifest, params, initial),
                                         GPWPotential.expected_elements(params))
    if params.get("potential_type") == "vasp":
        from canvas.potentials.dft.vasp import VASP_TASKS, VASPPotential

        if not use_potential or set(tasks) - VASP_TASKS:
            raise ValueError("VASP supports " + ", ".join(sorted(VASP_TASKS)))
        backend = VASPPotential(**params)
        for path in backend.paths.values():
            input_file(path)
        if initial is not None:
            backend.validate_structure(initial)
    if use_potential and params.get("potential_type") in INFERENCE_TYPES:
        from canvas.potentials.base import BasePotential

        path = BasePotential.require_potential_file(
            params.get("potential_file"), owner=params["potential_type"]
        )
        if not path.stat().st_size:
            raise ValueError(f"Empty model checkpoint: {path}")
        if params["potential_type"] == "hyff":
            from canvas.potentials.mlip.hyff import validate_options

            validate_options(
                params.get("compute_device", "cpu"),
                params.get("tensor_dtype", "auto"),
                params.get("dataset_type"),
            )
            if path.suffix != ".safetensors":
                raise ValueError("HyFF requires a local .safetensors checkpoint")
            input_file(path.with_suffix(".json"))
        elif (
            params["potential_type"] != "nep"
            and params.get("compute_device", "cpu") != "cpu"
        ):
            raise ValueError("Optional ML calculators require compute_device=cpu")
        input_file(path)
    if use_potential and params.get("potential_type", "lj") in ("mace", "mace_field"):
        model = params.get("potential_file", "mace_model.model")
        path = Path(model).expanduser()
        if not path.is_absolute():
            path = Path(manifest).parent / path
        input_file(path)
        if path.stat().st_size == 0:
            raise ValueError(f"Empty MACE model: {path}")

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
        from canvas.potentials.empirical.meam import meam_options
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
        from canvas.potentials.empirical.eam import EAMPotential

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
    if observe is not None:
        observe("potential", params, use_potential, initial, manifest)
        paths = set(inputs[1:])
        base = Path(manifest).resolve().parent
        from canvas.io.plot_config import load_plot_config

        for task in tasks:
            values = {**params, **scopes.get(task, {})}
            paths.update(load_plot_config(values, launch_dir=base).files)
            specs = {spec.name: spec for spec in task_specs(task)}
            for key in specs.keys() | {"train_file", "valid_file", "test_file"}:
                value = values.get(key)
                if (key not in specs or specs[key].is_path) and isinstance(value, str) and (
                    value.lower() not in {"none", "null", ""} and
                    not key.startswith(("output", "result", "checkpoint", "log", "final"))
                ):
                    path = base / Path(value).expanduser()
                    if path.is_file():
                        paths.add(path.resolve())
            if task == "convergence":
                resolved = validate_task_parameters(task, values)
                for key, value in resolved["fixed_parameters"].items():
                    if isinstance(value, str):
                        path = base / Path(value).expanduser()
                        if path.is_file():
                            paths.add(path.resolve())
        observe("input_files", paths)


def _configured_periodicity(filepath, params, struct):
    """Resolve the same periodic axes for preflight and execution."""
    if Path(filepath).suffix.lower() == ".json":
        explicit_pbc = getattr(params, "sources", {}).get("system.pbc_dimension")
        explicit_pbc = explicit_pbc not in (None, "schema default")
    else:
        explicit_pbc = "pbc_dimension" in read_input(filepath, explicit_only=True)
    if 'pbc_dimension' in params and (explicit_pbc or not hasattr(struct, "_pbc")):
        struct = struct.copy()
        struct.pbc_dimension = int(params['pbc_dimension'])
    return struct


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
        if task_list not in _OFFLINE_TASKS and not is_train_only and Path(struct_path).is_file():
            struct = Structure.from_file(
                struct_path, backend=None, pbc_dimension=params.get("pbc_dimension", 3)
            )
        elif is_crystor_first or is_train_only or task_list in _OFFLINE_TASKS:
            # Crystor will synthesize structures dynamically from stoichiometry; inject placeholder
            struct = Structure._from_native(
                lattice=np.eye(3, dtype=np.float64) * 10.0,
                frac_coords=np.zeros((0, 3), dtype=np.float64),
                elements=[],
                comment="Crystor_Initialization_Placeholder",
            )
        else:
            struct = Structure.from_file(
                struct_path, backend=None, pbc_dimension=params.get("pbc_dimension", 3)
            )

    struct = Structure.coerce(struct)

    struct = _configured_periodicity(filepath, params, struct)

    # 2. Potential engine initialization
    pot = None

    from canvas.core.task_policy import _UNFOLDING_TASKS, _requires_no_potential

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
    else:
        from canvas.potentials.factory import build_potential

        pot = build_potential(params, filepath)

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
