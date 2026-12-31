"""Strict JSON workflow definitions and typed, named dependency references."""

from copy import deepcopy
import json
import math
from pathlib import Path
import re

from canvas.io.json_config import canonical_task
from canvas.io.json_files import _finite_configuration, read_json, strict_json_loads
from canvas.io.schema import POTENTIAL_SPECS, periodic_dimension
from canvas.potentials.mlip.ml import INFERENCE_TYPES
from canvas.workflow.adapters import input_ports, output_ports, prepare_parameters
from canvas.workflow.artifacts import digest_file, load_artifact
from canvas.workflow.transforms import validate_transform

NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


def _absolute_paths(values, specs, base):
    """Bind inherited path settings to the file that declares them."""
    paths = {
        key for spec in specs if spec.is_path for key in (spec.name, *spec.aliases)
    }
    return {
        key: (
            str((base / Path(value).expanduser()).resolve())
            if key in paths and isinstance(value, str) and value
            else value
        )
        for key, value in values.items()
    }


def reference(value):
    """Parse @node.output or @inputs.name; filenames never start with @."""
    if not isinstance(value, str) or not value.startswith("@"):
        return None
    parts = value[1:].split(".")
    if len(parts) != 2 or not all(NAME.fullmatch(part) for part in parts):
        raise ValueError(f"Invalid workflow reference: {value}")
    return tuple(parts)


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def value_type(value):
    """Identify portable input types before executing any model."""
    from canvas.core.structure import Structure
    from canvas.phonon.force_constants import StrictForceConstants

    if isinstance(value, StrictForceConstants):
        return "force_constants"
    if isinstance(value, Structure):
        return "structure"
    if isinstance(value, dict):
        if value.get("candidate_version") == "1.0":
            return "candidate"
        if value.get("candidate_records_version") == "1.0":
            return "candidate_records"
        if "file" in value:
            return "structure"
        if "type" in value:
            return value["type"]
        if "artifact_file" in value:
            outputs = load_artifact(value["artifact_file"], value["sha256"])
            if value["output"] not in outputs:
                raise ValueError(f'Missing external artifact output: {value["output"]}')
            return value_type(outputs[value["output"]])
    if isinstance(value, str):
        return "structure"  # Direct string inputs denote structure filenames.
    if isinstance(value, list):
        return (
            "structures"
            if all(isinstance(v, Structure) for v in value)
            else "collection"
        )
    if type(value) is bool:
        return "boolean"
    if type(value) in (int, float):
        return "number"
    return "data"


def _normalize_dimension(values):
    """Keep workflow identities and axis checks in integer PBC units."""
    if "lattice_dim" in values:
        count = periodic_dimension(values.pop("lattice_dim"))
        if "pbc_dimension" in values and values["pbc_dimension"] != count:
            raise ValueError("Conflicting workflow dimensions")
        values["pbc_dimension"] = count


def _input(value, base):
    if reference(value):
        return value
    if isinstance(value, str):
        value = {"file": value}
    if not isinstance(value, dict):
        return value
    if "file" in value:
        if set(value) - {"file", "pbc_dimension", "lattice_dim"}:
            raise ValueError("Unknown file-input fields")
        value = dict(value)
        _normalize_dimension(value)
        value["file"] = str((base / Path(value["file"]).expanduser()).resolve())
        if not Path(value["file"]).is_file():
            raise FileNotFoundError(value["file"])
        if "pbc_dimension" in value and (
            type(value["pbc_dimension"]) is not int
            or value["pbc_dimension"] not in range(4)
        ):
            raise ValueError("pbc_dimension must be an integer in 0..3")
    elif "artifact_file" in value:
        if set(value) != {"artifact_file", "output", "sha256"}:
            raise ValueError("External artifacts require artifact_file, output, sha256")
        value = {
            **value,
            "artifact_file": str((base / value["artifact_file"]).resolve()),
        }
        if digest_file(value["artifact_file"]) != value["sha256"]:
            raise ValueError("External artifact checksum mismatch")
    elif "type" in value:
        if set(value) != {"type"} or value["type"] not in (
            "structure",
            "structures",
            "force_constants",
            "data",
            "collection",
            "candidate",
            "candidate_records",
            "number",
            "boolean",
        ):
            raise ValueError("Invalid workflow input declaration")
    return value


def normalize(payload, base_dir=None, *, seen_files=(), depth=0):
    """Resolve configuration, paths, ports and dependency graph without inference."""
    if depth > 16:
        raise ValueError("Workflow nesting exceeds 16 levels")
    if not isinstance(payload, dict) or payload.get("workflow_version") != "1.0":
        raise ValueError('workflow_version must be "1.0"')
    _finite_configuration(payload)
    allowed = {
        "workflow_version",
        "overwrite_results",
        "overwrite",
        "workflow_name",
        "output_directory",
        "max_workers",
        "cpu_budget",
        "failure_policy",
        "defaults",
        "inputs",
        "nodes",
        "outputs",
    }
    if set(payload) - allowed:
        raise ValueError(f"Unknown workflow fields: {set(payload) - allowed}")
    base = Path(base_dir or Path.cwd()).resolve()
    result = deepcopy(payload)
    result["base_directory"] = str(base)
    result["max_workers"] = _positive(payload.get("max_workers", 1), "max_workers")
    result["cpu_budget"] = _positive(
        payload.get("cpu_budget", result["max_workers"]), "cpu_budget"
    )
    from canvas.core.execution import available_cpus

    available = available_cpus()
    if result["cpu_budget"] > available:
        raise ValueError(
            f"Workflow cpu_budget requests {result['cpu_budget']} CPUs, "
            f"but only {available} are available"
        )
    result["failure_policy"] = payload.get("failure_policy", "continue_independent")
    if result["failure_policy"] not in ("continue_independent", "stop"):
        raise ValueError("failure_policy must be continue_independent or stop")
    from canvas.io.config_paths import overwrite_enabled

    overwrite_enabled(payload)
    result.pop("overwrite_results", None)
    result.pop("overwrite", None)
    result["output_directory"] = str(
        (base / payload.get("output_directory", "workflow_output")).resolve()
    )
    inputs = payload.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("Workflow inputs must be an object")
    result["inputs"] = {key: _input(value, base) for key, value in inputs.items()}
    if any(not NAME.fullmatch(key) for key in result["inputs"]):
        raise ValueError("Invalid workflow input name")
    if any(reference(value) for value in result["inputs"].values()):
        raise ValueError("Top-level inputs must be files, artifacts or declarations")
    defaults = payload.get("defaults", {})
    if not isinstance(defaults, dict) or set(defaults) - {
        "potential",
        "plot",
        "resources",
        "task_parameters",
    }:
        raise ValueError("Unknown workflow defaults")
    from canvas.io.json_config import task_specs
    from canvas.io.plot_config import PLOT_SPECS

    defaults = deepcopy(defaults)
    defaults["potential"] = _absolute_paths(
        defaults.get("potential", {}), POTENTIAL_SPECS, base
    )
    defaults["plot"] = _absolute_paths(defaults.get("plot", {}), PLOT_SPECS, base)
    defaults["task_parameters"] = {
        canonical_task(task): _absolute_paths(values, task_specs(task), base)
        for task, values in defaults.get("task_parameters", {}).items()
    }
    result["defaults"] = defaults
    nodes = payload.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("Workflow requires a nonempty nodes list")
    result["nodes"] = []
    ids = set()
    node_allowed = {
        "id",
        "node_type",
        "task_type",
        "operation_type",
        "parameters",
        "potential",
        "plot",
        "system",
        "resources",
        "inputs",
        "depends_on",
        "velocity_policy",
        "require_convergence",
        "workflow",
        "workflow_file",
        "item_input",
        "on_item_failure",
        "min_successful_items",
        "candidate_output",
        "when",
    }
    for raw in nodes:
        if not isinstance(raw, dict) or set(raw) - node_allowed:
            raise ValueError("Invalid workflow node fields")
        node = deepcopy(raw)
        name = node.get("id", "")
        if not NAME.fullmatch(name) or name == "inputs" or name in ids:
            raise ValueError(f"Invalid or duplicate node ID: {name}")
        ids.add(name)
        kind = node.setdefault("node_type", "calculation")
        if kind not in ("calculation", "transform", "workflow", "map"):
            raise ValueError(f"Unknown node_type: {kind}")
        common_fields = {
            "id",
            "node_type",
            "inputs",
            "resources",
            "depends_on",
            "velocity_policy",
            "when",
        }
        specific_fields = {
            "calculation": {
                "task_type",
                "parameters",
                "potential",
                "plot",
                "system",
                "require_convergence",
            },
            "transform": {"operation_type", "parameters"},
            "workflow": {"workflow", "workflow_file"},
            "map": {
                "workflow",
                "workflow_file",
                "item_input",
                "on_item_failure",
                "min_successful_items",
                "candidate_output",
            },
        }
        if set(raw) - common_fields - specific_fields[kind]:
            raise ValueError(f"{name}: fields do not apply to node_type={kind}")
        node["inputs"] = {
            key: _input(value, base) for key, value in node.get("inputs", {}).items()
        }
        node["resources"] = {
            **defaults.get("resources", {}),
            **node.get("resources", {}),
        }
        if set(node["resources"]) - {"cpu_cores"}:
            raise ValueError("Unknown node resources; supported: cpu_cores")
        cores = _positive(node["resources"].get("cpu_cores", 1), "cpu_cores")
        if cores > result["cpu_budget"]:
            raise ValueError(f"{name}: requested cores exceed workflow cpu_budget")
        node["resources"]["cpu_cores"] = cores
        node["velocity_policy"] = node.get(
            "velocity_policy", "clear" if kind == "calculation" else "preserve"
        )
        if node["velocity_policy"] not in ("clear", "preserve", "initialize"):
            raise ValueError("velocity_policy must be clear, preserve or initialize")
        if type(node.get("require_convergence", True)) is not bool:
            raise ValueError("require_convergence must be boolean")
        dependencies = node.get("depends_on", [])
        if not isinstance(dependencies, list) or any(
            not isinstance(d, str) for d in dependencies
        ):
            raise ValueError("depends_on must be a list of node IDs")
        node["depends_on"] = list(dict.fromkeys(dependencies))
        if kind == "calculation":
            node["task_type"] = canonical_task(node["task_type"])
            task = node["task_type"]
            inherited = defaults.get("potential", {})
            local = node.get("potential", {})
            if ("potential_type" in local and local["potential_type"]
                    != inherited.get("potential_type", "mace")):
                inherited = {}
            node["potential"] = {**inherited, **local}
            node["plot"] = {**defaults.get("plot", {}), **node.get("plot", {})}
            node["parameters"] = {
                **defaults.get("task_parameters", {}).get(task, {}),
                **node.get("parameters", {}),
            }
            params = prepare_parameters(node, base)
            if node["velocity_policy"] == "initialize" and (
                task != "md" or params.get("temperature_k", 300.0) <= 0
            ):
                raise ValueError(
                    "initialize velocity policy requires MD at positive temperature"
                )
            from canvas.core.task_policy import _requires_no_potential

            external_fc = (
                task == "unfolding" and "force_constants" in node["inputs"]
            ) or _requires_no_potential(task, params)
            if task != "train" and not external_fc:
                if params.get("potential_type", "mace") in {
                    "mace", "mace_field", "eam", "sw", "tersoff", "meam", *INFERENCE_TYPES
                }:
                    model = params.get("potential_file")
                    if not model or not Path(model).is_file():
                        raise FileNotFoundError(
                            f"{name}: missing explicitly selected potential file: "
                            f"{model}"
                        )
                    if params.get("potential_type") == "meam":
                        library = params.get("library_file")
                        if not library or not Path(library).is_file():
                            raise FileNotFoundError(
                                f"{name}: missing MEAM library_file: {library}"
                            )
                elif params.get("potential_type") == "vasp":
                    from canvas.potentials.dft.vasp import VASPPotential, VASP_TASKS

                    if task not in VASP_TASKS:
                        raise ValueError(f"Unsupported VASP workflow task: {task}")
                    provider = VASPPotential(**params)
                    if provider.workers * provider.ranks > cores:
                        raise ValueError(f"{name}: VASP exceeds node CPU allocation")
                elif params.get("potential_type") != "lj":
                    raise ValueError(f"Unsupported workflow potential: {params['potential_type']}")
            elif task == "train":
                if not Path(params["train_file"]).is_file():
                    raise FileNotFoundError(params["train_file"])
            ports = input_ports(task)
            required = ports if task != "crystor" else set()
            node["output_types"] = output_ports(task)
            node["input_types"] = {key: "structure" for key in ports}
            if task == "unfolding":
                required = (
                    {"force_constants"}
                    if "force_constants" in node["inputs"]
                    else {"structure"}
                )
                node["input_types"]["force_constants"] = "force_constants"
                if (
                    "reference_primitive" in node["inputs"]
                    and "force_constants" not in node["inputs"]
                ):
                    raise ValueError(
                        "reference_primitive requires explicit force_constants"
                    )
        elif kind == "transform":
            if node["velocity_policy"] == "initialize":
                raise ValueError("Structure edits cannot initialize thermal velocities")
            operation = node.get("operation_type")
            node.setdefault("parameters", {})
            validate_transform(operation, node["parameters"])
            collection = operation == "select_candidates"
            filtering = operation == "filter_candidates"
            profile = operation == "materials_profile"
            collecting = operation == "collect_structures"
            ports = (
                set(node["inputs"])
                if collecting or profile or operation == "analyze"
                else {"candidates"} if collection or filtering else {"structure"}
            )
            if collecting and not ports:
                raise ValueError("collect_structures requires named structure inputs")
            required = ports
            node["input_types"] = {
                key: (
                    "candidate_records"
                    if filtering
                    else "structures" if collection else "structure"
                )
                for key in ports
            }
            node["output_types"] = (
                {"structures": "structures"}
                if collection or collecting
                else {"structure": "structure", "atom_mapping": "data"}
            )
            if operation == "analyze":
                from canvas.analysis_tools import analyze

                options = node["parameters"]
                inline = options.get("payload", {})
                if ports & inline.keys():
                    raise ValueError("Duplicate analysis inputs")
                analyze(options["tool"], {**inline, **dict.fromkeys(ports)}, check=True)
                node["input_types"] = dict.fromkeys(ports, "data")
                node["output_types"] = {"result": "data"}
            if profile:
                from canvas.workflow.properties import KINDS

                if "structure" not in ports or ports - KINDS - {"structure"}:
                    raise ValueError("Specify structure and named property ports")
                node["input_types"] = {
                    key: "structure" if key == "structure" else "data" for key in ports
                }
                node["output_types"] = {"profile": "data"}
            if filtering:
                node["output_types"] = {
                    "structures": "structures",
                    "records": "candidate_records",
                    "selected_records": "candidate_records",
                    "selected_count": "number",
                }

        else:
            if node["velocity_policy"] == "initialize":
                raise ValueError("Choose velocity initialization on a concrete MD node")
            if ("workflow" in node) == ("workflow_file" in node):
                raise ValueError(
                    f"{name}: provide workflow or workflow_file, exclusively"
                )
            child_base = base
            child = node.get("workflow")
            if "workflow_file" in node:
                filename = (base / node["workflow_file"]).resolve()
                if str(filename) in seen_files:
                    raise ValueError("Recursive workflow file inclusion")
                child = read_json(filename)
                child_base = filename.parent
                child_seen = (*seen_files, str(filename))
            else:
                child_seen = seen_files
            # A composite reserves a bounded allocation for its child scheduler.
            child = deepcopy(child)
            child.setdefault("defaults", {})
            for key in ("potential", "plot", "task_parameters"):
                inherited = defaults.get(key, {})
                local = child["defaults"].get(key, {})
                if (key == "potential" and "potential_type" in local
                        and local["potential_type"] != inherited.get("potential_type")):
                    inherited = {}
                child["defaults"][key] = {**inherited, **local}
            child["max_workers"] = min(child.get("max_workers", cores), cores)
            child["cpu_budget"] = cores
            node["workflow"] = normalize(
                child, child_base, seen_files=child_seen, depth=depth + 1
            )
            if "workflow_file" in node:
                result.setdefault("source_files", []).append(str(filename))
                node.pop("workflow_file")
            child_inputs = node["workflow"]["input_types"]
            declared_inputs = {
                key
                for key, value in node["workflow"]["inputs"].items()
                if isinstance(value, dict) and set(value) == {"type"}
            }
            if kind == "map":
                policy = node.setdefault("on_item_failure", "stop")
                if policy not in ("stop", "continue"):
                    raise ValueError("on_item_failure must be stop or continue")
                minimum = node.setdefault(
                    "min_successful_items", 1 if policy == "continue" else 0
                )
                if type(minimum) is not int or minimum < 0:
                    raise ValueError(
                        "min_successful_items must be a nonnegative integer"
                    )
                candidate_port = node.get("candidate_output")
                if (
                    candidate_port is not None
                    and node["workflow"]["output_types"].get(candidate_port)
                    != "candidate"
                ):
                    raise ValueError(
                        "candidate_output must name a child candidate output"
                    )
                if set(node["workflow"]["output_types"]) & {"records", "statistics"}:
                    raise ValueError(
                        "Map public output names records/statistics are reserved"
                    )
                item = node.get("item_input", "structure")
                if item not in child_inputs or child_inputs[item] != "structure":
                    raise ValueError("map item_input must name a structure input")
                node["item_input"] = item
                ports = (set(child_inputs) - {item}) | {"items"}
                required = (declared_inputs - {item}) | {"items"}
                node["input_types"] = {
                    k: v for k, v in child_inputs.items() if k != item
                }
                node["input_types"]["items"] = "structures"
                node["output_types"] = {
                    key: "structures" if val == "structure" else "collection"
                    for key, val in node["workflow"]["output_types"].items()
                }
                node["output_types"].update(
                    records="candidate_records", statistics="data"
                )
            else:
                ports = set(child_inputs)
                required = declared_inputs
                node["input_types"] = child_inputs
                node["output_types"] = node["workflow"]["output_types"]
        if set(node["inputs"]) - ports or required - set(node["inputs"]):
            raise ValueError(
                f"{name}: inputs must match {sorted(ports)}; "
                f"required {sorted(required)}"
            )
        result["nodes"].append(node)
    result["input_types"] = {
        key: value_type(value) for key, value in result["inputs"].items()
    }
    registry = {node["id"]: node for node in result["nodes"]}

    def resolve_type(value):
        ref = reference(value)
        if not ref:
            return value_type(value)
        source, port = ref
        types = (
            result["input_types"]
            if source == "inputs"
            else registry.get(source, {}).get("output_types", {})
        )
        if port not in types:
            raise ValueError(f"Unknown workflow output reference: {value}")
        return types[port]

    for node in result["nodes"]:
        for key, value in node["inputs"].items():
            if resolve_type(value) != node["input_types"][key]:
                raise ValueError(f'{node["id"]}.{key}: incompatible input type')
            ref = reference(value)
            if ref and ref[0] != "inputs" and ref[0] not in node["depends_on"]:
                node["depends_on"].append(ref[0])
        if "when" in node:
            from canvas.workflow.predicates import validate_condition

            validate_condition(node["when"])
            ref = reference(node["when"]["ref"])
            if ref is None:
                raise ValueError("when.ref must be a named output reference")
            resolve_type(node["when"]["ref"])
            if ref[0] != "inputs" and ref[0] not in node["depends_on"]:
                node["depends_on"].append(ref[0])
        if set(node["depends_on"]) - ids or node["id"] in node["depends_on"]:
            raise ValueError(f'{node["id"]}: unknown or self dependency')
    from canvas.workflow.graph import topological_order

    result["order"] = topological_order(result["nodes"])
    outputs = payload.get("outputs", {})
    if not isinstance(outputs, dict) or any(not NAME.fullmatch(key) for key in outputs):
        raise ValueError("Workflow outputs must have valid names")
    if any(reference(value) is None for value in outputs.values()):
        raise ValueError("Public outputs must reference named node or workflow inputs")
    result["outputs"] = outputs
    result["output_types"] = {
        key: resolve_type(value) for key, value in outputs.items()
    }
    return result
