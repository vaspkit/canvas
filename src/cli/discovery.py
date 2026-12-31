"""Shared operation catalog, parameter descriptions, and request templates."""

import inspect
import json

from canvas.io.json_config import allows_null, calculation_sections
from canvas.io.template import TemplateEmitter, discover_available_tasks


def operations():
    """Discover public operations from their owning registries."""
    from canvas.active_learning.request import commands
    from canvas.md.__main__ import ANALYSIS_CHOICES
    from canvas.workflow.transforms import OPERATIONS

    groups = {
        "calculation": discover_available_tasks(),
        "md_analysis": {
            f"md.{name}": f"Offline MD analysis: {name.replace('_', ' ')}"
            for name in ANALYSIS_CHOICES
        },
        "active_learning": {
            f"active_learning.{name}": description
            for name, description in commands().items()
        },
        "workflow": {
            "workflow": "Run a dependency graph of calculation and transform nodes.",
            "workflow.status": "Inspect node and candidate progress.",
            "workflow.summary": "Read the workflow result summary.",
        },
        "workflow_node": {
            f"workflow.{name}": f"Workflow transform: {name.replace('_', ' ')}"
            for name in sorted(OPERATIONS)
        },
        "postprocessing": {
            "analyze": "Evaluate registered scientific analyses on inline data.",
            "md.concat": "Concatenate sequential ExtXYZ trajectory segments.",
            "replot": "Render a figure from saved scientific data.",
        },
    }
    return {
        name: {
            "operation": name,
            "family": family,
            "description": description,
            "standalone": family != "workflow_node",
            "formats": ["json", "ini"] if family != "workflow_node" else ["json"],
        }
        for family, entries in groups.items()
        for name, description in entries.items()
    }


def parameter(spec, default):
    """Project existing parameter metadata without interpreting its prose."""
    return {
        "type": spec.type.__name__,
        "default": default,
        "choices": spec.choices,
        "aliases": list(spec.aliases),
        "nullable": allows_null(spec),
        "path": spec.is_path,
        "description": spec.description,
    }


def _md_parameters(name):
    from canvas.md.analysis import TrajectoryAnalyzer
    from canvas.md.trajectory import read_pcdat
    from canvas.md.transport_convergence import pool_transport, scan_transport

    if name == "pcdat":
        function = read_pcdat
    elif name in {"transport_pool", "transport_convergence"}:
        function = pool_transport if name == "transport_pool" else scan_transport
    else:
        function = getattr(TrajectoryAnalyzer, f"calculate_{name}")
    signature = inspect.signature(function)
    parameters = {}
    for index, field in enumerate(signature.parameters.values()):
        if field.name == "self" or (name in {"transport_pool", "transport_convergence"} and index == 0):
            continue
        required = field.default is inspect.Parameter.empty
        default = None if required else field.default
        path = field.name in {"filename", "msd_file", "output"}
        parameters[field.name] = {
            "type": "str" if path else (
                type(default).__name__ if default is not None else None
            ),
            "default": default,
            "required": required,
            "path": path,
        }
    if name == "arrhenius":
        parameters["filename"] = {
            "type": "str", "default": None, "required": False, "path": True,
            "description": "Two-column temperature and diffusion table.",
        }
    if name == "trajectory_quality":
        parameters["timestep_fs"] = {
            "type": "float", "default": None, "required": False, "path": False,
            "description": "Time step in femtoseconds for standalone logs.",
        }
    return parameters, inspect.getdoc(function)


def _node_template(name):
    from canvas.workflow.transforms import PARAMETERS

    values = {
        "make_supercell": {"supercell_matrix": [2, 2, 2]},
        "remove_atoms": {"select_atoms": "1"},
        "replace_species": {"select_atoms": "1", "element": "Ar"},
        "apply_strain": {"strain_tensor": [[0.01, 0, 0], [0, 0, 0], [0, 0, 0]]},
        "set_constraints": {"select_atoms": "1", "free_axes": "xy"},
        "translate": {"translation": [0.1, 0.0, 0.0]},
        "select_candidates": {"count": 1},
        "filter_candidates": {},
        "collect_structures": {},
        "materials_profile": {},
    }
    port = "candidates" if name.endswith("_candidates") else "structure"
    inputs = {port: f"@inputs.{port}"}
    if name == "analyze":
        from canvas.analysis_tools import template

        request = template()
        values[name] = {k: request[k] for k in ("tool", "payload")}
        inputs = {}
    if name == "collect_structures":
        inputs = {"first": "@inputs.structure"}
    return {
        "id": name, "node_type": "transform", "operation_type": name,
        "inputs": inputs, "parameters": values[name],
    }, sorted(PARAMETERS.get(name, ()))


def describe_operation(name):
    """Return the contract and template for one canonical operation."""
    entry = operations().get(name)
    if entry is None:
        raise ValueError(f"Unknown operation {name!r}; see canvas --list-tasks.")
    entry = {"description_version": 1, **entry}
    entry["path_base"] = "Request directory, or the MCP workdir for inline JSON."
    family = entry["family"]
    short_name = name.rsplit(".", 1)[-1]
    if family == "calculation":
        document = json.loads(TemplateEmitter(name).render_json())
        groups = calculation_sections([name])
        entry["sections"] = {
            section: {
                spec.name: parameter(
                    spec, document.get(section, {}).get(spec.name, spec.default)
                )
                for spec in specs
            }
            for section, specs in groups.items()
        }
    elif family == "md_analysis":
        from canvas.core.parameters import EXECUTION_SPECS
        from canvas.md.request import TRAJECTORY_SPECS, template

        document = template(short_name)
        fields, entry["method_help"] = _md_parameters(short_name)
        entry["sections"] = {
            "analysis_params": fields,
            "trajectory_options": {
                spec.name: {**parameter(spec, spec.default), "nullable": False}
                for spec in TRAJECTORY_SPECS
            },
        }
        if "execution" in document:
            entry["sections"]["execution"] = {
                spec.name: parameter(spec, spec.default) for spec in EXECUTION_SPECS
            }
        document["analysis_params"] = {
            key: field["default"] for key, field in fields.items()
            if field["required"]
        }
        if short_name in {"pcdat", "trajectory_quality"}:
            document["trajectories"] = []
            document["analysis_params"]["filename"] = (
                "PCDAT" if short_name == "pcdat" else "OSZICAR"
            )
            if short_name == "trajectory_quality":
                document["analysis_params"]["timestep_fs"] = 1.0
        if short_name == "transport_pool":
            document["trajectories"].append("replica-2.extxyz")
    elif family == "active_learning":
        from canvas.active_learning.request import describe, template

        document = template(short_name)
        entry["sections"] = {"parameters": describe(short_name)}
    elif family == "workflow_node":
        document, fields = _node_template(short_name)
        entry["node_parameters"] = fields
    elif name == "workflow":
        from canvas.workflow.template import template

        document = template()
    elif family == "workflow":
        document = {"workflow_inspection_version": 1, "operation": short_name,
                    "run": "workflow_output"}
    elif name == "analyze":
        from canvas.analysis_tools import template, tools

        document = template()
        entry["tools"] = {
            key: str(inspect.signature(fn)) for key, fn in tools().items()
        }
    elif name == "md.concat":
        document = {"md_concat_version": 1,
                    "trajectories": ["segment-1.extxyz", "segment-2.extxyz"],
                    "output": "merged.extxyz"}
    else:
        from canvas.io.replot import template

        document = template()
    entry["template"] = document
    entry["result_data"] = (["summary", "full"] if family == "calculation"
                            else ["summary"])
    return entry


_JSON_TYPES = {
    "str": "string", "float": "number", "int": "integer", "bool": "boolean",
    "list": "array", "tuple": "array", "dict": "object",
}


def _field_schema(value, metadata=None):
    metadata = metadata or {}
    kind = _JSON_TYPES.get(metadata.get("type"))
    if kind is None and value is not None:
        kind = _JSON_TYPES.get(type(value).__name__)
    result = {}
    nullable = metadata.get("nullable", value is None)
    if kind:
        result["type"] = [kind, "null"] if nullable else kind
    if metadata.get("choices"):
        result.pop("type", None)
        result["enum"] = list(metadata["choices"]) + ([None] if nullable else [])
    if metadata.get("description"):
        result["description"] = metadata["description"]
    if metadata.get("path"):
        result["x-path"] = True
    if "schema" in metadata:
        result.update(metadata["schema"])
    return result


def request_schema(name):
    """Build a JSON Schema for the operation's versioned document."""
    entry = describe_operation(name)
    document = entry["template"]
    sections = entry.get("sections", {})
    selectors = {"analysis", "command", "operation", "node_type", "operation_type"}
    properties = {}
    required = []
    for key, value in document.items():
        if key.endswith("_version") or key in selectors and value is not None:
            properties[key] = {"const": value}
            required.append(key)
        elif key in sections:
            fields = sections[key]
            properties[key] = {
                "type": "object",
                "properties": {
                    field: _field_schema(spec.get("default"), spec)
                    for field, spec in fields.items()
                },
                "additionalProperties": False,
            }
            required_fields = [
                field for field, spec in fields.items() if spec.get("required")
            ]
            if required_fields:
                properties[key]["required"] = required_fields
                required.append(key)
        else:
            properties[key] = _field_schema(value)
    # Optional common sections are accepted by the canonical parser even when
    # absent from an operation's minimal template. Document them without adding
    # defaults to the template or changing calculation/artist behavior.
    if entry["family"] == "calculation":
        for section, fields in sections.items():
            if section not in properties:
                properties[section] = {
                    "type": "object",
                    "properties": {
                        field: _field_schema(spec.get("default"), spec)
                        for field, spec in fields.items()
                    },
                    "additionalProperties": False,
                }
    if entry["family"] == "md_analysis":
        properties["trajectories"]["items"] = {"type": "string", "minLength": 1}
    if name == "md.arrhenius":
        parameters = properties["analysis_params"]
        parameters.pop("required", None)
        parameters["anyOf"] = [
            {"required": ["filename"], "properties": {"filename": {"type": "string"}}},
            {"required": ["temperatures_k", "diffusion_cm2_s"]},
        ]
    if name == "analyze":
        properties["tool"]["enum"] = sorted(entry["tools"])
        properties["payload"] = {"type": "object"}
        required.extend(["tool", "payload"])
    if name == "md.concat":
        properties["trajectories"].update(minItems=1, items={"type": "string"})
    if entry["family"] == "calculation":
        required.append("system")
        properties["system"]["required"] = ["task_type"]
        properties["system"]["properties"]["task_type"] = {"const": name}
    required.extend({
        "workflow": ["nodes"], "workflow.status": ["run"],
        "workflow.summary": ["run"], "md.concat": ["trajectories", "output"],
        "replot": ["plot_data"],
    }.get(name, []))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": name, "description": entry["description"],
        "type": "object", "properties": properties, "required": required,
        "additionalProperties": False,
    }


def render_template(name, format_name="json"):
    """Serialize the canonical request, or the native calculation INI deck."""
    if name == "materials_profile":
        from canvas.workflow.template import profile_template

        if format_name != "json":
            raise ValueError("A materials profile is a JSON workflow preset")
        return json.dumps(profile_template(), indent=2)
    entry = describe_operation(name)
    if format_name not in entry["formats"]:
        raise ValueError(f"{name} does not support {format_name} templates.")
    if format_name == "ini":
        if entry["family"] == "calculation":
            return TemplateEmitter(name).render_ini()
        from canvas.cli.direct import render_ini

        return render_ini(name, entry["template"])
    return json.dumps(entry["template"], ensure_ascii=False, indent=2, allow_nan=False)


def render_description(entry):
    """Render the machine-readable description as terminal help."""
    from textwrap import fill

    lines = [entry["operation"], entry["description"]]
    if entry.get("method_help"):
        lines.extend(("", entry["method_help"]))
    for section, fields in entry.get("sections", {}).items():
        lines.extend(("", f"[{section}]"))
        for field, spec in fields.items():
            details = [spec.get("type") or "see method"]
            if spec.get("required"):
                details.append("required")
            else:
                details.append(f"default={spec.get('default')!r}")
            if spec.get("choices"):
                details.append(f"choices={spec['choices']!r}")
            if spec.get("path"):
                details.append("path")
            lines.append(f"  {field} ({', '.join(details)})")
            if spec.get("description"):
                lines.append(fill(spec["description"], width=80,
                                  initial_indent="    ", subsequent_indent="    "))
    lines.extend(("", entry["path_base"], "", "Request template",
                  json.dumps(entry["template"], indent=2, ensure_ascii=False)))
    return "\n".join(lines)
