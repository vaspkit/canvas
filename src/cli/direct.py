"""Build direct CLI, Python and standalone INI requests from operation schemas."""

import argparse
from collections import Counter
from configparser import ConfigParser, Error
import json
import math
import re

from canvas.cli.discovery import describe_operation, operations
from canvas.io.json_config import calculation_sections, _lookup
from canvas.workflow.schema import strict_json_loads


def _layout(name):
    """Return fixed selectors and (section, key) metadata without injecting defaults."""
    tasks = [item.strip() for item in name.split(",")]
    catalog = operations()
    if all(catalog.get(task, {}).get("family") == "calculation" for task in tasks):
        if len(tasks) != len(set(tasks)):
            raise ValueError("Repeated calculation task")
        if len(tasks) > 1 and "train" in tasks:
            raise ValueError("Training must be a standalone calculation")
        sections = calculation_sections(tasks)
        fields = {
            (section, spec.name): (spec.type.__name__, spec.description)
            for section, specs in sections.items()
            for spec in specs
            if spec.name != "task_type"
        }
        selector = tasks[0] if len(tasks) == 1 else tasks
        return {"schema_version": "1.0", "system": {"task_type": selector}}, fields

    entry = describe_operation(name)
    if not entry["standalone"]:
        raise ValueError(
            f"{name} must be embedded in workflow.nodes. Start with "
            "canvas --template workflow --output workflow.json and use "
            f"operation_type={name.removeprefix('workflow.')} in a transform node."
        )

    sections = entry.get("sections", {})
    fields = {
        (section, key): (spec.get("type"), spec.get("description"))
        for section, specs in sections.items()
        for key, spec in specs.items()
    }
    fixed = {section: {} for section in sections}
    for key, value in entry["template"].items():
        if (
            key.endswith("_version")
            or key in ("command", "operation")
            or (key == "analysis" and entry["family"] == "md_analysis")
        ):
            fixed[key] = value
        elif key not in sections:
            fields["", key] = (type(value).__name__, "")
    return fixed, fields


def _options(fields):
    """Expose unambiguous short names and always support qualified names."""
    counts = Counter(key for _, key in fields)
    reserved = {
        "help",
        "validate_only",
        "resume",
        "result_file",
        "result_format",
        "result_data",
        "task",
    }
    # Register aliases from the same specifications used for JSON and INI.
    # A canonical key always wins within a section.
    catalog = operations()
    tasks = [section for section in dict.fromkeys(s for s, _ in fields)
             if catalog.get(section, {}).get("family") == "calculation"]
    aliases = {}
    if tasks or ("system", "input_structure") in fields:
        for section, specs in calculation_sections(tasks).items():
            registry = _lookup(specs)
            for name, spec in registry.items():
                if name != spec.name and (section, spec.name) in fields:
                    aliases.setdefault((section, spec.name), []).append(name)
    alias_counts = Counter(key for names in aliases.values() for key in names)
    for (section, key), meta in fields.items():
        names = [f"{section}.{key}"] if section else []
        if (not section or (counts[key] == 1 and key not in reserved)
                or (section, key) == ("system", "lattice_dim")):
            names.append(key)
        for alias in aliases.get((section, key), ()):
            names.append(f"{section}.{alias}")
            if not counts[alias] and alias_counts[alias] == 1 and alias not in reserved:
                names.append(alias)
        yield (section, key), names, meta


def _value(text, kind):
    """Preserve strings and parse compound values as strict JSON."""
    if text == "null":
        return None
    if text.startswith('"'):
        return strict_json_loads(text)
    if kind in ("str", "Path", "NoneType"):
        return text
    if kind == "bool":
        token = text.lower().strip(".")
        if token in ("true", "false", "yes", "no", "on", "off", "t", "f", "1", "0"):
            return token in ("true", "yes", "on", "t", "1")
        raise ValueError("expected true or false")
    if kind == "float" and re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text
    ):
        number = float(text)
        if not math.isfinite(number):
            raise ValueError("expected a finite number")
        return number
    if kind in (None, "object") and not text.startswith(("[", "{")):
        try:
            return strict_json_loads(text)
        except json.JSONDecodeError:
            return text
    return strict_json_loads(text)


def _fill(document, fields, values):
    """Map explicit values to their owning section without overwrites."""
    for (section, key), raw in values.items():
        target = document.setdefault(section, {}) if section else document
        try:
            target[key] = _value(raw, fields[section, key][0])
        except ValueError as exc:
            raise ValueError(f"{section or 'request'}.{key}: {exc}") from exc
    return document


def parse_direct(tokens):
    """Parse the additive 'canvas --task NAME' syntax."""
    first, sep, name = tokens[0].partition("=")
    if not sep:
        if len(tokens) < 2:
            raise ValueError("--task requires an operation name")
        name = tokens[1]
    document, fields = _layout(name)
    parser = argparse.ArgumentParser(
        prog=f"canvas {first} {name}",
        allow_abbrev=False,
        description="Use JSON arrays and objects for compound parameters.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--result-file")
    parser.add_argument("--result-format", choices=("text", "json"))
    parser.add_argument("--result-data", choices=("summary", "full"))
    parser.set_defaults(json=False)
    parser.add_argument("--overwrite-results", "--overwrite",
                        action=argparse.BooleanOptionalAction, default=None)
    destinations = {}
    for index, (path, names, (kind, description)) in enumerate(_options(fields)):
        dest = f"field_{index}"
        if path == ("system", "overwrite_results"):
            continue
        destinations[dest] = path
        flags = ["--" + key.replace("_", "-") for key in names]
        parser.add_argument(
            *flags,
            dest=dest,
            action="append",
            metavar=kind or "VALUE",
            help=(description or "").replace("%", "%%"),
        )
    normalized = []
    seen = set()
    for token in tokens[1 if sep else 2 :]:
        if token.startswith("--"):
            option, equals, raw = token.partition("=")
            option = option.replace("_", "-")
            if option in seen:
                raise ValueError(f"Repeated option: {option}")
            seen.add(option)
            token = option + equals + raw
        normalized.append(token)
    args = parser.parse_args(normalized)
    supplied = {}
    for dest, path in destinations.items():
        values = getattr(args, dest)
        if values is not None:
            if len(values) != 1:
                raise ValueError(f"Repeated parameter: {path[1]}")
            supplied[path] = values[0]
    # Automatic vacuum detection belongs to the legacy mechanical task.
    dim = ("system", "lattice_dim")
    if name in {"soec", "toec", "tensile"} and supplied.get(dim, "").lower() == "auto":
        if (name, "lattice_dim") in supplied:
            raise ValueError("Repeated parameter: lattice_dim")
        supplied[name, "lattice_dim"] = supplied.pop(dim)
    return args, _fill(document, fields, supplied)


def render_ini(name, document):
    """Serialize a special operation using an explicit request section."""
    lines = ["[request]", f"name = {name}"]
    sections = describe_operation(name).get("sections", {})
    for key, value in document.items():
        if (
            key in sections
            or key.endswith("_version")
            or key in ("command", "operation")
        ):
            continue
        if key == "analysis" and name.startswith("md."):
            continue
        lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    for section in sections:
        lines.extend(("", f"[{section}]"))
        for key, value in document.get(section, {}).items():
            lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines)


def read_operation(path):
    """Recognize only opt-in [request] decks. Keep native INI parsing intact."""
    text = path.read_text(encoding="utf-8-sig")
    first = next(
        (
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", ";", "!"))
        ),
        "",
    )
    if first != "[request]":
        return None
    config = ConfigParser(interpolation=None, delimiters=("=",))
    try:
        config.read_string(text)
    except Error as exc:
        raise ValueError(str(exc)) from exc
    if config.defaults():
        raise ValueError("Explicit request decks cannot inherit DEFAULT values")
    name = config["request"].pop("name", "")
    document, fields = _layout(name)
    if "schema_version" in document:
        raise ValueError("Use [system] task_type for native calculation decks.")
    values = {}
    for group in config.sections():
        section = "" if group == "request" else group
        if section and not any(s == section for s, _ in fields):
            raise ValueError(f"Unknown section [{group}]")
        for key, value in config[group].items():
            if (section, key) not in fields:
                raise ValueError(f"Unknown parameter: {group}.{key}")
            values[section, key] = value
    return _fill(document, fields, values)
