"""Inspect a validated request without initializing a scientific engine."""

from dataclasses import asdict, is_dataclass
from pathlib import Path

from canvas.io.json_config import calculation_sections, parse_json_config


def _plain(value):
    """Project native paths and numeric arrays into finite JSON values."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    from canvas.md.analysis import _to_json

    return _to_json(value)


def task_settings(name, resolved):
    """Expose only fields emitted by the resolver and declared in its schema."""
    from canvas.io.json_config import task_specs

    fields = resolved if isinstance(resolved, dict) else vars(resolved)
    return {
        spec.name: _plain(fields[spec.name])
        for spec in task_specs(name) if spec.name in fields
    }


def _compact(document, base, params):
    """Omit fields only when native parsing preserves the full engine input.

    A value equal to the template default can still select a different branch
    from an omitted value. Keep such explicit switches, even if redundant for
    one specific structure. Never invoke an engine to minimize a request.
    """
    from copy import deepcopy

    result = deepcopy(document)
    specs = calculation_sections(params["task_type"])
    for section, values in list(result.items()):
        if not isinstance(values, dict):
            continue
        defaults = {s.name: s.default for s in specs[section]}
        for key in list(values):
            if values[key] is not None and values[key] != defaults.get(key):
                continue
            if key == "task_type":
                continue
            value = values.pop(key)
            try:
                trial = parse_json_config(result, base_dir=base, validate=False)
                identical = dict(trial) == dict(params)
            except (TypeError, ValueError, KeyError, OSError):
                identical = False
            if not identical:
                values[key] = value
        if not values:
            del result[section]
    return result


def calculation_report(document, params, explicit, base, tasks, uses_model, source):
    """Separate submitted controls, branch exclusions and resolved settings."""
    sections = calculation_sections(params["task_type"])
    common = {}
    inactive = {}
    for group in ("system", "potential", "execution", "plot"):
        fields = {}
        for spec in sections[group]:
            key = spec.name
            if group == "system" and key == "lattice_dim":
                if "pbc_dimension" in params:
                    fields[key] = f"{params['pbc_dimension']}D"
                continue
            if key not in params:
                continue
            if group == "potential":
                kind = params.get("potential_type", "lj")
                if not uses_model and params["task_type"] != ["train"]:
                    inactive[key] = "The selected tasks do not use a force backend."
                    continue
                if key.startswith(("lj_", "gpw_", "vasp_")) and not key.startswith(
                    f"{kind}_"
                ):
                    inactive[key] = f"Different backend selected ({kind})."
                    continue
            fields[key] = _plain(params[key])
        if fields:
            common[group] = fields
    if uses_model:
        common.setdefault("potential", {}).setdefault("potential_type", "lj")
    if document is None:
        # A legacy INI may use a flat alias or carry defaults that differ
        # from JSON. Never re-emit that input as an unverified JSON deck.
        minimal = "\n".join(
            line for line in Path(source).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ) + "\n"
        known = {key.lower() for specs in sections.values() for spec in specs
                 for key in (spec.name, *spec.aliases)}
        for key in explicit.keys() - known - {"pbc_dimension"}:
            inactive[key] = "Unregistered INI key. Check canvas --describe for aliases."
    else:
        minimal = _compact(document, base, params)
    return dict(
        common=common, tasks=tasks, inactive=inactive,
        minimal_request=minimal, sources=getattr(params, "sources", {}),
        format="ini" if document is None else "json",
        scope="Resolved preflight controls only. No solver or convergence check.",
    )
