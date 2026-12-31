"""Strict JSON manifests shared by CANVAS task schemas and CLI entry points.

Only explicitly supplied algorithm parameters are forwarded to engines.
Schema resolvers validate values without replacing the input by a dictionary
of defaults. Relative paths are resolved using explicit ``ParamSpec.is_path``
metadata against the manifest directory; selection expressions stay unchanged.
"""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import replace
from pathlib import Path

from canvas.io.logger import resolve_output_logfile
from canvas.io.schema import EXECUTION_SPECS, POTENTIAL_SPECS, SYSTEM_SPECS, ParamSpec, periodic_dimension


__all__ = [
    'ConfigParameters', 'canonical_task', 'task_specs',
    'parse_json_config', 'read_json_config',
    'add_json_cli_options', 'handle_module_cli',
]


class ConfigParameters(dict):
    """Engine-compatible parameters retaining field sources for inspection."""

    def __init__(self, values, *, sources, source_path=None):
        super().__init__(values)
        self.sources = dict(sources)
        self.source_path = source_path


def canonical_task(task):
    """Resolve task names using aliases declared by each task schema."""
    from canvas.io.template import discover_available_tasks

    requested = str(task).strip().lower()
    tasks = discover_available_tasks()
    if requested in tasks:
        return requested
    for name in tasks:
        module = importlib.import_module(f'canvas.{name}.schema')
        if requested in getattr(module, 'TASK_ALIASES', ()):
            return name
    raise ValueError(f'Unknown task {task!r}; choose from {", ".join(tasks)}')


def task_specs(task):
    """Return local specs, including schemas needed by a composite workflow."""
    from canvas.io.template import TemplateEmitter

    name = canonical_task(task)
    module = importlib.import_module(f'canvas.{name}.schema')
    specs = getattr(module, 'JSON_SPECS', None)
    from .risk import SCREENED_SCANS, risk_specs

    fields = list(specs if specs is not None else TemplateEmitter._discover_specs(name))
    if name in SCREENED_SCANS:
        existing = {spec.name for spec in fields}
        fields.extend(s for s in risk_specs(name.upper()) if s.name not in existing)
    return fields


def calculation_sections(tasks):
    """Return the full input registry, including task-specific shared fields."""
    from canvas.io.plot_config import PLOT_SPECS

    system = list(SYSTEM_SPECS)
    potential = list(POTENTIAL_SPECS)
    if tasks in (['train'], ['crystor'], ['akmc']):
        # These tasks join the prefix to a separately resolved output
        # directory. An absolute prefix would discard that directory.
        system = [
            replace(spec, is_path=False) if spec.name == 'output_prefix' else spec
            for spec in system
        ]
    if tasks == ['train']:
        potential = [spec for spec in potential if spec.name != 'potential_file']
        potential.append(ParamSpec(
            'potential_path', 'none', str, section='POTENTIAL',
            category='Model Checkpoint', is_path=True,
            aliases=('potential_file', 'model_file', 'model_path'),
            description="Base checkpoint for fine-tuning (none trains from scratch).",
        ))
    return {
        'system': system, 'potential': potential, 'execution': EXECUTION_SPECS,
        'plot': PLOT_SPECS, **{task: task_specs(task) for task in tasks},
    }


def validate_legacy_scalars(task, values):
    """Check native INI scalars after its historical text coercion.

    Flat decks retain their resolver-specific list syntax, alias precedence
    and optional sentinels. Numeric and boolean scalars cannot silently fall
    back to a default on a malformed value.
    """
    sections = calculation_sections([task])
    registry = {}
    for specs in sections.values():
        registry.update(_lookup(specs))
    for key, value in values.items():
        spec = registry.get(key)
        if spec is None or value is None:
            continue
        location = f'{task}.{key}'
        if spec.type is bool:
            if isinstance(value, str):
                token = value.lower().strip('.')
                if token not in ('true', 'false', 'yes', 'no', 'on', 'off',
                                 't', 'f', '1', '0'):
                    raise ValueError(f'{location}: expected bool')
                value = token in ('true', 'yes', 'on', 't', '1')
            elif type(value) is int and value in (0, 1):
                value = bool(value)
            _typed_value(value, spec, location)
        elif spec.type in (int, float):
            if isinstance(value, bool):
                raise ValueError(f'{location}: expected {spec.type.__name__}')
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{location}: expected {spec.type.__name__}') from exc
            if not math.isfinite(number):
                raise ValueError(f'{location}: numbers must be finite')
            if spec.type is int and number.is_integer():
                number = int(number)
            _typed_value(number, spec, location)
    for name in ('system', 'potential'):
        for spec in sections[name]:
            if name == 'system' and spec.name == 'lattice_dim':
                continue  # Already normalized to pbc_dimension by read_input.
            value = values.get(spec.name)
            if spec.choices and value is not None and value not in spec.choices:
                raise ValueError(f'{name}.{spec.name}: choose from {spec.choices!r}')
    _validate_lj_fields(values)


def _validate_lj_fields(values):
    """Reject invalid explicit LJ scales independently of the selected model."""
    for key in ('lj_epsilon', 'lj_sigma', 'lj_cutoff'):
        if key in values and (values[key] is None or float(values[key]) <= 0):
            raise ValueError(f'potential.{key}: must be positive')


def validate_task_parameters(task, values):
    """Apply the same task resolver and resolved choices for every transport."""
    from canvas.core.execution import validate_execution_support

    validate_execution_support(values, task)
    schema = importlib.import_module(f'canvas.{task}.schema')
    resolver = getattr(schema, 'validate_json_params',
                       getattr(schema, f'resolve_{task}_params'))
    try:
        from .risk import SCREENED_SCANS

        clean = dict(values)
        if task in SCREENED_SCANS and any(k.startswith("risk_") for k in clean):
            from canvas.validation.screening import split_controls

            clean, _ = split_controls(clean)
        resolved = resolver(clean)
        for spec in task_specs(task):
            if not spec.choices:
                continue
            value = (resolved.get(spec.name) if isinstance(resolved, dict)
                     else getattr(resolved, spec.name, None))
            if value is not None and value not in spec.choices:
                raise ValueError(f'{spec.name}: choose from {spec.choices!r}')
    except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
        raise ValueError(f'{task}: {exc}') from exc
    return resolved


def _lookup(specs):
    """Prefer canonical names over historical aliases in a section registry."""
    names = {spec.name: spec for spec in specs}
    aliases = {}
    for spec in specs:
        for alias in spec.aliases:
            previous = aliases.get(alias.lower())
            if previous is not None and previous.name != spec.name:
                raise ValueError(f'Ambiguous schema alias: {alias!r}')
            aliases.setdefault(alias.lower(), spec)
    return {**aliases, **names}


def _finite_values(value, location):
    """Reject exponent overflows as well as non-standard JSON constants."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{location}: numbers must be finite')
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f'{location}: JSON keys must be strings')
            _finite_values(item, f'{location}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_values(item, f'{location}[{index}]')
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ValueError(f'{location}: expected a JSON-native value')


def allows_null(spec):
    """Use one optional-value rule for validation and schema publication."""
    return (spec.default in (None, '', 'none', 'null')
            or spec.section == 'PLOT' and spec.name == 'save_bbox')


def _typed_value(value, spec, location):
    """Check JSON types before legacy resolvers can coerce invalid values."""
    if value is None:
        if not allows_null(spec):
            raise ValueError(f'{location}: null is not allowed')
        return None
    kind = spec.type
    if spec.is_path:
        valid = isinstance(value, str)
    elif kind is float:
        valid = type(value) in (int, float)
    elif kind is int:
        valid = type(value) is int
    elif kind is bool:
        valid = type(value) is bool
    elif kind in (list, tuple):
        valid = isinstance(value, list)
    elif kind is Path:
        valid = isinstance(value, str)
    else:
        valid = isinstance(value, kind)
    if not valid:
        raise ValueError(f'{location}: expected {kind.__name__}')
    return value


def _section(values, specs, name, base, sources):
    """Canonicalize one section while detecting alias collisions."""
    if not isinstance(values, dict):
        raise ValueError(f'{name}: expected a JSON object')
    registry = _lookup(specs)
    result = {}
    for raw_key, value in values.items():
        key = raw_key.strip().lower()
        location = f'{name}.{raw_key}'
        if key not in registry:
            raise ValueError(f'{location}: unknown parameter')
        spec = registry[key]
        if spec.name in result:
            raise ValueError(f'{location}: repeats canonical key {spec.name!r}')
        if name == 'system' and spec.name == 'lattice_dim':
            count = periodic_dimension(value)
            if 'pbc_dimension' in result and result['pbc_dimension'] != count:
                raise ValueError(f'{location}: conflicting dimensions')
            result['pbc_dimension'] = count
            sources['system.pbc_dimension'] = location
            continue
        if spec.name == 'task_type':
            if not isinstance(value, (str, list)):
                raise ValueError(f'{location}: expected a task name or list')
        else:
            value = _typed_value(value, spec, location)
        if name in ('system', 'potential') and spec.choices:
            if value is not None and value not in spec.choices:
                raise ValueError(f'{location}: choose from {spec.choices!r}')
        if spec.section == 'PLOT' and spec.name != 'plot_config_file':
            from canvas.io.plot_config import cast_plot_value

            try:
                value = cast_plot_value(spec.name, value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{location}: {exc}') from exc
        if spec.is_path and value not in (None, '', 'none', 'None', 'null'):
            path = Path(value).expanduser()
            value = str((path if path.is_absolute() else base / path).resolve())
        if spec.name == "additional_heads":
            from canvas.train.schema import resolve_head_files

            value = resolve_head_files(value, base)
        result[spec.name] = value
        sources[f'{name}.{spec.name}'] = location
    # A null interval requests the same per-task default as an omitted key.
    if result.get("traj_interval") is None:
        result.pop("traj_interval", None)
    return result


def _merge(common, specific, location):
    """Reject ambiguous cross-section values rather than silently overwrite."""
    for key in common.keys() & specific.keys():
        if common[key] != specific[key]:
            raise ValueError(f'{location}.{key}: conflicts with a shared section')
    return {**common, **specific}


def parse_json_config(payload, *, base_dir=None, expected_task=None,
                      validate=True, source_path=None):
    """Parse an in-memory manifest without loading structures or potentials.

    A multi-task manifest supplies one section per task. Its parameters remain
    isolated until controller dispatch. ``validate=False`` skips physical and
    required-file checks in task resolvers, but retains strict JSON validation.
    """
    if not isinstance(payload, dict):
        raise ValueError('Manifest root must be a JSON object')
    _finite_values(payload, '$')
    version = payload.get('schema_version', '1.0')
    if version != '1.0':
        raise ValueError('schema_version: only "1.0" is supported')
    base = Path.cwd() if base_dir is None else Path(base_dir)
    base = base.expanduser().resolve()
    sources = {}
    system = _section(payload.get('system', {}), SYSTEM_SPECS,
                      'system', base, sources)
    declared = system.get('task_type', expected_task)
    if declared is None:
        candidates = set(payload) - {'schema_version', 'system', 'potential', 'plot', 'execution'}
        if len(candidates) != 1:
            raise ValueError('system.task_type: a task or task sequence is required')
        declared = next(iter(candidates))
    if isinstance(declared, str):
        declared = [declared]
    if not declared or any(not isinstance(t, str) for t in declared):
        raise ValueError('system.task_type: expected a nonempty list of task names')
    tasks = [canonical_task(t) for t in declared]
    if len(tasks) != len(set(tasks)):
        raise ValueError('system.task_type: repeated tasks are not supported')
    if 'train' in tasks and len(tasks) != 1:
        raise ValueError('Training must be a standalone JSON task')
    if expected_task and tasks != [canonical_task(expected_task)]:
        raise ValueError(f'system.task_type: expected only {expected_task!r}')
    allowed = {'schema_version', 'system', 'potential', 'plot', 'execution', *tasks}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f'Unknown manifest sections: {sorted(unknown)}')
    sections = calculation_sections(tasks)
    if tasks in (['train'], ['crystor'], ['akmc']) and 'output_prefix' in system:
        system = _section(payload['system'], sections['system'],
                          'system', base, sources)
    potential = _section(payload.get('potential', {}), sections['potential'],
                         'potential', base, sources)
    _validate_lj_fields(potential)
    plot = _section(payload.get('plot', {}), sections['plot'],
                    'plot', base, sources)
    common = _merge(system, potential, 'potential')
    common = _merge(common, plot, 'plot')
    from canvas.core.execution import resolve_execution_params

    execution = _section(payload.get('execution', {}), sections['execution'],
                         'execution', base, sources)
    common = _merge(common, resolve_execution_params(execution), 'execution')
    common['task_type'] = tasks
    if 'input_structure' not in common and tasks[0] not in ('train', 'crystor'):
        common['input_structure'] = str(base / 'POSCAR')
        sources['system.input_structure'] = 'schema default'
    scoped = {}
    for task in tasks:
        specs = sections[task]
        values = _section(payload.get(task, {}), specs, task, base, sources)
        if (sources.get('system.pbc_dimension', '').lower() == 'system.lattice_dim'
                and any(spec.name == 'lattice_dim' for spec in specs)
                and 'lattice_dim' not in values):
            values['lattice_dim'] = f"{common['pbc_dimension']}D"
            sources[f'{task}.lattice_dim'] = sources['system.pbc_dimension']
        log_file = resolve_output_logfile(_merge(common, values, task))
        # Bind default path locations to the manifest, without materializing
        # unrelated algorithm/plot defaults as explicitly supplied parameters.
        for spec in specs:
            if (spec.is_path and spec.name not in values
                    and spec.name not in common and spec.default is not None):
                default = _section({spec.name: spec.default}, [spec], task,
                                   base, sources)
                values.update(default)
                sources[f'{task}.{spec.name}'] = 'schema default'
        merged = _merge(common, values, task)
        if validate:
            validate_task_parameters(task, merged)
        else:
            from canvas.core.execution import validate_execution_support

            validate_execution_support(merged, task)
        if not common.get("output_logfile"):
            values["output_logfile"] = str((base / log_file).resolve())
        scoped[task] = values
    if len(tasks) == 1:
        result = {**common, **scoped[tasks[0]]}
    else:
        result = {**common, '__task_parameters__': scoped}
    if tasks == ['ferroelectricity'] and result.get('polar_trajectory'):
        result['input_structure'] = result['polar_trajectory']
        sources['system.input_structure'] = 'ferroelectricity.polar_trajectory'
    result['__config_directory__'] = str(base)
    return ConfigParameters(result, sources=sources, source_path=source_path)


def _effective_request(filename, expected_task=None, overrides=None):
    """Apply explicit replacements before canonical validation and inspection."""
    path = Path(filename).expanduser().resolve()

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key!r}')
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f'Non-standard JSON constant: {value}')

    try:
        with path.open(encoding='utf-8') as stream:
            payload = json.load(stream, object_pairs_hook=pairs,
                                parse_constant=invalid_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    for section, values in (overrides or {}).items():
        declared = payload.get('system', {}).get('task_type', expected_task)
        names = [declared] if isinstance(declared, str) else declared or []
        tasks = [canonical_task(name) for name in names]
        sections = calculation_sections(tasks)
        specs = sections.get(section)
        registry = _lookup(task_specs(section) if specs is None else specs)
        original = payload.setdefault(section, {})
        if not isinstance(original, dict):
            raise ValueError(f"{section}: expected a JSON object")
        for key, value in values.items():
            for existing in list(original):
                spec = registry.get(existing.strip().lower())
                if spec is not None and spec.name == key:
                    del original[existing]
            original[key] = value
    return payload


def read_json_config(filename, *, expected_task=None, validate=True, overrides=None):
    """Read strict UTF-8 JSON and resolve paths relative to its directory."""
    path = Path(filename).expanduser().resolve()
    payload = _effective_request(path, expected_task, overrides)
    return parse_json_config(
        payload, base_dir=path.parent, expected_task=expected_task,
        validate=validate, source_path=path,
    )


def __getattr__(name):
    """Keep the former CLI-helper imports available for existing callers."""
    if name in {"add_json_cli_options", "handle_module_cli"}:
        from canvas.cli import module

        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
