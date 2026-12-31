"""Run all offline MD analyses from a versioned JSON request."""

import json
import math
from pathlib import Path

from canvas.core.execution import resolve_execution_params
from canvas.core.parameters import EXECUTION_SPECS
from canvas.io.schema import ParamSpec


PARALLEL_ANALYSES = frozenset({
    "msd", "atomic_msd", "diffusion_coefficient", "diffusion_diagnostics",
    "rdf", "coordination_number", "vacf", "diffusion_decomposition",
    "ionic_conductivity", "haven_ratio", "green_kubo_conductivity",
    "green_kubo_species", "transport_pool", "transport_convergence",
})


def analysis_resources(analysis, settings):
    """Apply the shared execution contract before opening any trajectory."""
    if not isinstance(settings, dict) or settings.keys() - {
        spec.name for spec in EXECUTION_SPECS
    }:
        raise ValueError("Expected an execution object with known resource names")
    resources = resolve_execution_params(settings)
    if resources["inference_batch"] != 1:
        raise ValueError("Offline MD has no inference, use inference_batch=1")
    if resources["num_workers"] > 1 and analysis not in PARALLEL_ANALYSES:
        raise ValueError(f"MD analysis {analysis!r} requires num_workers=1")
    return resources


TRAJECTORY_SPECS = [
    ParamSpec("frame_spacing", None, float,
              description="Time between original saved frames (fs)."),
    ParamSpec("dt", 1.0, float, description="Integration timestep (fs)."),
    ParamSpec("traj_interval", 10, int,
              description="Integrator steps between saved frames."),
    ParamSpec("frame_start", None, int,
              description="First retained frame (one-based)."),
    ParamSpec("frame_end", None, int,
              description="Last eligible frame (inclusive)."),
    ParamSpec("skip_steps", 0, int,
              description="Initial integrator steps to discard."),
    ParamSpec("stride", 1, int, description="Read every nth saved frame."),
    ParamSpec("traj_format", "auto", str, choices=["auto", "xdatcar", "extxyz"],
              description="Trajectory file format."),
    ParamSpec("velocity_file", None, str, is_path=True,
              description="Optional indexed velocities file (angstrom/ps)."),
]


def template(analysis="atomic_msd"):
    """Return an offline analysis request with trajectory controls."""
    return dict(
        md_analysis_version=1, analysis=analysis,
        trajectories=["trajectory.extxyz"], analysis_params={},
        trajectory_options={}, execution={}, analysis_output=f"{analysis}.json",
        plot=False, plot_config_file=None,
    )


def arguments(payload, base, *, protected=()):
    """Build canonical CLI arguments after validating manifest-native values."""
    from canvas.md.__main__ import ANALYSIS_CHOICES

    if (not isinstance(payload, dict) or type(payload.get('md_analysis_version')) is not int
            or payload['md_analysis_version'] != 1
            or payload.keys() - template().keys()):
        raise ValueError('Invalid MD analysis request or unsupported version')
    analysis = payload.get('analysis')
    if analysis not in ANALYSIS_CHOICES:
        raise ValueError(f'Unknown MD analysis {analysis!r}')
    base = Path(base)

    def path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Analysis paths must be nonempty strings')
        return str((base / Path(value).expanduser()).resolve())

    data = payload.get('trajectories', [])
    if not isinstance(data, list):
        raise ValueError('trajectories must be a JSON list of paths')
    files = [path(name) for name in data]
    kwargs = payload.get('analysis_params', {})
    if not isinstance(kwargs, dict):
        raise ValueError('analysis_params must be a JSON object')
    kwargs = dict(kwargs)
    for key in ('filename', 'msd_file', 'output'):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = path(kwargs[key])
    target = path(payload.get('analysis_output') or f'{analysis}.json')
    from canvas.io.config_paths import check_output_path

    inputs = [*files, kwargs.get("filename"), kwargs.get("msd_file")]
    check_output_path(target, [*inputs, kwargs.get("output"), *protected])
    if kwargs.get("output"):
        check_output_path(kwargs["output"], [*inputs, target, *protected])
    receipt = protected[1] if len(protected) > 1 else None
    if receipt is not None:
        check_output_path(receipt, inputs)
    result = ['--analysis', analysis, '--analysis-params',
              json.dumps(kwargs, allow_nan=False), '--analysis-out', target]
    resources = payload.get("execution", {})
    analysis_resources(analysis, resources)
    for key, value in resources.items():
        if value is not None:
            result.extend(("--" + key.replace("_", "-"), str(value)))
    if files:
        result.extend(['--traj', *files])
    options = payload.get('trajectory_options', {})
    registry = {spec.name: spec for spec in TRAJECTORY_SPECS}
    if not isinstance(options, dict) or options.keys() - registry.keys():
        raise ValueError('Unknown MD trajectory option')
    from canvas.io.json_config import _typed_value

    for name, value in options.items():
        spec = registry[name]
        if value is None:
            raise ValueError(f'{name} must be supplied as a concrete value')
        _typed_value(value, spec, name)
        if spec.is_path:
            value = path(value)
            check_output_path(target, [value])
            if receipt is not None:
                check_output_path(receipt, [value])
        elif spec.type is float and not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
        elif spec.choices and value not in spec.choices:
            raise ValueError(f'{name} must be one of {spec.choices}')
        result.extend(('--' + name.replace('_', '-'), str(value)))
    plot = payload.get('plot', False)
    if type(plot) is not bool:
        raise ValueError('plot must be a boolean')
    if plot:
        result.append('--plot')
    config = payload.get('plot_config_file')
    if config is not None:
        config = path(config)
        check_output_path(target, [config])
        if receipt is not None:
            check_output_path(receipt, [config])
        result.extend(('--plot-config-file', config))
    return result
