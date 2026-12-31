"""Shared command and JSON request for rendering saved calculation data."""

import json
from pathlib import Path
from types import SimpleNamespace

from canvas.io.plot_config import load_plot_config


def template():
    """Return a relocatable request with optional fields shown explicitly."""
    return dict(plot_request_version=1, plot_data='result.pdf.plot.json',
                plot_config_file=None, plot_output=None, analysis=None, plot_receipt=None)


def render_request(request, base=None, *, validate_only=False, request_path=None,
                   protected_paths=(), observe=None):
    """Resolve all request paths from the CLI directory or request file."""
    if (not isinstance(request, dict) or type(request.get('plot_request_version')) is not int
            or request['plot_request_version'] != 1
            or set(request) - template().keys()):
        raise ValueError('Invalid plot request or unsupported plot_request_version')
    if any(value is not None and (not isinstance(value, str) or not value.strip())
           for key, value in request.items() if key != 'plot_request_version'):
        raise ValueError('Plot request paths and analysis must be nonempty strings')
    if not request.get('plot_data'):
        raise ValueError('Plot request requires plot_data')
    base = Path.cwd() if base is None else Path(base)

    def resolve(key):
        return (base / Path(request[key]).expanduser()).resolve() if request.get(key) else None

    from canvas.io.config_paths import check_output_path

    path = resolve('plot_data')
    output = resolve('plot_output')
    config = load_plot_config({'plot_config_file': resolve('plot_config_file')},
                              launch_dir=base)
    receipt = resolve("plot_receipt")
    inputs = [path, *config.files, request_path, receipt]
    for protected in protected_paths:
        if protected is not None:
            check_output_path(protected, inputs)
    inputs.extend(protected_paths)
    if output is not None:
        check_output_path(output, inputs)
    saved = json.loads(path.read_text(encoding='utf-8'))
    if observe is not None:
        observed = [path, *config.files]
        if receipt:
            observed.append(receipt)
        if isinstance(saved, dict) and saved.get("arrays") and 'plot_data_version' in saved:
            observed.append(path.parent / saved["arrays"])
        observe("input_files", observed)
    if isinstance(saved, dict) and 'plot_data_version' in saved:
        from canvas.io.plot_data import read_plot_archive, replot_data

        if request.get('analysis') is not None:
            raise ValueError('A plot-data archive already identifies its property')
        if output is None:
            original = Path(path.name.removesuffix('.plot.json'))
            output = path.with_name(original.stem + '_replot.' + config['figure_format'])
        elif output.suffix:
            config = config.with_overrides({'figure_format': output.suffix[1:]})
        output = output.with_suffix('.' + config['figure_format'])
        check_output_path(output, [*inputs, path.parent / saved.get("arrays", "")])
        if validate_only:
            read_plot_archive(path, receipt=receipt, config=config)
            return []
        return replot_data(path, output, config, receipt=receipt)
    if receipt is not None:
        raise ValueError("plot_receipt requires a .plot.json archive")
    if isinstance(saved, dict) and request.get('analysis') is None:
        if {'model_name', 'raw_volumes', 'raw_energies', 'fitted_params'} <= saved.keys():
            from canvas.eos.result import EOSResult

            result = EOSResult(**saved)
            return [] if validate_only else _render_native(result.plot, path, output, config)
        if {'frames', 'parameters', 'uncertainty', 'force_unit'} <= saved.keys():
            from canvas.active_learning.plotter import plot_uncertainty

            result = SimpleNamespace(params=saved['parameters'], frames=[
                SimpleNamespace(**record) for record in saved['frames']
            ])
            if validate_only:
                return []
            return _render_native(lambda target: plot_uncertainty(result, target),
                                  path, output, config)
    if output is not None and output.suffix:
        config = config.with_overrides({'figure_format': output.suffix[1:]})
        output = output.with_suffix('')
    return render_md_data(saved, request.get('analysis'), output or path.with_suffix(''),
                          config, validate_only=validate_only)


def _render_native(plot, data_path, output, config):
    from canvas.io.plot_data import record_outputs
    from canvas.io.plot_runtime import plot_config_context

    if output is None:
        output = data_path.with_name(data_path.stem + '_replot.' + config['figure_format'])
    elif not output.suffix:
        output = output.with_name(output.name + '.' + config['figure_format'])
    with record_outputs(archive_plots=False) as records, plot_config_context(config):
        plot(output)
    return [Path(entry['file']) for entry in records['plots']]


def render_md_data(saved, method, prefix, config, *, validate_only=False):
    """Use the native MD renderer for its existing raw or enveloped JSON."""
    from canvas.md.plotter import MDPlotter
    from canvas.md.schema import ANALYSIS_OUTPUT_NAMES

    if isinstance(saved, dict) and {'property', 'result'} <= saved.keys():
        property_name = saved['property']
        if method is not None and method != property_name:
            raise ValueError(f'--analysis does not match saved property {property_name!r}.')
        method = property_name
        saved = saved['result']
    if method is None:
        raise ValueError('--analysis is required when plot data has no property name.')
    if method not in (*ANALYSIS_OUTPUT_NAMES, 'pcdat', 'transport_pool',
                      'thermal_conductivity'):
        raise ValueError(f'Unknown saved analysis property {method!r}.')
    if validate_only:
        return []
    paths = MDPlotter(None, config).plot_analysis(method, saved, prefix)
    if not paths:
        raise ValueError(f'No saved plot view is available for {method!r}')
    return paths
