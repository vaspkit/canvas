"""Adapt legacy plotters to shared settings without changing public signatures.

Adapters use context-local state, never monkey-patch Matplotlib, and isolate
legacy rcParams mutations. Scientific calculations and artist construction stay
inside their original plotters. Explicit call arguments have highest priority.
"""

from __future__ import annotations

from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
import inspect
from numbers import Real
from pathlib import Path

from canvas.io.plot_config import ALIASES, DEFAULTS, load_plot_config
from canvas.io.plot_export import export_properties


_ACTIVE_CONFIG = ContextVar('canvas_plot_config', default=None)
_EXPLICIT_ARGUMENTS = ContextVar('canvas_plot_arguments', default=frozenset())
_EXPLICIT_FILENAMES = ContextVar('canvas_plot_filenames', default=frozenset())
_ARGUMENT_KEYS = {
    'dpi': 'figure_dpi', 'cmap': 'color_map', 'color_map': 'color_map',
    'num_contourf_levels': 'contour_levels',
}
_FILENAME_KEYS = {'filename', 'output_filename', 'save_path'}


@contextmanager
def plot_config_context(config):
    """Propagate a manifest's plotting settings through existing task engines."""
    token = _ACTIVE_CONFIG.set(config)
    try:
        yield
    finally:
        _ACTIVE_CONFIG.reset(token)


def automatic_plot(params=None):
    """Resolve the automatic switch separately from manual rendering."""
    from canvas.io.values import parse_bool

    params = params or {}
    if "auto_plot" in params:
        return parse_bool(params["auto_plot"], "auto_plot")
    config = _ACTIVE_CONFIG.get() or load_plot_config(
        params, launch_dir=params.get("__config_directory__")
    )
    return config["auto_plot"]


def _call_config(function, args, kwargs):
    """Resolve the snapshot and settings explicitly supplied by the caller."""
    signature = inspect.signature(function)
    bound = signature.bind(*args, **kwargs)
    supplied_values = dict(bound.arguments)
    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            supplied_values.update(bound.arguments.get(name, {}))
    owner = bound.arguments.get('self')
    parent = _ACTIVE_CONFIG.get()
    config = (
        bound.arguments.get('plot_config')
        or parent or getattr(owner, 'plot_config', None)
    )
    if config is None:
        defaults = {}
        dpi = signature.parameters.get('dpi')
        if dpi is not None and dpi.default not in (inspect.Parameter.empty, None):
            defaults['figure_dpi'] = dpi.default
        config = load_plot_config(module_defaults=defaults)
    explicit = _EXPLICIT_ARGUMENTS.get()
    supplied = set(supplied_values)
    if parent is not None:
        # Convenience wrappers forward their defaults as keyword arguments.
        # Such forwarding must not turn defaults into user-explicit settings.
        supplied = {
            name for name in supplied
            if name not in signature.parameters or name in explicit
            or signature.parameters[name].default is inspect.Parameter.empty
            or bound.arguments[name] != signature.parameters[name].default
        }
        supplied -= _FILENAME_KEYS - explicit
    explicit = explicit | frozenset(supplied)
    # Forwarded legacy defaults are not caller overrides of an active preset.
    effective_values = {
        key: value for key, value in supplied_values.items()
        if parent is None or key in explicit
    }
    overrides = {}
    for argument, value in effective_values.items():
        key = ALIASES.get(argument, argument)
        if key in DEFAULTS and not (key == 'figure_dpi' and value is None):
            overrides[key] = value
    for argument, key in _ARGUMENT_KEYS.items():
        if argument in effective_values and effective_values[argument] is not None:
            overrides[key] = effective_values[argument]
    # GSFE's historical cmap keyword takes precedence over color_map.
    if effective_values.get('cmap') is not None:
        overrides['color_map'] = effective_values['cmap']
    if 'figsize' in effective_values and effective_values['figsize'] is not None:
        width, height = effective_values['figsize']
        overrides.update(figure_width=width, figure_height=height)
    # Zero is a GSFE artist-count switch, not a positive global contour preset.
    # Retain the explicit method argument; other modules keep their validation.
    count = overrides.get('contour_levels')
    if (function.__module__ == 'canvas.gsfe.plotter'
            and function.__name__ in ('plot', 'plot_gsfe')
            and isinstance(count, Real) and not isinstance(count, bool)
            and count == 0):
        overrides.pop('contour_levels')
        for name, parameter in signature.parameters.items():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                values = dict(bound.arguments.get(name, {}))
                values.setdefault('contour_levels', 0)
                bound.arguments[name] = values
                break
    if overrides:
        config = config.with_overrides(overrides)
    return config, bound, explicit


def configured_plot(function):
    """Wrap a plotting entry point while retaining its introspected signature."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        parent = _ACTIVE_CONFIG.get()
        config, bound, explicit = _call_config(function, args, kwargs)
        filenames = _EXPLICIT_FILENAMES.get()
        if parent is None:
            filenames = frozenset(
                Path(bound.arguments[key]).name
                for key in _FILENAME_KEYS & bound.arguments.keys()
                if bound.arguments[key] is not None
            )
        # Existing explicit style arguments remain authoritative; otherwise a
        # configured style is forwarded before the renderer creates artists.
        for argument, key in _ARGUMENT_KEYS.items():
            if (
                argument in bound.signature.parameters
                and argument not in bound.arguments
                and config.sources[key] not in ('builtin', 'module default')
            ):
                bound.arguments[argument] = config[key]
        token = _ACTIVE_CONFIG.set(config)
        argument_token = _EXPLICIT_ARGUMENTS.set(explicit)
        filename_token = _EXPLICIT_FILENAMES.set(filenames)
        from matplotlib import pyplot as plt

        existing = set(plt.get_fignums())
        try:
            with config.context():
                result = function(*bound.args, **bound.kwargs)
                # Some APIs return an unsaved Figure. Style it as well.
                if hasattr(result, 'savefig') and hasattr(result, 'axes'):
                    with config.context():
                        _apply_figure(config, result)
                return result
        except BaseException:
            # Close only figures created by this failed call.
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)
            raise
        finally:
            _ACTIVE_CONFIG.reset(token)
            _EXPLICIT_ARGUMENTS.reset(argument_token)
            _EXPLICIT_FILENAMES.reset(filename_token)
    return wrapped


def configured_plotter(cls):
    """Attach one configuration snapshot and wrap public plotting methods.

    Class and static descriptors are retained. Constructor and method argument
    lists remain unchanged through functools.wraps, including legacy defaults.
    """
    constructor = cls.__dict__.get('__init__')
    if constructor is not None:
        @wraps(constructor)
        def initialize(self, *args, **kwargs):
            config, bound, _ = _call_config(constructor, (self, *args), kwargs)
            if 'dpi' in bound.signature.parameters:
                bound.arguments['dpi'] = config['figure_dpi']
            if 'plot_config' in bound.signature.parameters:
                bound.arguments['plot_config'] = config
            with config.context():
                constructor(*bound.args, **bound.kwargs)
            self.plot_config = config
        cls.__init__ = initialize
    for name, descriptor in list(cls.__dict__.items()):
        if not name.startswith('plot'):
            continue
        if isinstance(descriptor, staticmethod):
            setattr(cls, name, staticmethod(configured_plot(descriptor.__func__)))
        elif isinstance(descriptor, classmethod):
            setattr(cls, name, classmethod(configured_plot(descriptor.__func__)))
        elif inspect.isfunction(descriptor):
            setattr(cls, name, configured_plot(descriptor))
    return cls


def _apply_figure(config, figure):
    """Apply shared styles without collapsing scientific multi-panel layouts."""
    for axes in figure.axes:
        colorbar = getattr(axes, '_colorbar', None)
        if colorbar is None:
            continue
        axes.tick_params(labelsize=config['tick_font_size'])
        label = (
            axes.xaxis.label if colorbar.orientation == 'horizontal'
            else axes.yaxis.label
        )
        label.set_fontsize(config['label_font_size'])
        label.set_fontfamily(config['font_family'])
        if (
            config.sources['colorbar_orientation'] != 'builtin'
            and colorbar.orientation == 'horizontal'
        ):
            label.set_rotation(0)
    resize = any(
        config.sources[key] not in ('builtin', 'module default')
        for key in ('figure_width', 'figure_height')
    )
    config.apply(figure, resize=resize)
    if (
        config.sources['color_map'] != 'builtin'
        or config['contour_limits'] is not None
    ):
        for axes in figure.axes:
            if getattr(axes, '_colorbar', None) is not None:
                continue
            for artist in [*axes.images, *axes.collections]:
                if getattr(artist, 'get_array', lambda: None)() is not None:
                    if config.sources['color_map'] != 'builtin':
                        artist.set_cmap(config['color_map'])
                    if config['contour_limits'] is not None:
                        artist.set_clim(*config['contour_limits'])


def save_plot(figure, filename, *, plot_config=None, apply_style=True, **kwargs):
    """Save independent properties and return the first actual output path.

    Explicit filename suffixes are retained. A configured format replaces
    generated default suffixes. The caller remains responsible for closing a
    successfully saved figure so existing returned-Figure APIs stay valid.
    All exported paths are available as ``figure._canvas_saved_paths``.
    """
    config = plot_config or _ACTIVE_CONFIG.get() or load_plot_config()
    path = Path(filename).expanduser()
    explicit_filename = path.name in _EXPLICIT_FILENAMES.get()
    if (
        config.sources['figure_format'] != 'builtin' and not explicit_filename
    ) or not path.suffix:
        path = config.output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Legacy save-site dpi literals are defaults. Caller-explicit dpi settings
    # have already been included in the resolved snapshot.
    kwargs['dpi'] = config['figure_dpi']
    kwargs['format'] = path.suffix.lstrip('.')
    if config.sources['save_bbox'] != 'builtin':
        kwargs['bbox_inches'] = config['save_bbox']
    else:
        kwargs.setdefault('bbox_inches', config['save_bbox'])
    kwargs.setdefault('pad_inches', config['save_pad_inches'])
    kwargs.setdefault('transparent', config['transparent_background'])
    if config['plot_preset'] in {'paper_single', 'paper_double'}:
        from matplotlib.collections import QuadMesh

        if figure._suptitle is not None:
            figure._suptitle.set_text('')
        for axis in figure.axes:
            for location in ('left', 'center', 'right'):
                axis.set_title('', loc=location)
            if kwargs['format'] == 'pdf':
                for artist in axis.collections:
                    if isinstance(artist, QuadMesh) and artist.get_array().size >= 10000:
                        artist.set_rasterized(True)
    with config.context():
        if apply_style:
            _apply_figure(config, figure)
        paths = export_properties(figure, path, config, kwargs)
    figure._canvas_saved_paths = paths
    if len(paths) > 1:
        for output in paths:
            print(f'>>> [Plot] Saved: {output}')
    return paths[0]


def add_colorbar(figure, mappable, *args, **kwargs):
    """Create a colorbar using configured options and existing module defaults."""
    config = _ACTIVE_CONFIG.get()
    if config is not None:
        if not config['display_colorbar']:
            # Callers may set labels on the returned object. Keep a hidden
            # colorbar object so the original API remains valid.
            colorbar = figure.colorbar(mappable, *args, **kwargs)
            colorbar.ax.set_visible(False)
            colorbar.ax.set_in_layout(False)
            return colorbar
        for key, argument in (
            ('colorbar_shrink', 'shrink'),
            ('colorbar_orientation', 'orientation'),
        ):
            if config.sources[key] != 'builtin':
                kwargs[argument] = config[key]
        if (
            kwargs.get('orientation') == 'horizontal'
            and kwargs.get('cax') is not None
        ):
            # A dedicated vertical colorbar axis cannot host a horizontal bar.
            # Let Matplotlib allocate one relative to the actual data axes.
            old_axes = kwargs.pop('cax')
            old_axes.remove()
            property_name = getattr(mappable.axes, '_canvas_property', None)
            parents = [
                axes for axes in figure.axes
                if property_name is not None
                and getattr(axes, '_canvas_property', None) == property_name
            ]
            kwargs.setdefault('ax', parents or mappable.axes)
        elif (
            kwargs.get('cax') is not None
            and config.sources['colorbar_shrink'] != 'builtin'
        ):
            colorbar_axes = kwargs['cax']
            bounds = colorbar_axes.get_position()
            height = mappable.axes.get_position().height * config['colorbar_shrink']
            colorbar_axes.set_position([
                bounds.x0, bounds.y0 + (bounds.height - height) / 2,
                bounds.width, height,
            ])
        if config.sources['color_map'] != 'builtin':
            mappable.set_cmap(config['color_map'])
        if config['contour_limits'] is not None:
            mappable.set_clim(*config['contour_limits'])
    return figure.colorbar(mappable, *args, **kwargs)
