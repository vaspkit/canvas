"""Load immutable plotting settings without importing calculation modules.

Settings are resolved in ascending priority: built-in defaults, module defaults,
``~/.vaspkit``, a project file, and explicit arguments. An explicit
``plot_config_file`` replaces automatic discovery of ``plot.in``, ``plot.json``
or legacy ``PLOT.in``. Files contain only data; INI literals and JSON values
are validated by the same parameter rules and are never executed.

Canonical keys use snake_case. Historical spellings remain input aliases and
are also accepted by ``PlotConfig.__getitem__``. Renderer keyword names remain
unchanged at the Matplotlib boundary. Matplotlib imports are lazy so importing
this module does not initialize a plotting backend.
"""

from __future__ import annotations

import ast
import json
import math
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from canvas.io.schema import ParamSpec


DEFAULT_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
    '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
]
PALETTES = {
    'default': DEFAULT_COLORS,
    'colorblind': [
        '#0072B2', '#E69F00', '#009E73', '#D55E00',
        '#CC79A7', '#56B4E9', '#F0E442', '#000000',
    ],
    'grayscale': ['#111111', '#444444', '#777777', '#aaaaaa', '#cccccc'],
}
PRESETS = {
    'default': {},
    'paper': {
        'figure_width': 7.0, 'figure_height': 4.5, 'figure_dpi': 600,
        'global_font_size': 10.0, 'label_font_size': 11.0,
        'title_font_size': 12.0, 'legend_font_size': 9.0,
    },
    'paper_single': {
        'figure_width': 3.5, 'figure_height': 2.6, 'figure_dpi': 600,
        'global_font_size': 8.0, 'label_font_size': 9.0,
        'legend_font_size': 7.5, 'tick_font_size': 8.0,
        'color_palette': 'colorblind', 'save_bbox': None,
    },
    'paper_double': {
        'figure_width': 7.2, 'figure_height': 3.8, 'figure_dpi': 600,
        'global_font_size': 10.0, 'label_font_size': 11.0,
        'legend_font_size': 9.0, 'tick_font_size': 9.0,
        'color_palette': 'colorblind', 'save_bbox': None,
    },
    'presentation': {
        'figure_width': 10.0, 'figure_height': 6.0, 'figure_dpi': 200,
        'global_font_size': 16.0, 'label_font_size': 18.0,
        'title_font_size': 20.0, 'legend_font_size': 14.0,
        'line_widths': [2.5],
    },
    'grayscale': {
        'color_palette': 'grayscale', 'color_map': 'gray',
        'line_styles': ['-', '--', '-.', ':'],
    },
}

DEFAULTS = {
    'plot_preset': 'default',
    'color_palette': 'default',
    'palette_size': 20,
    'auto_plot': True,
    'plot_summary': False,
    'separate_figures': True,
    'export_plot_data': False,
    'figure_format': 'pdf',
    'figure_width': 8.0,
    'figure_height': 5.0,
    'figure_dpi': 300,
    'transparent_background': False,
    'save_bbox': 'tight',
    'save_pad_inches': 0.1,
    'set_tight_layout': True,
    'figure_style': 'default',
    'font_family': 'sans-serif',
    'global_font_size': 11.0,
    'label_font_size': 11.0,
    'legend_font_size': 9.0,
    'title_font_size': 12.0,
    'tick_font_size': 11.0,
    'legend_columns': 1,
    'legend_frame': True,
    'show_grid': False,
    'grid_color': '#b0b0b0',
    'grid_style': ':',
    'grid_width': 0.8,
    'grid_alpha': 0.5,
    'x_scale': 'linear',
    'y_scale': 'linear',
    'show_legend': True,
    'legend_location': 'best',
    'line_colors': list(DEFAULT_COLORS),
    'line_styles': ['-'],
    'line_widths': [1.5],
    'line_alpha': [1.0],
    'marker_symbols': ['None'],
    'marker_colors': list(DEFAULT_COLORS),
    'marker_sizes': [16.0],
    'marker_alpha': [1.0],
    'marker_scale': 1.0,
    'marker_follow_line': True,
    'fill_areas': False,
    'x_label': None,
    'y_label': None,
    'x_limits': None,
    'y_limits': None,
    'x_major_locator': None,
    'y_major_locator': None,
    'x_minor_locator': None,
    'y_minor_locator': None,
    'number_format': None,
    'color_map': 'viridis',
    'contour_levels': 5,
    'contour_limits': None,
    'display_colorbar': True,
    'colorbar_shrink': 0.8,
    'colorbar_orientation': 'vertical',
}

ALIASES = {
    'plot_format': 'figure_format',
    'plot_width': 'figure_width',
    'plot_height': 'figure_height',
    'dpi': 'figure_dpi',
    'plot_dpi': 'figure_dpi',
    'levels': 'contour_levels',
    'axis_label_fontsize': 'label_font_size',
    'axis_label_font_size': 'label_font_size',
    'global_fontsize': 'global_font_size',
    'label_fontsize': 'label_font_size',
    'legend_fontsize': 'legend_font_size',
    'colormap': 'color_map',
    'title_fontsize': 'title_font_size',
    'tick_fontsize': 'tick_font_size',
    'display_color_bar': 'display_colorbar',
    'color_bar_shrink': 'colorbar_shrink',
    'color_bar_orientation': 'colorbar_orientation',
}

BOOLS = {key for key, value in DEFAULTS.items() if isinstance(value, bool)}
LISTS = {key for key, value in DEFAULTS.items() if isinstance(value, list)}
OPTIONAL_LISTS = {'x_limits', 'y_limits', 'contour_limits'}
FLOATS = {key for key, value in DEFAULTS.items() if isinstance(value, float)}
INTS = {'figure_dpi', 'contour_levels', 'legend_columns', 'palette_size'}
POSITIVES = (FLOATS - {'save_pad_inches', 'grid_alpha'}) | {
    'figure_dpi', 'contour_levels', 'legend_columns', 'palette_size',
    'x_major_locator', 'y_major_locator',
    'x_minor_locator', 'y_minor_locator',
}
LOCATIONS = {
    'best', 'upper right', 'upper left', 'lower left', 'lower right', 'right',
    'center left', 'center right', 'lower center', 'upper center', 'center',
}


def _parameter_type(key):
    """Return the existing schema type for a canonical plotting key."""
    if key in BOOLS:
        return bool
    if key in LISTS or key in OPTIONAL_LISTS:
        return list
    if key in FLOATS:
        return float
    if key in INTS:
        return int
    return str


PLOT_SPECS = [
    ParamSpec(
        name=key,
        default=value,
        type=_parameter_type(key),
        aliases=tuple(alias for alias, target in ALIASES.items() if target == key),
        section='PLOT',
        description='Shared plotting setting; project file overrides ~/.vaspkit.',
    )
    for key, value in DEFAULTS.items()
]
PLOT_SPECS.append(
    ParamSpec(
        name='plot_config_file',
        is_path=True,
        default=None,
        type=str,
        section='PLOT',
        description='Explicit INI/JSON plot file replacing automatic discovery.',
    )
)


def _uncomment(line):
    """Remove unquoted comments while retaining quoted hexadecimal colors."""
    quote = None
    escaped = False
    result = []
    for character in line:
        if escaped:
            result.append(character)
            escaped = False
            continue
        if character == '\\' and quote:
            result.append(character)
            escaped = True
            continue
        if character in ('"', "'"):
            if quote == character:
                quote = None
            elif quote is None:
                quote = character
        if character == '#' and quote is None:
            break
        result.append(character)
    return ''.join(result).strip()


def cast_plot_value(key, value):
    """Parse and validate one setting, accepting canonical keys and aliases.

    Numeric conversion, positivity constraints, and renderer validation retain
    the existing behavior. No expression is evaluated as executable Python.
    """
    key = ALIASES.get(key.lower(), key.lower())
    if key not in DEFAULTS:
        raise ValueError(f'Unknown plot key: {key}')
    if isinstance(value, str):
        text = value.strip()
        lower = text.lower()
        if lower in ('none', 'null'):
            value = None
        elif key in BOOLS:
            if lower in ('.flase.', 'flase', '.fasle.', 'fasle'):
                warnings.warn(
                    f'{key}: accepting VASPKIT typo {text} as false.', UserWarning
                )
                value = False
            elif lower in ('.true.', 'true', 't', '1', 'yes', 'on'):
                value = True
            elif lower in ('.false.', 'false', 'f', '0', 'no', 'off'):
                value = False
            else:
                raise ValueError(f'{key} requires a boolean, got {text!r}')
        else:
            try:
                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                value = text
    if value is None:
        if DEFAULTS[key] is not None and key != 'save_bbox':
            raise ValueError(f'{key} cannot be None')
        return None
    if key in BOOLS:
        if not isinstance(value, bool):
            raise ValueError(f'{key} requires a boolean')
        return value
    if key in INTS:
        if (
            isinstance(value, bool)
            or not math.isfinite(float(value))
            or int(float(value)) != float(value)
        ):
            raise ValueError(f'{key} requires an integer')
        value = int(float(value))
    elif key in FLOATS or key.endswith('_locator'):
        value = float(value)
    elif key in LISTS or key in OPTIONAL_LISTS:
        if not isinstance(value, (list, tuple)) or not len(value):
            raise ValueError(f'{key} requires a nonempty list')
        value = list(value)
    elif not isinstance(value, str):
        raise ValueError(f'{key} requires a string')
    if key in POSITIVES and (not math.isfinite(value) or value <= 0):
        raise ValueError(f'{key} must be finite and positive')
    if key in OPTIONAL_LISTS:
        if (
            len(value) != 2
            or not all(math.isfinite(float(item)) for item in value)
            or float(value[0]) >= float(value[1])
        ):
            raise ValueError(f'{key} needs two finite increasing limits')
        value = list(map(float, value))
    if key in ('line_widths', 'marker_sizes', 'line_alpha', 'marker_alpha'):
        value = list(map(float, value))
        if any(
            not math.isfinite(item)
            or item <= 0
            or ('alpha' in key and item > 1)
            for item in value
        ):
            raise ValueError(f'Invalid values in {key}')
    if key == 'figure_format' and value.lower() not in (
        'pdf', 'png', 'svg', 'jpg', 'jpeg', 'eps', 'ps'
    ):
        raise ValueError('Unsupported figure format')
    if key == 'plot_preset' and value not in PRESETS:
        raise ValueError(f'Unknown plot preset: {value}')
    if key == 'color_palette' and value not in PALETTES:
        from matplotlib import colormaps

        if value not in colormaps:
            raise ValueError(f'Unknown color palette: {value}')
    if key in ('x_scale', 'y_scale') and value not in ('linear', 'log', 'symlog'):
        raise ValueError(f'Unsupported axis scale: {value}')
    if key == 'save_bbox' and value != 'tight':
        raise ValueError('save_bbox must be tight or None')
    if key == 'save_pad_inches' and (not math.isfinite(value) or value < 0):
        raise ValueError('save_pad_inches must be finite and nonnegative')
    if key == 'grid_alpha' and (not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('grid_alpha must lie between zero and one')
    if key == 'legend_location' and value not in LOCATIONS:
        raise ValueError('Invalid legend location')
    if key == 'colorbar_orientation' and value not in ('horizontal', 'vertical'):
        raise ValueError('Invalid colorbar orientation')
    if key == 'number_format':
        try:
            value % 1.25
        except (ValueError, TypeError):
            raise ValueError('number_format must format one number') from None
    _validate_renderer_value(key, value)
    if key == 'figure_style':
        value = _resolve_figure_style(value)
    return value.lower() if key == 'figure_format' else value


def _validate_renderer_value(key, value):
    """Validate renderer vocabulary lazily before expensive calculations."""
    if key == 'grid_color':
        from matplotlib.colors import is_color_like

        if not is_color_like(value):
            raise ValueError(f'Invalid grid color: {value}')
    if key == 'grid_style':
        from matplotlib.lines import Line2D

        Line2D([], [], linestyle=value)
    if key in ('line_colors', 'marker_colors'):
        from matplotlib.colors import is_color_like

        if any(not is_color_like(color) for color in value):
            raise ValueError(f'Invalid colors in {key}')
    if key == 'line_styles':
        from matplotlib.lines import Line2D

        for item in value:
            Line2D([], [], linestyle=item)
    if key == 'marker_symbols':
        from matplotlib.markers import MarkerStyle

        for item in value:
            MarkerStyle(item)
    if key == 'color_map':
        from matplotlib import colormaps

        if value not in colormaps:
            raise ValueError(f'Unknown colormap {value}')


def _resolve_figure_style(value):
    """Resolve historical seaborn style names against installed styles."""
    from matplotlib import style

    if value.startswith('seaborn') and value not in style.available:
        alternate = value.replace('seaborn', 'seaborn-v0_8', 1)
        if alternate in style.available:
            warnings.warn(
                f'Using installed style {alternate!r} for legacy {value!r}.',
                UserWarning,
            )
            value = alternate
    if value != 'default' and value not in style.available:
        raise ValueError(f'Unknown installed Matplotlib style {value}')
    return value


def read_plot_file(path, *, global_vaspkit=False):
    """Read whitelisted settings with file and line diagnostics.

    Unrelated global VASPKIT keys are ignored. Global workflow switches and
    axis labels do not override CANVAS workflow behavior or physical units.
    Repeated keys, including aliases, retain the historical last-value rule.
    """
    values = {}
    if Path(path).suffix.lower() == '.json' and not global_vaspkit:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    warnings.warn(
                        f'{path}: repeated plot key {key!r}; '
                        'the last value is used.', UserWarning,
                    )
                result[key] = value
            return result

        def invalid_constant(value):
            raise ValueError(f'Non-finite JSON constant: {value}')

        try:
            payload = json.loads(
                Path(path).read_text(encoding='utf-8'),
                object_pairs_hook=pairs, parse_constant=invalid_constant,
            )
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error
        if not isinstance(payload, dict):
            raise ValueError(f'{path}: plot JSON must contain an object')
        settings = [(f'key {key!r}', key, value)
                    for key, value in payload.items()]
    else:
        settings = []
        for number, text in _logical_lines(path):
            if '=' in text:
                name, raw = text.split('=', 1)
                settings.append((number, name, raw))
    for number, name, raw in settings:
        name = name.strip().lower()
        name = ALIASES.get(name, name)
        if name not in DEFAULTS:
            if name and not global_vaspkit:
                warnings.warn(
                    f'{path}:{number}: unsupported plot key {name!r} ignored.',
                    UserWarning,
                )
            continue
        if global_vaspkit and (
            name in ('auto_plot', 'plot_summary') or name.endswith('_label')
        ):
            continue
        try:
            if name in values:
                warnings.warn(
                    f'{path}:{number}: repeated plot key {name!r}; '
                    'the last value is used.', UserWarning,
                )
            values[name] = cast_plot_value(name, raw)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f'{path}:{number}: {error}') from error
    return values


def _discover_project_plot_file(launch):
    """Select one project file, using exact names on every filesystem."""
    if not launch.is_dir():
        return launch / 'plot.in'
    entries = {entry.name: entry for entry in launch.iterdir()
               if entry.is_file()}
    candidates = [entries[name] for name in ('plot.in', 'plot.json', 'PLOT.in')
                  if name in entries]
    if not candidates:
        return launch / 'plot.in'
    chosen = candidates[0]
    if len(candidates) > 1:
        ignored = ', '.join(path.name for path in candidates[1:])
        warnings.warn(
            f'Multiple plot configuration files found; using {chosen}, '
            f'ignoring {ignored}.', UserWarning, stacklevel=3,
        )
    return chosen


def _logical_lines(path):
    """Join bracketed settings without executing arbitrary configuration text."""
    pending = []
    start_line = 0
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        text = _uncomment(line)
        if not pending:
            if '=' not in text:
                continue
            name, raw = text.split('=', 1)
            canonical = ALIASES.get(name.strip().lower(), name.strip().lower())
            if canonical not in DEFAULTS or not raw.strip().startswith(('[', '(')):
                yield number, text
                continue
            start_line = number
        pending.append(text)
        joined = ' '.join(pending)
        raw = joined.split('=', 1)[1].strip()
        try:
            ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            # A closing bracket terminates malformed literals for validation.
            if not raw.endswith((']', ')')):
                continue
        yield start_line, joined
        pending = []
    if pending:
        raise ValueError(f'{path}:{start_line}: unterminated plot setting')


@dataclass(frozen=True)
class PlotConfig:
    """Store a resolved settings snapshot and its per-key provenance.

    Loader-created mappings are read-only. List settings are stored as tuples
    and returned as copies to prevent accidental mutation through lookup.
    ``values`` and ``sources`` expose canonical keys; lookup accepts aliases.
    """

    values: Mapping[str, Any]
    sources: Mapping[str, str]
    files: tuple[str, ...]
    launch_dir: Path

    def __getitem__(self, key):
        """Return a setting by canonical name or historical alias."""
        value = self.values[ALIASES.get(key, key)]
        return list(value) if isinstance(value, tuple) else value

    def with_overrides(self, overrides, source='explicit'):
        """Return a new snapshot with recognized overrides and provenance."""
        values = dict(self.values)
        sources = dict(self.sources)
        for key, value in overrides.items():
            key = ALIASES.get(str(key).lower(), str(key).lower())
            if key not in DEFAULTS:
                continue
            value = cast_plot_value(key, value)
            values[key] = tuple(value) if isinstance(value, list) else value
            sources[key] = source
        config = PlotConfig(
            MappingProxyType(values), MappingProxyType(sources),
            self.files, self.launch_dir,
        )
        if any(
            key in overrides
            for key in ('plot_preset', 'color_palette', 'palette_size')
        ):
            config = _resolve_style_presets(config)
        return config

    def manifest(self):
        """Return canonical settings, sources, and resolved input paths."""
        return {
            'values': dict(self.values),
            'sources': dict(self.sources),
            'files': list(self.files),
            'launch_dir': str(self.launch_dir),
        }

    def output_path(self, path):
        """Replace an output suffix with the configured figure format."""
        return Path(path).with_suffix('.' + self['figure_format'])

    @contextmanager
    def context(self):
        """Apply renderer defaults temporarily without leaking global state."""
        from matplotlib import pyplot as plt

        from cycler import cycler

        renderer_defaults = {
            'axes.prop_cycle': cycler(color=self['line_colors']),
            'font.family': self['font_family'],
            'font.size': self['global_font_size'],
            'axes.labelsize': self['label_font_size'],
            'legend.fontsize': self['legend_font_size'],
            'figure.dpi': self['figure_dpi'],
            'savefig.dpi': self['figure_dpi'],
        }
        if self['plot_preset'] in {'paper_single', 'paper_double'}:
            renderer_defaults['pdf.fonttype'] = 42
        with (
            plt.style.context(self['figure_style']),
            plt.rc_context(renderer_defaults),
        ):
            yield

    def apply(self, fig, *, allow_labels=True, resize=True):
        """Apply common styling while retaining plot-specific annotations."""
        color_indices = {}
        for axes in fig.axes:
            for line in axes.lines:
                label = line.get_label()
                if label and not label.startswith('_'):
                    color_indices.setdefault(label, len(color_indices))
        if resize:
            fig.set_size_inches(self['figure_width'], self['figure_height'])
        for axes in fig.axes:
            if getattr(axes, '_colorbar', None) is not None:
                continue
            axes.xaxis.label.set_fontsize(self['label_font_size'])
            axes.yaxis.label.set_fontsize(self['label_font_size'])
            axes.tick_params(labelsize=self['tick_font_size'])
            axes.title.set_fontsize(self['title_font_size'])
            if self.sources['show_grid'] != 'builtin':
                if self['show_grid']:
                    axes.grid(True, color=self['grid_color'],
                              linestyle=self['grid_style'],
                              linewidth=self['grid_width'], alpha=self['grid_alpha'])
                else:
                    axes.grid(False, which='both')
            texts = [
                axes.xaxis.label, axes.yaxis.label, axes.title,
                *axes.get_xticklabels(), *axes.get_yticklabels(),
            ]
            for text in texts:
                text.set_fontfamily(self['font_family'])
            for artist in list(axes.collections):
                if getattr(artist, '_canvas_style_marker', False):
                    artist.remove()
            self._apply_lines(axes, color_indices)
            self._apply_scatter(axes)
            self._apply_axes(axes, allow_labels)
            self._apply_legend(axes, fig)
        if self['set_tight_layout'] and not fig.get_constrained_layout():
            fig.tight_layout()

    def _apply_legend(self, axes, figure):
        """Preserve combined twin-axis legends and avoid duplicate entries."""
        legend = axes.get_legend()
        handles, labels = axes.get_legend_handles_labels()
        location = self['legend_location']
        columns = self['legend_columns']
        frame = self['legend_frame']
        if legend is not None:
            old_labels = [text.get_text() for text in legend.get_texts()]
            old_handles = getattr(legend, 'legend_handles', handles)
            updated_handles = dict(zip(labels, handles))
            for other_axes in figure.axes:
                if other_axes.get_position().bounds == axes.get_position().bounds:
                    other_handles, other_labels = (
                        other_axes.get_legend_handles_labels()
                    )
                    updated_handles.update(zip(other_labels, other_handles))
            handles = [
                updated_handles.get(label, handle)
                for label, handle in zip(old_labels, old_handles)
            ]
            labels = old_labels
            if self.sources['legend_location'] == 'builtin':
                location = getattr(legend, '_loc', location)
            if self.sources['legend_columns'] == 'builtin':
                columns = getattr(legend, '_ncols', columns)
            if self.sources['legend_frame'] == 'builtin':
                frame = legend.get_frame_on()
            legend.remove()
        else:
            covered = set()
            for other_axes in figure.axes:
                other_legend = other_axes.get_legend()
                if (
                    other_legend is not None
                    and other_axes.get_position().bounds == axes.get_position().bounds
                ):
                    covered.update(
                        text.get_text() for text in other_legend.get_texts()
                    )
            pairs = [
                (handle, label) for handle, label in zip(handles, labels)
                if label not in covered
            ]
            handles = [handle for handle, _ in pairs]
            labels = [label for _, label in pairs]
        if self['show_legend'] and handles:
            legend = axes.legend(
                handles, labels, loc=location, fontsize=self['legend_font_size'],
                ncol=columns, frameon=frame,
            )
            for text in legend.get_texts():
                text.set_fontfamily(self['font_family'])

    def _apply_lines(self, axes, color_indices=None):
        """Style curves and independent markers in their original order."""
        for index, line in enumerate(axes.lines):
            color_index = (color_indices or {}).get(line.get_label(), index)
            setters = (
                ('line_colors', line.set_color),
                ('line_styles', line.set_linestyle),
                ('line_widths', line.set_linewidth),
                ('line_alpha', line.set_alpha),
            )
            for key, setter in setters:
                if self.sources[key] == 'builtin':
                    continue
                values = self[key]
                style_index = color_index if key == 'line_colors' else index
                setter(values[style_index % len(values)])
            symbols = self['marker_symbols']
            symbol = (
                getattr(line, '_canvas_original_marker', line.get_marker())
                if self.sources['marker_symbols'] == 'builtin'
                else symbols[index % len(symbols)]
            )
            original_size = line.get_markersize() ** 2
            original_color = line.get_color()
            if not hasattr(line, '_canvas_original_marker'):
                line._canvas_original_marker = line.get_marker()
            line.set_marker('None')
            if str(symbol).lower() not in ('none', '', ' '):
                colors = self['marker_colors']
                sizes = self['marker_sizes']
                alphas = self['marker_alpha']
                color = (
                    original_color if (
                        self['marker_follow_line']
                        and (
                            self.sources['marker_colors'] == 'builtin'
                            or self.sources['marker_colors'].startswith('palette:')
                        )
                    )
                    else colors[index % len(colors)]
                )
                size = (
                    original_size if self.sources['marker_sizes'] == 'builtin'
                    else sizes[index % len(sizes)]
                )
                # Reference lines may mix axes-fraction and data coordinates.
                # Supply the offset transform before autoscaling, retaining
                # marker areas in points squared and unchanged Line2D data.
                artist = axes.scatter(
                    line.get_xdata(), line.get_ydata(), marker=symbol,
                    c=[color], s=size * self['marker_scale'],
                    alpha=alphas[index % len(alphas)], label='_nolegend_',
                    zorder=line.get_zorder() + 0.1,
                    transform=line.get_transform(),
                )
                artist._canvas_style_marker = True

    def _apply_scatter(self, axes):
        """Style categorical scatter markers without changing scalar weights."""
        from matplotlib.collections import PathCollection
        from matplotlib.markers import MarkerStyle

        index = 0
        for artist in axes.collections:
            if (
                not isinstance(artist, PathCollection)
                or getattr(artist, '_canvas_style_marker', False)
                or artist.get_array() is not None
            ):
                continue
            for key, setter in (
                ('marker_colors', artist.set_facecolor),
                ('marker_alpha', artist.set_alpha),
            ):
                if self.sources[key] != 'builtin':
                    values = self[key]
                    setter(values[index % len(values)])
            if self.sources['marker_sizes'] != 'builtin':
                sizes = self['marker_sizes']
                if not hasattr(artist, '_canvas_original_sizes'):
                    artist._canvas_original_sizes = artist.get_sizes().copy()
                original = artist._canvas_original_sizes
                if len(original) > 1:
                    # Fat-band areas encode physical weights; preserve ratios.
                    artist.set_sizes(
                        original * (sizes[index % len(sizes)] / 16.0)
                        * self['marker_scale']
                    )
                else:
                    artist.set_sizes([
                        sizes[index % len(sizes)] * self['marker_scale']
                    ])
            elif self.sources['marker_scale'] != 'builtin':
                # A scale-only request must affect categorical scatter too.
                # Retain the original weight areas so repeated configuration
                # application cannot compound the requested multiplier.
                if not hasattr(artist, '_canvas_original_sizes'):
                    artist._canvas_original_sizes = artist.get_sizes().copy()
                artist.set_sizes(
                    artist._canvas_original_sizes * self['marker_scale']
                )
            if self.sources['marker_symbols'] != 'builtin':
                symbols = self['marker_symbols']
                symbol = symbols[index % len(symbols)]
                if str(symbol).lower() not in ('none', '', ' '):
                    marker = MarkerStyle(symbol)
                    artist.set_paths([
                        marker.get_path().transformed(marker.get_transform())
                    ])
            index += 1

    def _apply_axes(self, axes, allow_labels):
        """Apply optional labels, bounds, tick spacing, and number formats."""
        from matplotlib.ticker import FormatStrFormatter, MultipleLocator

        for axis in ('x', 'y'):
            if self.sources[f'{axis}_scale'] != 'builtin':
                getattr(axes, f'set_{axis}scale')(self[f'{axis}_scale'])
            label = self[f'{axis}_label']
            limits = self[f'{axis}_limits']
            axis_object = getattr(axes, f'{axis}axis')
            if allow_labels and label is not None:
                getattr(axes, f'set_{axis}label')(label)
            if limits is not None:
                getattr(axes, f'set_{axis}lim')(limits)
            for which in ('major', 'minor'):
                interval = self[f'{axis}_{which}_locator']
                if interval is not None:
                    getattr(axis_object, f'set_{which}_locator')(
                        MultipleLocator(interval)
                    )
            if self['number_format'] is not None:
                axis_object.set_major_formatter(
                    FormatStrFormatter(self['number_format'])
                )


def load_plot_config(overrides=None, *, launch_dir=None, home=None,
                     module_defaults=None):
    """Resolve settings once; subsequent working-directory changes have no effect.

    Missing automatic files are skipped. A missing explicitly requested file
    raises ``FileNotFoundError``. Relative project paths use ``launch_dir``.
    """
    overrides = {} if overrides is None else dict(overrides)
    launch = (
        Path.cwd().resolve() if launch_dir is None
        else Path(launch_dir).expanduser().resolve()
    )
    values = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in DEFAULTS.items()
    }
    config = PlotConfig(
        MappingProxyType(values),
        MappingProxyType({key: 'builtin' for key in values}),
        (), launch,
    )
    config = config.with_overrides(module_defaults or {}, 'module default')
    paths = []
    global_file = (
        (Path.home() if home is None else Path(home)).expanduser() / '.vaspkit'
    )
    if global_file.is_file():
        paths.append((global_file, True))
    filename = overrides.get('plot_config_file')
    if filename is not None and str(filename).strip().lower() not in (
        '', 'none', 'null'
    ):
        project = Path(filename).expanduser()
        project = project if project.is_absolute() else launch / project
        if not project.is_file():
            raise FileNotFoundError(
                f'Explicit plot configuration does not exist: {project}'
            )
    else:
        project = _discover_project_plot_file(launch)
    if project.is_file():
        paths.append((project, False))
    loaded = []
    for path, is_global in paths:
        path = path.resolve()
        config = config.with_overrides(
            read_plot_file(path, global_vaspkit=is_global), str(path)
        )
        loaded.append(str(path))
    config = PlotConfig(config.values, config.sources, tuple(loaded), launch)
    config = config.with_overrides(overrides)
    return _resolve_style_presets(config)


def _resolve_style_presets(config):
    """Expand a selected preset beneath all file and explicit style settings."""
    values = dict(config.values)
    sources = dict(config.sources)
    for key, source in list(sources.items()):
        if source.startswith(('preset:', 'palette:')):
            value = DEFAULTS[key]
            values[key] = tuple(value) if isinstance(value, list) else value
            sources[key] = 'builtin'
    for key, value in PRESETS[values['plot_preset']].items():
        if sources[key] in ('builtin', 'module default'):
            values[key] = tuple(value) if isinstance(value, list) else value
            sources[key] = 'preset:' + values['plot_preset']
    if sources['color_palette'] != 'builtin':
        palette_name = values['color_palette']
        if palette_name in PALETTES:
            palette = PALETTES[palette_name]
        else:
            from matplotlib import colormaps
            from matplotlib.colors import to_hex

            color_map = colormaps[palette_name]
            size = values['palette_size']
            palette = [
                to_hex(color_map(index / max(size - 1, 1)))
                for index in range(size)
            ]
        for key in ('line_colors', 'marker_colors'):
            if sources[key] == 'builtin':
                values[key] = tuple(palette)
                sources[key] = 'palette:' + values['color_palette']
    return PlotConfig(
        MappingProxyType(values), MappingProxyType(sources),
        config.files, config.launch_dir,
    )


def legacy_layout_defaults(layout):
    """Map legacy layout settings without changing semantic role colors."""
    mapping = {
        'font_sans_serif': None,
        'axis_label_fontsize': 'label_font_size',
        'font.size': 'global_font_size',
        'font.family': 'font_family',
        'axes.labelsize': 'label_font_size',
        'legend.fontsize': 'legend_font_size',
        'figure.dpi': 'figure_dpi',
    }
    result = {}
    for key, value in layout.items():
        target = mapping.get(key, ALIASES.get(key, key))
        if target in DEFAULTS:
            result[target] = value
    size = layout.get('fig_size_single')
    if size is not None:
        result.update(figure_width=size[0], figure_height=size[1])
    return result


def contour_options(config):
    """Translate common contour settings into Matplotlib keyword arguments."""
    result = {'cmap': config['color_map'], 'levels': config['contour_levels']}
    if config['contour_limits'] is not None:
        result.update(
            vmin=config['contour_limits'][0], vmax=config['contour_limits'][1]
        )
    return result


def colorbar_options(config):
    """Translate colorbar settings into Matplotlib keyword arguments."""
    return {
        'shrink': config['colorbar_shrink'],
        'orientation': config['colorbar_orientation'],
    }
