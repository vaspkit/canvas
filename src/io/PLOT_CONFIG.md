# Shared plotting configuration

All 16 plotting modules use `canvas.io.plot_config` and the shared adapters in
`canvas.io.plot_runtime`: anharmonic, crystor, eos, gsfe, mc, md, neb, phonon,
qha, relax, soec, sscha, tensile, toec, train, and unfolding.

The adapters retain public constructors, method signatures, functional entry
points, return types, and calculation routines. They isolate legacy Matplotlib
rcParams changes inside contexts; no Matplotlib function is monkey-patched.
Module-specific scientific annotations, data transformations, multi-panel
layouts, and physical reference lines remain in their original modules.

## Loading and precedence

A plotter instance captures a snapshot at construction. Standalone functions,
static methods, and class methods load a snapshot at their outermost call.
Nested plotting calls share that snapshot. A later change of working directory
cannot change an existing object's input-file resolution.

Settings are resolved in this order, from lower to higher priority:

1. Shared built-in defaults and legacy module defaults.
2. The selected named preset, for settings not explicitly supplied in a file.
3. `~/.vaspkit` plotting settings.
4. The launch-directory `PLOT.in`, or an explicit `plot_config_file` replacing it.
5. Explicit program arguments, including legacy `dpi`, `figsize`, and `cmap`.

The selected `plot_preset` is itself resolved using file and explicit-argument
precedence. An explicit missing configuration file raises `FileNotFoundError`;
missing automatic files are skipped. File modifications affect new objects or
new standalone calls. Source-code changes take effect after restarting Python;
running calculations do not hot-reload source files.

Existing plotting signatures are unchanged. To use a custom file without a
`plot_config_file` argument in an old plotting signature, assign a snapshot:

```python
from canvas.io.plot_config import load_plot_config
from canvas.eos.plotter import EOSPlotter

plotter = EOSPlotter(result)
plotter.plot_config = load_plot_config({
    'plot_config_file': 'my_plot_settings.in',
    'plot_preset': 'paper',
})
plotter.plot_eos()
```

An explicitly supplied output filename keeps its suffix. For example,
`plot_eos(output_filename='chosen.svg')` writes SVG, even with PNG configured.
Configured `figure_format` applies to generated default names and extensionless
names. This preserves the existing filename API. Engines that explicitly pass a
filename also retain that suffix. Supply the desired suffix in that case.
Returned paths and printed save destinations describe the actual saved files.

## Names and parsing

Canonical names use snake_case. Compatibility aliases include:

| Canonical | Accepted aliases |
| --- | --- |
| `color_map` | `colormap` |
| `figure_dpi` | `dpi`, `plot_dpi` |
| `global_font_size` | `global_fontsize` |
| `label_font_size` | `label_fontsize`, `axis_label_fontsize` |
| `legend_font_size` | `legend_fontsize` |
| `title_font_size` | `title_fontsize` |
| `tick_font_size` | `tick_fontsize` |
| `figure_width`, `figure_height` | `plot_width`, `plot_height` |
| `figure_format` | `plot_format` |
| `contour_levels` | `levels` |

Lookups accept aliases; `values`, `sources`, and `manifest()` use canonical keys.
Repeated keys, including aliases of one key, emit a warning and use the last
value. Quoted strings preserve case. Quoted hexadecimal colors retain `#`.
Lists may span multiple lines, and comments are allowed outside quotes.
Values are parsed as data with `ast.literal_eval`, never executed.

Booleans accept `.TRUE.`, `.FALSE.`, `T`, `F`, `true`, `false`, and Python
booleans. Historical VASPKIT false misspellings warn and remain accepted.
Unrelated `~/.vaspkit` settings are ignored. Its workflow switches (`auto_plot`,
`plot_summary`) and physical axis labels are not imported into CANVAS.
Unsupported project-file keys warn. Invalid settings include source-line errors.

## Presets and palettes

Built-in `plot_preset` choices are `default`, `paper`, `presentation`, and
`grayscale`. Users can save arbitrary combinations in their own configuration
files. `PRESETS` is the single registry for additional built-in presets.
File and explicit settings override individual preset entries.

`line_colors` and `marker_colors` default to the same 20-color palette. Values
cycle when there are more series than entries. A one-element line-width,
line-style, or alpha list broadcasts by cycling.

`color_palette` accepts `default`, `colorblind`, `grayscale`, or an installed
Matplotlib colormap name. A colormap palette is sampled at `palette_size`
positions (default 20). Explicit color lists override palette-generated lists.

```ini
plot_preset = 'paper'
color_palette = 'colorblind'
figure_dpi = 300
```

```ini
color_palette = 'viridis'
palette_size = 24
```

`color_map` controls scalar-colored images, heatmaps, and scatter plots, whereas
`color_palette` controls categorical curve/marker colors. They are independent.
Explicit categorical line colors are matched by curve label within a figure so
repeated labels use the same color across panels. Unlabelled lines use their
local index. This is not an automatic chemical-element ontology: plotters must
provide consistent labels. Built-in line defaults retain module-specific
semantic styles; shared color cycles apply to curves without explicit colors.

Markers follow their line color unless `marker_colors` is explicitly provided
or `marker_follow_line` is disabled. Native fat-band scatter areas retain their
relative weights when applying `marker_sizes`; the configured area acts as a
scale relative to the default area of 16 points squared. Scalar-mapped scatter
plots retain their numerical color arrays and scientific size data.

## Common settings

| Group | Settings |
| --- | --- |
| Output | `figure_format`, `figure_dpi`, `transparent_background`, `save_bbox`, `save_pad_inches` |
| Size | `figure_width`, `figure_height`, `set_tight_layout` |
| Fonts | `font_family`, `global_font_size`, `label_font_size`, `title_font_size`, `tick_font_size`, `legend_font_size` |
| Curves | `line_colors`, `line_styles`, `line_widths`, `line_alpha` |
| Markers | `marker_symbols`, `marker_colors`, `marker_sizes`, `marker_alpha`, `marker_scale`, `marker_follow_line` |
| Axes | `x_label`, `y_label`, `x_limits`, `y_limits`, `x_scale`, `y_scale`, major/minor locators, `number_format` |
| Legend | `show_legend`, `legend_location`, `legend_columns`, `legend_frame` |
| Grid | `show_grid`, `grid_color`, `grid_style`, `grid_width`, `grid_alpha` |
| Scalar colors | `color_map`, `contour_levels`, `contour_limits` |
| Colorbar | `display_colorbar`, `colorbar_shrink`, `colorbar_orientation` |

Widths and heights use inches. Marker areas use points squared. DPI controls
raster resolution and rasterized artists in vector files; vector curves are not
pixel-resolution limited. Axis scales accept `linear`, `log`, and `symlog`.
`save_bbox=None` disables tight bounding-box cropping. Unsupported physical
ranges remain the caller's responsibility, for example a log axis with
nonpositive measurements.

Default layouts remain module-specific unless a width/height or a size-bearing
preset is configured. Explicit method `figsize` wins over file sizes. Colorbar
orientation and shrink settings apply where a colorbar is constructed; a
preallocated vertical colorbar axis is replaced when horizontal orientation is
requested. Colorbar labels retain their physical meaning.

`contour_levels` is forwarded to contour-producing APIs that expose a compatible
level argument, including GSFE. It does not turn an image or Gouraud surface
into a contour plot. `fill_areas` is reserved for plotters that know the physical
boundaries to fill; it does not fill every line automatically. `auto_plot` and
`plot_summary` remain workflow controls implemented by the MD engine; manually
calling a plotting method is an explicit request to draw it.

## Adapter contract for future plotters

### Independent property files

Every task saves independent property figures by default:

```ini
separate_figures = .TRUE.
figure_format = 'pdf'
figure_width = 8.0
figure_height = 5.0
figure_dpi = 300
```

The same `PLOT.in` controls every exported property. For example, an EOS call
with `eos.pdf` as its filename produces `eos_energy_volume.pdf` and
`eos_pressure_volume.pdf`. A QHA summary produces separate volume, expansion,
heat-capacity, bulk-modulus, and Gruneisen figures. A single-property plot
retains its requested filename. Explicit filenames retain their suffix; set
`figure_format` to change automatically generated default suffixes.

Comparative curves representing one property stay together. Colorbars and
secondary unit axes stay with their data; segmented unfolding KDOS paths
remain one spectrum. Energy and temperature, RDF and coordination, and volume
and thermal expansion are independent properties even when a legacy renderer
constructs them using twin axes.

Legacy plotting method names, arguments, and return types are retained. A
method returning a path returns the first exported path; the shared exporter
prints all actual paths. `save_plot` also records them in the original figure's
`_canvas_saved_paths` tuple. MD plot manifests record the real individual files.
To request the original combined layout explicitly, set
`separate_figures = .FALSE.`. Previously generated combined files are not
deleted automatically.

When implementing a renderer, use
`property_axes('stable_property_name', axes)` from `canvas.io.plot_export` to
name each property. Pass several axes to that helper when they belong to the
same property, such as reciprocal-path segments and alternative frequency
units. Distinct properties must have distinct names. The exporter copies
artists for independent layout; it does not recompute or change scientific
arrays and does not modify the original figure's axes.

Classes use `@configured_plotter`; standalone entry points use
`@configured_plot`. Use `save_plot(figure, path, ...)` for saving and
`add_colorbar(figure, mappable, ...)` for colorbar construction. These are shared
operations, not copies of a settings dictionary. Adding handling for common
artist settings requires changing the shared layer, not each plotter.

The existing `LAYOUT_CONFIG` exports remain for API compatibility and local
scientific layout/annotation defaults. They no longer parse independent user
configuration files. New common settings belong in `plot_config.py`; new
physical plot types still require their corresponding module's data contract.
MD-specific selection, analysis, and plot manifests remain in the MD module.
MD stores its resolved configuration and sources in `<prefix>_plots.json`.

### Publication columns

Choose `plot_preset = 'paper_single'` for 3.5 × 2.6 inches or
`plot_preset = 'paper_double'` for 7.2 × 3.8 inches. Both presets default
to 600 DPI, use a colorblind palette and embed TrueType fonts in PDFs.
They remove titles from the figure so that captions can be placed in the
manuscript. Dense mesh layers can be rasterized while axes and text remain
vector. Use a larger page or `save_bbox = 'tight'` if long labels cannot fit.

Current-directory and explicitly selected plot files use the normal
configuration precedence. An explicit `figure_dpi` or figure size can
override a preset. Use the `replot` request with saved data to change the
style without recomputing physical quantities.
