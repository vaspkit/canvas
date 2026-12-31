"""Portable numerical data for already rendered CANVAS properties."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np


_RECORDS = ContextVar('canvas_plot_records', default=None)


@contextmanager
def record_outputs(*, archive_plots=True):
    """Collect plot artifacts and calculation results during one execution."""
    records = {'plots': [], 'tasks': [], '_arrays': {}, '_archive_plots': archive_plots}
    token = _RECORDS.set(records)
    try:
        yield records
    finally:
        _RECORDS.reset(token)


@contextmanager
def result_receipt(path, **metadata):
    """Publish one receipt around a CLI or programmatic calculation."""
    if not path or _RECORDS.get() is not None:
        yield
        return
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != '.json':
        raise ValueError('Calculation receipt must have a .json extension')
    with record_outputs() as records:
        try:
            yield
        except Exception as exc:
            write_receipt(path, records, status='failed', error=str(exc), **metadata)
            raise
        write_receipt(path, records, status='succeeded', **metadata)


def task_files(params):
    """Snapshot files owned by this task's declared output paths."""
    if _RECORDS.get() is None:
        return {}
    paths = set()
    if isinstance(params.get('output_prefix'), (str, Path)) and params['output_prefix']:
        prefix = Path(params['output_prefix']).expanduser()
        if prefix.parent.is_dir():
            paths.update(path for path in prefix.parent.iterdir()
                         if path.name.startswith(prefix.name + '_'))
    for key, value in params.items():
        if not isinstance(value, (str, Path)) or not value:
            continue
        if key.startswith('output_') or key == 'final_structure':
            path = Path(value).expanduser()
            if path.is_dir() and key in ('output_dir', 'output_directory'):
                paths.update(path.rglob('*'))
            else:
                paths.add(path)
    return {str(path.resolve()): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in paths if path.is_file()}


def record_task(task, result, files=(), *, delivery=None):
    """Index scalar results and preserve numerical result arrays in a sidecar."""
    _record_assessed(task, result, files, delivery=delivery)


def _record_assessed(task, result, files, *, delivery=None, science=None):
    records = _RECORDS.get()
    if records is None:
        return
    fields = result if isinstance(result, dict) else getattr(result, '__dict__', {})
    values, arrays, omitted = {}, {}, {}
    for key, value in fields.items():
        if key.startswith('_'):
            continue
        if isinstance(value, np.ndarray) and not value.dtype.hasobject:
            array_key = f'{len(records["tasks"])}_{key}'
            records['_arrays'][array_key] = value.copy()
            arrays[key] = {'shape': list(value.shape), 'dtype': value.dtype.name,
                           'key': array_key}
        else:
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not np.isfinite(value):
                omitted[key] = "nonfinite scalar"
                value = None
            if value is None or type(value) in (str, bool, int, float):
                values[key] = value
            else:
                omitted[key] = f"{type(value).__name__} outside scalar/array summary"
    if task in ("soec", "elastic", "elasticity", "c_ij"):
        outputs = getattr(result, "directional_files", ())
        files = set(files).union(str(path.resolve()) for path in outputs)
    row = {'task': task, 'scalars': values, 'arrays': arrays, 'files': sorted(files)}
    if delivery is not None:
        row["solve_status"] = "completed"
        row["delivery"] = dict(delivery)
    if omitted:
        row["omitted_fields"] = omitted
    if science is None:
        from canvas.io.result_diagnostics import diagnostic

        science = diagnostic(task, fields)
    if science is not None:
        row['scientific_diagnostic'] = science
    if task in ('single_point', 'sp', 'energy', 'forces'):
        row['units'] = {'energy': 'eV', 'forces': 'eV/angstrom', 'stress': 'eV/angstrom^3'}
    if task == 'eos':
        row['units'] = {'e0_ev': 'eV', 'v0_ang3': 'angstrom^3', 'b0_gpa': 'GPa',
                        'rmse_ev': 'eV', 'raw_volumes': 'angstrom^3', 'raw_energies': 'eV'}
    if task == 'neb':
        row['units'] = {'forward_barrier': 'eV', 'reverse_barrier': 'eV',
                        'reaction_energy': 'eV'}
    if task == 'qha':
        row['units'] = {'temperatures': 'K', 'raw_volumes': 'angstrom^3',
                        'v0_t': 'angstrom^3', 'cp': 'J/mol-cell/K',
                        'cv': 'J/mol-cell/K'}
    if task == 'phonon':
        row['units'] = {'bands': 'THz', 'dos_omega': 'THz',
                        'q_coords_frac': 'fractional', 'q_coords_cart': '1/angstrom',
                        'q_path_dist': '1/angstrom'}
        row["units"].update(velocities="m/s", temperature_k="K", zpe_ev="eV",
                            total_dos="1/THz", pdos_atoms="1/THz")
    if task == "qha":
        row["units"].update(alpha_v="1/K", alpha_l="1/K", b_t="GPa", b_s="GPa",
                            gamma="1", helmholtz_f="eV", gibbs_g="eV",
                            raw_e_cold="eV", fv_surface="eV")
    if task == 'relax':
        row['units'] = {'final_energy': 'eV', 'final_fmax': 'eV/angstrom',
                        'final_cell_residual': values.get('cell_residual_unit')}
    from canvas.io.plot_metadata import quantity_metadata

    declared = fields.get("units")
    if isinstance(declared, dict):
        row.setdefault("units", {}).update(
            {k: v for k, v in declared.items() if isinstance(v, str)}
        )
    row["quantity_metadata"] = quantity_metadata(task, fields, row.get("units", {}))
    records['tasks'].append(row)


def _record_potential(info):
    """Attach preflight metadata without changing the task return value."""
    records = _RECORDS.get()
    if records is not None and info is not None:
        records["tasks"][-1]["potential"] = info


def _write_array_generation(path, suffix, arrays):
    """Finish a unique sidecar before publishing any JSON reference to it."""
    sidecar = path.with_suffix(f".{uuid4().hex}.{suffix}.npz")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    return sidecar


def receipt_data(records, path=None):
    """Expose results and, when requested, publish their numerical sidecar."""
    from canvas.io.json_files import digest_file

    payload = {key: value for key, value in records.items() if not key.startswith("_")}
    if path is None:
        return payload
    directory = Path(path).resolve().parent
    payload["plots"] = [
        {key: os.path.relpath(value, directory)
         if key in ("file", "data", "arrays") else value
         for key, value in row.items()}
        for row in records["plots"]
    ]
    payload["tasks"] = [
        dict(row, files=[os.path.relpath(name, directory) for name in row["files"]])
        for row in records["tasks"]
    ]
    if payload["plots"] and payload["tasks"]:
        from canvas.io.plot_metadata import metadata_digest

        payload["tasks_sha256"] = metadata_digest({"tasks": payload["tasks"]})
    if records["_arrays"]:
        sidecar = _write_array_generation(Path(path), "results", records["_arrays"])
        payload["array_file"] = sidecar.name
        payload["array_sha256"] = digest_file(sidecar)
    return payload


def write_receipt(path, records, **status):
    """Write an atomic JSON receipt referencing its numerical NPZ sidecar."""
    from canvas.io.json_files import atomic_write

    atomic_write(path, dict(receipt_data(records, path), result_version=1, **status))


def _style(artist):
    return dict(label=artist.get_label(), alpha=artist.get_alpha(),
                zorder=artist.get_zorder(), visible=artist.get_visible(),
                rasterized=artist.get_rasterized())


def _mapped(artist, put):
    norm = artist.norm
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm

    if type(norm) not in (Normalize, LogNorm, TwoSlopeNorm):
        raise ValueError(f'Unsupported plot normalization {type(norm).__name__}')
    data = dict(array=put(artist.get_array()), cmap=artist.get_cmap().name,
                norm=type(norm).__name__, limits=list(artist.get_clim()))
    if isinstance(norm, TwoSlopeNorm):
        data['center'] = norm.vcenter
    colorbar = artist.colorbar
    if colorbar is not None:
        axis = colorbar.ax
        data['colorbar'] = dict(
            orientation=colorbar.orientation, visible=axis.get_visible(),
            position=list(axis.get_position().bounds),
            label=axis.get_xlabel() if colorbar.orientation == 'horizontal'
            else axis.get_ylabel(),
        )
    return data


def _transform_name(artist, axis):
    transform = artist.get_transform()
    for name, candidate in (
        ('axes', axis.transAxes), ('data', axis.transData),
        ('horizontal', axis.get_yaxis_transform()),
        ('vertical', axis.get_xaxis_transform()),
    ):
        if transform == candidate:
            return name
    return 'data'


def _collection(artist, put):
    from matplotlib.collections import (
        LineCollection, PathCollection, PolyCollection, QuadMesh,
    )
    from matplotlib.contour import QuadContourSet
    from matplotlib.quiver import Quiver
    from mpl_toolkits.mplot3d.art3d import Path3DCollection, Poly3DCollection

    record = _style(artist)
    if isinstance(artist, Poly3DCollection):
        # Matplotlib retains the unprojected vertices in either representation.
        if hasattr(artist, '_faces'):
            faces = artist._faces
        else:
            faces = [artist._vec[:3, section].T for section in artist._segslices]
        return dict(record, kind='surface', vertices=put(faces),
                    colors=put(artist._facecolor3d),
                    mapped=_mapped(artist, put) if artist.get_array() is not None else None)
    if isinstance(artist, QuadMesh):
        return dict(record, kind='mesh', coordinates=put(artist.get_coordinates()),
                    shading=artist._shading, mapped=_mapped(artist, put))
    if isinstance(artist, QuadContourSet):
        grid = getattr(artist, '_canvas_grid', ())
        return dict(record, kind='contour', filled=artist.filled,
                    paths=[_path(path, put) for path in artist.get_paths()],
                    grid=[put(array) for array in grid],
                    colors=put(artist.get_facecolors() if artist.filled
                               else artist.get_edgecolors()),
                    widths=put(artist.get_linewidths()))
    if isinstance(artist, Quiver):
        u = np.ma.array(artist.U, mask=artist.Umask)
        v = np.ma.array(artist.V, mask=artist.Umask)
        return dict(record, kind='quiver', x=put(artist.X), y=put(artist.Y),
                    u=put(u), v=put(v), angles=artist.angles, scale=artist.scale,
                    scale_units=artist.scale_units, width=artist.width,
                    units=artist.units, pivot=artist.pivot,
                    headwidth=artist.headwidth, headlength=artist.headlength,
                    headaxislength=artist.headaxislength,
                    minshaft=artist.minshaft, minlength=artist.minlength,
                    colors=put(artist.get_facecolors()),
                    mapped=_mapped(artist, put) if artist.get_array() is not None else None)
    if isinstance(artist, Path3DCollection):
        return dict(
            record, kind="scatter3d", xyz=[put(axis) for axis in artist._offsets3d],
            sizes=put(artist._sizes3d), widths=put(artist._linewidths3d),
            paths=[_path(path, put) for path in artist.get_paths()],
            colors=put(PathCollection.get_facecolor(artist)),
            edges=put(PathCollection.get_edgecolor(artist)),
            depthshade=artist.get_depthshade(),
            mapped=_mapped(artist, put) if artist.get_array() is not None else None,
        )
    if isinstance(artist, PathCollection):
        return dict(record, kind='scatter', xy=put(artist.get_offsets()),
                    sizes=put(artist.get_sizes()), widths=put(artist.get_linewidths()),
                    paths=[_path(path, put) for path in artist.get_paths()],
                    colors=put(artist.get_facecolors()), edges=put(artist.get_edgecolors()),
                    mapped=_mapped(artist, put) if artist.get_array() is not None else None)
    if isinstance(artist, (LineCollection, PolyCollection)):
        return dict(record, kind='paths', filled=isinstance(artist, PolyCollection),
                    paths=[_path(path, put) for path in artist.get_paths()],
                    colors=put(artist.get_facecolors()), edges=put(artist.get_edgecolors()),
                    widths=put(artist.get_linewidths()),
                    mapped=_mapped(artist, put) if artist.get_array() is not None else None)
    raise ValueError(f'Unsupported plot collection {type(artist).__name__}')


def _path(path, put):
    return [put(path.vertices), None if path.codes is None else put(path.codes)]


def _axis_data(axis, put):
    import matplotlib
    from matplotlib.patches import Polygon, Rectangle
    from matplotlib.text import Annotation

    artists = []
    for line in axis.lines:
        coords = (line.get_data_3d() if hasattr(line, 'get_data_3d')
                  else (line.get_xdata(orig=False), line.get_ydata(orig=False)))
        marker = getattr(line, '_canvas_original_marker', line.get_marker())
        artists.append(dict(_style(line), kind='line', coordinates=[put(x) for x in coords],
                            transform=_transform_name(line, axis),
                            color=line.get_color(), linestyle=line.get_linestyle(),
                            linewidth=line.get_linewidth(), drawstyle=line.get_drawstyle(),
                            marker=marker,
                            markersize=line.get_markersize(),
                            markerfacecolor=line.get_markerfacecolor(),
                            markeredgecolor=line.get_markeredgecolor(),
                            markeredgewidth=line.get_markeredgewidth()))
    artists.extend(_collection(artist, put) for artist in axis.collections
                   if not getattr(artist, '_canvas_style_marker', False))
    for artist in axis.images:
        artists.append(dict(_style(artist), kind='image', mapped=_mapped(artist, put),
                            extent=list(artist.get_extent()), origin=artist.origin,
                            interpolation=artist.get_interpolation(),
                            interpolation_stage=getattr(
                                artist, 'get_interpolation_stage', lambda: 'data')(),
                            resample=artist.get_resample(),
                            filternorm=artist.get_filternorm(),
                            filterrad=artist.get_filterrad(),
                            native_legacy_agg=tuple(map(int,
                                matplotlib.__version__.split('.')[:2])) < (3, 11)))
    for patch in axis.patches:
        if not isinstance(patch, (Rectangle, Polygon)):
            raise ValueError(f'Unsupported plot patch {type(patch).__name__}')
        vertices = patch.get_patch_transform().transform(patch.get_path().vertices)
        artists.append(dict(_style(patch), kind='polygon', vertices=put(vertices),
                            transform=_transform_name_for_patch(patch, axis),
                            facecolor=patch.get_facecolor(), edgecolor=patch.get_edgecolor(),
                            linewidth=patch.get_linewidth(), linestyle=patch.get_linestyle()))
    for text in axis.texts:
        data = dict(kind='text', text=text.get_text(), position=list(text.get_position()),
                    color=text.get_color(), fontsize=text.get_fontsize(),
                    fontweight=text.get_fontweight(),
                    clip_on=text.get_clip_on(),
                    ha=text.get_ha(), va=text.get_va(), rotation=text.get_rotation(),
                    transform=_transform_name(text, axis))
        if isinstance(text, Annotation) and text.xycoords in ('data', 'axes fraction'):
            data.update(anchor=list(text.xy), xycoords=text.xycoords,
                        textcoords=getattr(text, 'anncoords', text.xycoords))
            arrow = text.arrow_patch
            if arrow is not None:
                data['arrow'] = dict(arrowstyle='->', color=arrow.get_edgecolor(),
                                     linewidth=arrow.get_linewidth())
        artists.append(data)
    record = dict(
        position=list(axis.get_position().bounds), title=axis.get_title(),
        xlabel=axis.get_xlabel(), ylabel=axis.get_ylabel(),
        xlim=list(axis.get_xlim()), ylim=list(axis.get_ylim()),
        xscale=axis.get_xscale(), yscale=axis.get_yscale(),
        aspect=axis.get_aspect(), axison=axis.axison,
        property=getattr(axis, '_canvas_property', None), artists=artists,
        yside=axis.yaxis.get_label_position(),
        xvisible=axis.xaxis.get_visible(), yvisible=axis.yaxis.get_visible(),
    )
    for name in ('x', 'y'):
        from matplotlib.category import StrCategoryLocator
        from matplotlib.ticker import FixedLocator

        coordinate = getattr(axis, f'{name}axis')
        grid = next((line for line in coordinate.get_gridlines() if line.get_visible()), None)
        if grid is not None:
            record[f'{name}grid'] = dict(color=grid.get_color(), alpha=grid.get_alpha(),
                                        linestyle=grid.get_linestyle(),
                                        linewidth=grid.get_linewidth())
        # Categorical positions are numeric in archived artists. Save their
        # labels explicitly or a replay loses the original species/group names.
        if isinstance(coordinate.get_major_locator(),
                      (FixedLocator, StrCategoryLocator)):
            record[f'{name}ticks'] = list(coordinate.get_majorticklocs())
            labels = [label.get_text() for label in coordinate.get_ticklabels()]
            record[f'{name}labels'] = labels
            if len(record[f'{name}labels']) != len(record[f'{name}ticks']):
                record.pop(f'{name}labels')
    if axis.name == 'polar':
        record['polar'] = dict(labels=getattr(axis, '_canvas_polar_labels', []),
                               angle=axis.get_rlabel_position())
    if axis.name == '3d':
        record['view'] = dict(elev=axis.elev, azim=axis.azim,
                              zlim=list(axis.get_zlim()), zlabel=axis.get_zlabel(),
                              aspect=list(axis.get_box_aspect()),
                              ortho=np.isinf(axis._focal_length),
                              axis_on=axis._axis3don)
        legend = axis.get_legend()
        if legend is not None:
            record['view']['legend'] = [
                dict(color=handle.get_markerfacecolor(), text=label.get_text())
                for handle, label in zip(legend.legend_handles, legend.get_texts())
                if hasattr(handle, 'get_markerfacecolor')
            ]
    from canvas.io.plot_metadata import axis_unit

    labels = {"x": record["xlabel"], "y": record["ylabel"]}
    if axis.name == "3d":
        labels["z"] = record["view"]["zlabel"]
    record["axis_units"] = {key: axis_unit(text) for key, text in labels.items()}
    legend = axis.get_legend()
    record["legend_labels"] = ([text.get_text() for text in legend.get_texts()]
                               if legend is not None else None)
    return record


def _transform_name_for_patch(patch, axis):
    for name, transform in (
        ('axes', axis.transAxes), ('horizontal', axis.get_yaxis_transform()),
        ('vertical', axis.get_xaxis_transform()),
    ):
        if patch.get_data_transform() == transform:
            return name
    return 'data'


def archive_enabled(enabled=False):
    """Check whether this execution publishes a plot manifest."""
    records = _RECORDS.get()
    return enabled or (records is not None and records["_archive_plots"])


def save_plot_data(figure, output, enabled=False):
    """Archive visible scientific artists and reference arrays in an NPZ file."""
    records = _RECORDS.get()
    if records is None and not enabled:
        return
    output = Path(output).resolve()
    if not enabled and not records['_archive_plots']:
        records['plots'].append({'file': str(output)})
        return
    path = output.with_suffix(output.suffix + '.plot.json')
    from canvas.io.json_files import atomic_write, digest_file

    arrays = {}
    samples = {}

    def put(value):
        if value is None:
            return None
        array = np.asanyarray(value)
        if np.ma.isMaskedArray(array) and np.ma.is_masked(array):
            array = array.astype(float).filled(np.nan)
        if array.dtype.hasobject:
            raise ValueError('Object arrays cannot be saved as scientific plot data')
        key = f'a{len(arrays)}'
        arrays[key] = np.asarray(array)
        mask = None
        if np.issubdtype(array.dtype, np.inexact):
            missing = ~np.isfinite(arrays[key])
            if np.any(missing):
                mask = key + "_missing"
                arrays[mask] = missing
        samples[key] = dict(shape=list(array.shape), missing_mask=mask)
        return key

    entry = {'file': str(output)}
    try:
        axes = [_axis_data(axis, put) for axis in figure.axes
                if axis.get_visible() and getattr(axis, '_colorbar', None) is None]
        title = figure._suptitle.get_text() if figure._suptitle else None
        scene = dict(plot_data_version=1, size=list(figure.get_size_inches()),
                     axes=axes, title=title, preserve_axes_positions=True,
                     samples=samples, sampling="rendered artist coordinates")
        for axis in axes:
            for artist in axis["artists"]:
                if artist["kind"] == "line":
                    artist["interpolation"] = (None if artist["linestyle"] == "None"
                                               else artist["drawstyle"])
                elif artist["kind"] == "mesh":
                    artist["interpolation"] = artist["shading"]
        if figure._suptitle is not None:
            scene['title_position'] = list(figure._suptitle.get_position())
            scene['title_fontsize'] = figure._suptitle.get_fontsize()
            scene['title_fontweight'] = figure._suptitle.get_fontweight()
        scene = json.loads(json.dumps(scene, allow_nan=False, default=_json_scalar))
        arrays_path = _write_array_generation(path, "plot", arrays)
        scene.update(arrays=arrays_path.name, arrays_sha256=digest_file(arrays_path))
        from canvas.io.plot_metadata import metadata_digest

        scene["metadata_sha256"] = metadata_digest(scene)
        atomic_write(path, scene)
        entry.update(data_sha256=digest_file(path), arrays_sha256=scene["arrays_sha256"])
        entry['data'] = str(path)
        entry['arrays'] = str(arrays_path)
    except (TypeError, ValueError) as exc:
        entry['unavailable'] = str(exc)
        entry['data'] = str(path)
        atomic_write(path, dict(plot_data_version=1, unavailable=str(exc)))
        import warnings

        warnings.warn(f'Plot data unavailable for {output.name}: {exc}', stacklevel=2)
    if records is not None:
        records['plots'].append(entry)


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Unsupported plot metadata {type(value).__name__}')


def _restore_mapped(axis, data, get, config):
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm

    color = config['color_map'] if config.sources['color_map'] != 'builtin' else data['cmap']
    low, high = config['contour_limits'] or data['limits']
    norms = {'Normalize': Normalize, 'LogNorm': LogNorm, 'TwoSlopeNorm': TwoSlopeNorm}
    arguments = {'vcenter': data['center']} if data['norm'] == 'TwoSlopeNorm' else {}
    norm = norms[data['norm']](vmin=low, vmax=high, **arguments)
    return dict(cmap=color, norm=norm), get(data['array'])


def _restore_path(value, get):
    from matplotlib.path import Path as ArtistPath

    return ArtistPath(*(get(key) for key in value))


def _draw(axis, data, get, config):
    from matplotlib.collections import PathCollection
    from matplotlib.patches import PathPatch, Polygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    options = {key: data[key] for key in ('label', 'alpha', 'zorder', 'visible', 'rasterized')
               if key in data}
    kind = data['kind']
    transforms = dict(data=axis.transData, axes=axis.transAxes,
                      horizontal=axis.get_yaxis_transform(),
                      vertical=axis.get_xaxis_transform())
    transform = transforms[data.get('transform', 'data')]
    mapped = data.get('mapped')
    if mapped is not None:
        mapping, scalar = _restore_mapped(axis, mapped, get, config)
    artist = None
    if kind == 'line':
        fields = ('color', 'linestyle', 'linewidth', 'drawstyle', 'marker',
                  'markersize', 'markerfacecolor', 'markeredgecolor')
        if len(data['coordinates']) == 2:
            options['transform'] = transform
        if 'markeredgewidth' in data:
            options['markeredgewidth'] = data['markeredgewidth']
        axis.plot(*(get(key) for key in data['coordinates']), **options,
                  **{key: data[key] for key in fields})
    elif kind == 'scatter3d':
        sizes = get(data['sizes'])
        style = dict(facecolors=get(data['colors'])) if mapped is None else {
            'c': np.ma.masked_invalid(scalar), **mapping,
        }
        artist = axis.scatter(
            *(get(key) for key in data['xyz']), s=sizes,
            linewidths=get(data['widths']), edgecolors=get(data['edges']),
            depthshade=data['depthshade'], **style, **options,
        )
        artist.set_paths([_restore_path(path, get) for path in data['paths']])
    elif kind == 'scatter':
        if axis.name == "3d":
            raise ValueError("This legacy scatter archive has no Cartesian z coordinates.")
        positions = get(data['xy'])
        sizes = get(data['sizes'])
        if config.sources['marker_sizes'] == 'builtin':
            sizes = sizes * config['marker_scale'] if mapped is not None else sizes
        artist = PathCollection(
            [_restore_path(path, get) for path in data['paths']], sizes=sizes,
            offsets=positions, offset_transform=axis.transData,
            facecolors=get(data['colors']), edgecolors=get(data['edges']),
            linewidths=get(data['widths']), **options,
        )
        from matplotlib.transforms import IdentityTransform

        artist.set_transform(IdentityTransform())
        if mapped is not None:
            artist.set(**mapping)
            artist.set_array(np.ma.masked_invalid(scalar))
        axis.add_collection(artist)
    elif kind == 'mesh':
        x, y = np.moveaxis(get(data['coordinates']), -1, 0)
        artist = axis.pcolormesh(x, y, scalar, shading=data['shading'], **mapping, **options)
    elif kind == 'image':
        artist = axis.imshow(scalar, extent=data['extent'], origin=data['origin'],
                             interpolation=data['interpolation'],
                             interpolation_stage=data.get('interpolation_stage'),
                             resample=data.get('resample'),
                             filternorm=data.get('filternorm', True),
                             filterrad=data.get('filterrad', 4.0),
                             **mapping, **options)
    elif kind == 'quiver':
        vectors = [get(data[key]) for key in ('x', 'y', 'u', 'v')]
        if mapped is None:
            mapping = {'color': get(data['colors'])}
        else:
            vectors.append(scalar)
        shape = {key: data[key] for key in (
            'units', 'pivot', 'headwidth', 'headlength', 'headaxislength',
            'minshaft', 'minlength',
        ) if key in data}
        artist = axis.quiver(*vectors, angles=data['angles'], scale=data['scale'],
                             scale_units=data['scale_units'], width=data['width'],
                             **shape, **mapping, **options)
    elif (kind == 'contour' and data['grid']
          and (config.sources['contour_levels'] != 'builtin' or config['contour_limits'])):
        x, y, z = (get(key) for key in data['grid'])
        lower, upper = config['contour_limits'] or (np.nanmin(z), np.nanmax(z))
        levels = np.linspace(lower, upper, config['contour_levels'] + 2)[1:-1]
        colors, widths = get(data['colors']), get(data['widths'])
        options.pop('label', None)
        options.pop('visible', None)
        options.pop('rasterized', None)
        if len(levels) and lower < upper:
            axis.contour(x, y, z, levels=levels, colors=colors[:1],
                         linewidths=widths[:1], **options)
    elif (kind == 'paths' and not data['filled']
          and all(codes is None for _, codes in data['paths'])):
        # Preserve the original open segments. Converting sticks to patches
        # draws a valid picture but discards the re-exportable collection.
        from matplotlib.collections import LineCollection

        artist = LineCollection(
            [get(vertices) for vertices, _ in data['paths']],
            colors=get(data['edges']), linewidths=get(data['widths']),
            transform=transform, **options,
        )
        if mapped is not None:
            artist.set(**mapping)
            artist.set_array(scalar)
        axis.add_collection(artist)
    elif kind in ('contour', 'paths'):
        colors = get(data['colors'])
        edges = get(data['edges']) if 'edges' in data else colors
        widths = get(data['widths'])
        for index, path in enumerate(data['paths']):
            fill = colors[index % len(colors)] if data['filled'] and len(colors) else 'none'
            patch = PathPatch(
                _restore_path(path, get),
                facecolor=fill,
                edgecolor=edges[index % len(edges)] if len(edges) else 'none',
                linewidth=widths[index % len(widths)] if len(widths) else 0.,
                **(options if index == 0 else {**options, 'label': '_nolegend_'}),
            )
            axis.add_patch(patch)
    elif kind == 'surface':
        surface = Poly3DCollection(get(data['vertices']),
                                   facecolors=get(data['colors']), linewidths=0, **options)
        if mapped is not None:
            surface.set(**mapping)
            surface.set_array(scalar)
        axis.add_collection3d(surface)
        artist = surface
    elif kind == 'polygon':
        fields = ('facecolor', 'edgecolor', 'linewidth', 'linestyle')
        axis.add_patch(Polygon(get(data['vertices']), transform=transform, **options,
                               **{key: data[key] for key in fields}))
    elif kind == 'text':
        fields = ('color', 'fontsize', 'ha', 'va', 'rotation')
        text_style = {key: data[key] for key in fields}
        if 'fontweight' in data:
            text_style['fontweight'] = data['fontweight']
        if 'clip_on' in data:
            text_style['clip_on'] = data['clip_on']
        if 'anchor' in data:
            axis.annotate(data['text'], data['anchor'], xytext=data['position'],
                          xycoords=data['xycoords'], textcoords=data['textcoords'],
                          arrowprops=data.get('arrow'), **text_style)
        else:
            draw_text = axis.text2D if axis.name == '3d' else axis.text
            draw_text(*data['position'], data['text'], transform=transform, **text_style)
    else:
        raise ValueError(f'Unknown plot artist {kind!r}')
    if artist is not None and mapped and 'colorbar' in mapped:
        bar = mapped['colorbar']
        visible = (bar['visible'] if config.sources['display_colorbar'] == 'builtin'
                   else config['display_colorbar'])
        if visible:
            orientation = config['colorbar_orientation']
            if config.sources['colorbar_orientation'] == 'builtin':
                orientation = bar['orientation']
            # Dedicated colorbar axes must not shrink the saved data viewport.
            # Old archives and explicit layout overrides retain their old path.
            positioned = ('position' in bar and orientation == bar['orientation']
                          and config.sources['colorbar_shrink'] == 'builtin')
            if positioned:
                color_axis = axis.figure.add_axes(bar['position'])
                axis.figure.colorbar(artist, cax=color_axis,
                                     orientation=orientation, label=bar['label'])
            else:
                axis.figure.colorbar(artist, ax=axis, orientation=orientation,
                                     shrink=config['colorbar_shrink'], label=bar['label'])


def read_plot_archive(path, *, receipt=None, config=None):
    """Read a plot archive and verify the sidecar before rendering."""
    path = Path(path)
    from canvas.io.json_files import read_json
    from canvas.io.plot_metadata import verify_sources

    scene = read_json(path)
    if scene.get('unavailable'):
        raise ValueError(f"Plot data unavailable: {scene['unavailable']}")
    if scene.get('plot_data_version') != 1 or not scene.get('axes'):
        raise ValueError('Expected a CANVAS plot-data archive with at least one axis')
    sidecar = Path(scene['arrays'])
    if sidecar.name != str(sidecar):
        raise ValueError('Plot data arrays must be a sibling NPZ file')
    if scene.get('arrays_sha256'):
        from canvas.io.json_files import digest_file

        if digest_file(path.parent / sidecar) != scene['arrays_sha256']:
            raise ValueError('Plot data array checksum mismatch')
    verify_sources(scene, path, receipt, config)
    arrays = path.parent / sidecar
    if not arrays.is_file():
        raise FileNotFoundError(f"Plot arrays not found: {arrays}")
    data = np.load(arrays, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError("Plot arrays must be an NPZ archive")
    data.close()
    return scene, arrays


def replot_data(path, output, config, *, receipt=None):
    """Render a versioned plot archive without importing a calculation engine."""
    from matplotlib import pyplot as plt

    from canvas.io.plot_runtime import save_plot

    scene, arrays_path = read_plot_archive(path, receipt=receipt, config=config)
    output = Path(output)
    figure = plt.figure(figsize=scene['size'])
    try:
        with np.load(arrays_path, allow_pickle=False) as arrays:
            def get(key):
                return None if key is None else arrays[key]

            for spec in scene['axes']:
                view = spec.get('view')
                polar = spec.get('polar')
                projection = '3d' if view else ('polar' if polar else None)
                axis = figure.add_axes(spec['position'], projection=projection)
                if view:
                    axis.set_proj_type('ortho' if view['ortho'] else 'persp')
                    axis.view_init(elev=view['elev'], azim=view['azim'])
                    axis.set_box_aspect(view['aspect'])
                    if not view.get('axis_on', True):
                        axis.set_axis_off()
                axis._canvas_property = spec['property']
                for artist in spec['artists']:
                    _draw(axis, artist, get, config)
                if view:
                    axis.set(zlim=view['zlim'], zlabel=view['zlabel'])
                    if config['show_legend'] and view.get('legend'):
                        from matplotlib.lines import Line2D

                        legend = [Line2D([], [], marker='o', linestyle='none',
                                         markerfacecolor=item['color'], label=item['text'])
                                  for item in view['legend']]
                        location = config['legend_location']
                        axis.legend(handles=legend, loc='upper right' if location == 'best'
                                    else location, fontsize=config['legend_font_size'])
                else:
                    axis.set_aspect(spec['aspect'])
                axis.set(title=spec['title'], xlabel=spec['xlabel'], ylabel=spec['ylabel'])
                if polar:
                    axis.set_rlabel_position(polar['angle'])
                    axis._canvas_polar_labels = polar['labels']
                    if polar['labels'] and config['show_legend']:
                        figure.legend(axis.lines[:len(polar['labels'])], polar['labels'],
                                      loc='lower center', ncol=len(polar['labels']))
                else:
                    axis.set(xscale=spec['xscale'], yscale=spec['yscale'])
                for name in ('x', 'y'):
                    if f'{name}ticks' in spec:
                        tick = getattr(axis, f'set_{name}ticks')
                        tick(spec[f'{name}ticks'], labels=spec.get(f'{name}labels'))
                    if f'{name}grid' in spec:
                        axis.grid(True, axis=name, **spec[f'{name}grid'])
                axis.set(xlim=spec['xlim'], ylim=spec['ylim'])
                axis.yaxis.set_label_position(spec['yside'])
                if spec['yside'] == 'right':
                    axis.yaxis.tick_right()
                    axis.patch.set_visible(False)
                axis.xaxis.set_visible(spec['xvisible'])
                axis.yaxis.set_visible(spec['yvisible'])
                if not spec['axison']:
                    axis.set_axis_off()
            if scene.get('title'):
                position = scene.get('title_position', [.5, .98])
                title_style = {}
                if 'title_fontweight' in scene:
                    title_style['fontweight'] = scene['title_fontweight']
                figure.suptitle(scene['title'], x=position[0], y=position[1],
                                fontsize=scene.get('title_fontsize', 12.),
                                **title_style)
            config = config.with_overrides({'set_tight_layout': False})
            if any(axis.name == '3d' for axis in figure.axes):
                size_keys = ('figure_width', 'figure_height')
                if any(config.sources[key] != 'builtin' for key in size_keys):
                    figure.set_size_inches(config['figure_width'], config['figure_height'])
                save_plot(figure, output, plot_config=config, apply_style=False)
            else:
                save_plot(figure, output, plot_config=config)
            return figure._canvas_saved_paths
    finally:
        plt.close(figure)
