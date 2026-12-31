"""Native CANVAS ExtXYZ ingestion, concatenation, and coordinate unwrapping.

Cells use row-wise lattice vectors and coordinates are Cartesian Angstroms.
Frame metadata retains periodic boundaries, time, velocities, and forces.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import shlex
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.io.extxyz import parse_pbc
from canvas.io.file_output import staged_output


# Native MD scalar metadata in the trajectory header, in eV, K and GPa.
THERMO_COLUMNS = {
    "potential_energies": "CanvasPotentialEnergyEV",
    "kinetic_energies": "CanvasKineticEnergyEV",
    "temperatures": "CanvasTemperatureK",
    "conserved_quantities": "CanvasConservedEnergyEV",
    "pressures": "CanvasPressureGPa",
}


def unwrap_trajectory_coordinates(
    coords: np.ndarray,
    cells: np.ndarray,
    pbc: Sequence[bool] = (True, True, True),
) -> np.ndarray:
    """Unwraps periodic boundary crossing discontinuities to form continuous Cartesian trajectories."""
    n_frames, _, _ = coords.shape
    flags = np.asarray(pbc, dtype=bool)
    if n_frames <= 1 or len(cells) == 0 or not flags.any():
        return coords.copy()

    unwrapped_coords = np.zeros_like(coords, dtype=np.float64)
    unwrapped_coords[0] = coords[0].copy()

    inv_cells = np.zeros_like(cells, dtype=np.float64)
    for i in range(n_frames):
        inv_cells[i] = np.linalg.inv(cells[i])

    curr_frac = coords[0] @ inv_cells[0]

    for k in range(1, n_frames):
        next_frac = coords[k] @ inv_cells[k]
        delta_frac = next_frac - (coords[k - 1] @ inv_cells[k - 1])
        delta_frac[:, flags] -= np.round(delta_frac[:, flags])
        curr_frac += delta_frac
        unwrapped_coords[k] = curr_frac @ cells[k]

    return unwrapped_coords


def _extxyz_layout(properties):
    """Return the column slices and row width declared in an ExtXYZ header."""
    tokens = properties.split(":")
    if len(tokens) % 3:
        raise ValueError("Malformed ExtXYZ Properties layout.")
    layout = {}
    offset = 0
    for name, _, value in zip(tokens[::3], tokens[1::3], tokens[2::3]):
        if name in layout:
            raise ValueError(f"Duplicate ExtXYZ column: {name}")
        width = int(value)
        if width < 1:
            raise ValueError("ExtXYZ property widths must be positive.")
        layout[name] = slice(offset, offset + width)
        offset += width
    for key, width in (("species", 1), ("pos", 3)):
        if key not in layout or layout[key].stop - layout[key].start != width:
            raise ValueError("ExtXYZ requires species and pos properties.")
    return layout, offset


def _align_rows(rows, layout, reference, location):
    """Align all columns to the first frame, rejecting inconsistent identities."""
    field = layout.get("id")
    if field is None:
        if reference:
            raise ValueError(f"{location}: missing atom IDs")
        return rows, ()
    if field.stop - field.start != 1:
        raise ValueError("ExtXYZ id must contain one integer per atom.")
    indexed = {int(row[field.start]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"{location}: duplicate atom ID")
    if reference is None:
        reference = tuple(indexed)
    if indexed.keys() != set(reference):
        raise ValueError(f"{location}: atom IDs changed")
    return [indexed[key] for key in reference], reference


def _iter_extxyz_frames(filepath, skip_frames=0, stride=1, end_frame=None, *,
                        atom_ids=False, on_frame=None, frame_offset=0,
                        reference_ids=None, retain_rows=False):
    """Yield one validated ExtXYZ frame at a time in source order."""
    elements = None
    boundary = None
    unwrapped = None
    source = (nullcontext(filepath) if hasattr(filepath, "readline") else
              Path(filepath).expanduser().resolve().open(encoding="utf-8"))
    with source as handle:
        frame = 0
        while end_frame is None or frame < end_frame:
            offset_at_start = handle.tell() if on_frame is not None else None
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            count = int(line)
            if on_frame is not None:
                on_frame(offset_at_start)
            if count <= 0:
                raise ValueError("Trajectory frames must contain atoms.")
            header = handle.readline()
            if not header:
                raise EOFError("Missing XYZ frame header.")
            meta = dict(token.split("=", 1) for token in shlex.split(header) if "=" in token)
            for name, expected in (("time_unit", "fs"), ("length_unit", "angstrom"),
                                   ("position_unit", "angstrom"), ("force_unit", "ev/angstrom"),
                                   ("energy_unit", "ev")):
                if meta.get(name, expected).lower().replace("å", "angstrom") != expected:
                    raise ValueError(f"{filepath} frame {frame + 1}: {name} must be {expected}.")
            cell = np.array([float(x) for x in meta.get("Lattice", "1 0 0 0 1 0 0 0 1").split()]).reshape(3, 3)
            location = f"{filepath}: frame {frame + 1}"
            flags = parse_pbc(
                meta.get("pbc", "T T T" if "Lattice" in meta else "F F F"), location
            )
            if len(flags) != 3 or not np.all(np.isfinite(cell)) or abs(np.linalg.det(cell)) < 1e-10:
                raise ValueError("Invalid cell or PBC in trajectory.")
            current_unwrapped = meta.get("Unwrapped", "F").upper() in ("T", "TRUE", "1")
            if boundary is None:
                boundary, unwrapped = flags, current_unwrapped
            elif flags != boundary or current_unwrapped != unwrapped:
                raise ValueError("PBC or wrapping convention changes across trajectory frames.")
            layout, offset = _extxyz_layout(
                meta.get("Properties", "species:S:1:pos:R:3")
            )
            rows = []
            for _ in range(count):
                row = handle.readline().split()
                if len(row) < offset:
                    raise EOFError("Truncated XYZ atom record.")
                rows.append(row)
            rows, reference_ids = _align_rows(rows, layout, reference_ids, location)
            elems = [row[layout["species"]][0] for row in rows]
            if elements is None:
                elements = elems
            elif elems != elements:
                raise ValueError("Atom identity or ordering changes across trajectory frames.")
            if frame >= skip_frames and (frame - skip_frames) % stride == 0:
                pos = np.array([[float(x) for x in row[layout["pos"]]] for row in rows])
                if pos.shape != (count, 3) or not np.all(np.isfinite(pos)):
                    raise ValueError("Invalid trajectory coordinates.")
                if atom_ids:
                    meta.pop("_atom_ids", None)
                    meta.pop("_mobile", None)
                    field = layout.get("id")
                    if field is not None:
                        if field.stop - field.start != 1:
                            raise ValueError("ExtXYZ id must contain one integer per atom.")
                        meta["_atom_ids"] = [int(row[field.start]) for row in rows]
                    # The two file conventions have opposite truth values.
                    # Align these columns only after reordering by site ID.
                    for name in ("fixed_atoms", "selective_mask"):
                        field = layout.get(name)
                        if field is None:
                            continue
                        values = np.char.lower(np.asarray([row[field] for row in rows]))
                        mobile = np.isin(values, ("t", "true", "1"))
                        if not np.all(mobile | np.isin(values, ("f", "false", "0"))):
                            raise ValueError("Invalid ExtXYZ constraint flag.")
                        if name == "fixed_atoms":
                            mobile = ~mobile
                            if mobile.shape[1] == 1:
                                mobile = np.repeat(mobile, 3, axis=1)
                        if mobile.shape != (count, 3):
                            raise ValueError("Invalid ExtXYZ constraint width.")
                        if "_mobile" in meta and not np.array_equal(
                            meta["_mobile"], mobile
                        ):
                            raise ValueError("Conflicting ExtXYZ constraints.")
                        meta["_mobile"] = mobile
                if retain_rows:
                    meta["_rows"] = rows
                    meta["_header"] = header
                time = meta.get("Time", meta.get("time"))
                if time is not None and not np.isfinite(float(time)):
                    raise ValueError(f"{location}: nonfinite trajectory time.")
                vectors = []
                for names in (("vel", "velo", "velocities"), ("forces",)):
                    field = next((layout[n] for n in names if n in layout), None)
                    vectors.append(
                        np.array([row[field] for row in rows], dtype=float)
                        if field is not None else None
                    )
                velocity, force = vectors
                if velocity is not None:
                    unit = meta.get("velocity_unit", "angstrom/fs")
                    if unit == "m/s":
                        velocity *= 1e-5
                    elif unit != "angstrom/fs":
                        raise ValueError(f"Unsupported trajectory velocity unit {unit!r}.")
                yield (
                    pos, cell, elements, flags, unwrapped, int(meta.get("Frame", frame + frame_offset + 1)),
                    float(time) if time is not None else None, velocity, force, meta,
                )
            frame += 1


def _parse_extxyz_trajectory(
    filepath: Union[str, Path],
    skip_frames: int = 0,
    stride: int = 1,
    _metadata: Optional[Dict[str, Any]] = None,
    end_frame: Optional[int] = None,
    *, segments=None, drop_overlap=True,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], List[Optional[float]]]:
    """Read ExtXYZ property layouts and validate atom identity across frames."""
    if int(stride) != stride or stride <= 0 or int(skip_frames) != skip_frames or skip_frames < 0:
        raise ValueError("Stride must be positive and skipped frames nonnegative integers.")
    coords, cells, times, velocities, forces, frame_ids = [], [], [], [], [], []
    tensors = []
    thermo = {name: [] for name in THERMO_COLUMNS}
    if segments is None:
        records = _iter_extxyz_frames(
            filepath, skip_frames, stride, end_frame, atom_ids=_metadata is not None
        )
    else:
        from itertools import islice

        records = islice(_joined_frames(segments, None if drop_overlap else False, {}),
                         skip_frames, end_frame, stride)
    clock_fields = None
    assumed = set()
    for record in records:
        pos, cell, elements, boundary, unwrapped, index, time, vel, force, meta = record
        if _metadata is not None:
            fields = ("Frame" in meta, time is not None)
            if clock_fields is not None and fields != clock_fields:
                raise ValueError("Inconsistent Frame or Time fields across trajectory.")
            clock_fields = fields
            if frame_ids and ((fields[0] and index <= frame_ids[-1])
                              or (fields[1] and time <= times[-1])):
                raise ValueError("Repeated or decreasing Frame or Time in trajectory.")
            for key in ("time_unit", "length_unit"):
                if key not in meta:
                    assumed.add(key)
            if vel is not None and "velocity_unit" not in meta:
                assumed.add("velocity_unit")
            mobile = meta.get("_mobile")
            if not coords:
                _metadata.update(ids=meta.get("_atom_ids"), mobile=mobile,
                                 source_ensemble=meta.get("CanvasEnsemble"))
            elif meta.get("CanvasEnsemble") != _metadata["source_ensemble"]:
                raise ValueError("Inconsistent CanvasEnsemble labels across trajectory.")
            elif not np.array_equal(mobile, _metadata["mobile"]):
                raise ValueError("A trajectory must have a consistent mobility mask.")
        coords.append(pos)
        cells.append(cell)
        frame_ids.append(index)
        if "CanvasPressureTensorGPa" in meta:
            tensor = np.asarray(meta["CanvasPressureTensorGPa"].split(), float)
            if tensor.shape != (9,) or not np.isfinite(tensor).all():
                raise ValueError("Expected nine finite CanvasPressureTensorGPa entries.")
            tensors.append(tensor.reshape(3, 3))
        times.append(time)
        velocities.append(vel)
        forces.append(force)
        for name, key in THERMO_COLUMNS.items():
            thermo[name].append(float(meta[key]) if key in meta else np.nan)
    if not coords:
        raise ValueError("No trajectory frames selected.")
    if _metadata is not None:
        if tensors and len(tensors) != len(coords):
            raise ValueError("Incomplete trajectory pressure tensor history.")
        _metadata["pressure_tensors_gpa"] = np.array(tensors) if tensors else None
        _metadata.update(assumed_units=sorted(assumed), explicit_frame=clock_fields[0])
        _metadata.update(pbc=boundary, unwrapped=unwrapped,frame_ids=np.asarray(frame_ids,int),
                         thermo={name:np.asarray(values) for name,values in thermo.items()
                                 if np.isfinite(values).all()})
        for key, values in (("velocities", velocities), ("forces", forces)):
            if any(v is not None for v in values) and not all(v is not None for v in values):
                raise ValueError("Trajectory properties must be present consistently in all frames.")
            data = np.array(values) if values[0] is not None else None
            if data is not None and (data.shape != np.shape(coords) or not np.all(np.isfinite(data))):
                raise ValueError(f"Invalid trajectory {key} array.")
            _metadata[key] = data
    return coords, cells, elements or [], times


def _joined_frames(paths, override, report):
    """Stream aligned segments with one common clock and bounded memory."""
    if not paths:
        raise ValueError("input_files sequence cannot be empty.")
    report.update(segments=len(paths), frames=0, dropped_overlaps=0,
                  interval_fs=None, frame_stride=None)
    ids = reference = previous = None
    strict = override is None and len(paths) > 1
    for segment, path in enumerate(paths):
        count = 0
        for record in _iter_extxyz_frames(path, atom_ids=True, reference_ids=ids,
                                          retain_rows=True):
            pos, cell, elems, pbc, unwrapped, index, time, vel, force, meta = record
            count += 1
            location = f"{path}: frame {count}"
            ids = tuple(meta.get("_atom_ids", ()))
            if strict and not ids:
                raise ValueError(f"{location}: missing atom IDs for automatic concatenation.")
            frame = index if "Frame" in meta else None
            if strict and frame is None and time is None:
                raise ValueError(f"{location}: automatic concatenation needs Time or Frame.")
            dt = float(meta["timestep_fs"]) if "timestep_fs" in meta else None
            if dt is not None and (not np.isfinite(dt) or dt <= 0):
                raise ValueError(f"{location}: invalid timestep_fs.")
            contract = (elems, pbc, unwrapped, meta.get("Properties"),
                        meta.get("velocity_unit", "angstrom/fs"), dt,
                        time is not None, frame is not None, meta.get("CanvasEnsemble"))
            if reference is None:
                reference = contract
                mobility = meta.get("_mobile")
            elif contract[:1] != reference[:1] or (
                strict and (contract != reference
                            or not np.array_equal(meta.get("_mobile"), mobility))
            ):
                raise ValueError(
                    f"{location}: inconsistent elements, PBC, constraints, properties, "
                    "wrapping, ensemble, units, timestep_fs or clock fields."
                )
            boundary = segment > 0 and count == 1
            drop = boundary and override is True
            if strict and previous is not None:
                last_time, last_frame, last_cell, last_rows, last_thermo = previous
                drop = boundary and (time == last_time if time is not None
                                     else frame == last_frame)
                if drop:
                    if (time != last_time or frame != last_frame
                            or not np.array_equal(cell, last_cell)
                            or meta["_rows"] != last_rows
                            or meta.get("CanvasPressureTensorGPa") != last_tensor
                            or [meta.get(k) for k in THERMO_COLUMNS.values()] != last_thermo):
                        raise ValueError(f"{location}: conflicting overlap.")
                else:
                    for current, last, key in ((time, last_time, "interval_fs"),
                                               (frame, last_frame, "frame_stride")):
                        if current is None:
                            continue
                        delta = current - last
                        if delta <= 0:
                            raise ValueError(
                                f"{location}: repeated or decreasing clock. Keep "
                                "independent trajectories separate for transport_pool."
                            )
                        if report[key] is None:
                            report[key] = delta
                        elif not np.isclose(delta, report[key], rtol=1e-9, atol=1e-10):
                            raise ValueError(
                                f"{location}: inconsistent {key}, expected {report[key]}, "
                                f"observed {delta}."
                            )
            if drop:
                report["dropped_overlaps"] += 1
                continue
            last_tensor = meta.get("CanvasPressureTensorGPa")
            previous = (time, frame, cell, meta["_rows"],
                        [meta.get(k) for k in THERMO_COLUMNS.values()])
            report["frames"] += 1
            if frame is None:
                record = (*record[:5], report["frames"], *record[6:])
            yield record
        if not count:
            raise ValueError(f"Empty trajectory segment: {path}")


def inspect_extxyz_segments(input_files):
    """Validate continuity without creating output, returning counts and intervals."""
    report = {}
    for _ in _joined_frames(input_files, None, report):
        pass
    return report


def concat_extxyz_files(
    input_files: Sequence[Union[str, Path]],
    output_file: Union[str, Path],
    drop_first_frame_on_continuation: Optional[bool] = None,
) -> None:
    """Join identified continuations, dropping an identical shared endpoint once.

    Explicit True or False is a manual boundary override for legacy files.
    """
    target = Path(output_file).expanduser().resolve()
    if target in [Path(f).expanduser().resolve() for f in input_files]:
        raise ValueError("Concatenation output must differ from every input file.")
    with staged_output(target) as temp, temp.open("w", encoding="utf-8") as out:
        for record in _joined_frames(input_files, drop_first_frame_on_continuation, {}):
            meta = record[-1]
            out.write(f'{len(record[0])}\n{meta["_header"]}')
            for row in meta["_rows"]:
                out.write(" ".join(row) + "\n")


def read_xdatcar(filename, end_frame=None):
    """Return Cartesian positions, row cells, symbols and original XDATCAR frame IDs.

    Supports VASP 5 Direct/Cartesian frames and repeated cell headers. A
    Cartesian block uses the POSCAR scale; a Direct block uses the full cell.
    """
    import re

    def read_header(first, stream):
        if not first:
            raise ValueError("Missing XDATCAR header.")
        scale = np.asarray(stream.readline().split(),float)
        lattice = np.array([stream.readline().split() for _ in range(3)],float)
        if scale.shape == (1,) and scale[0]<0:
            scale = np.array([np.cbrt(-scale[0]/abs(np.linalg.det(lattice)))])
        if scale.shape not in ((1,),(3,)) or np.any(scale<=0):
            raise ValueError("XDATCAR scale must be positive or a nonzero target volume.")
        symbols = stream.readline().split()
        counts = [int(entry) for entry in stream.readline().split()]
        if len(symbols)!=len(counts) or not counts or any(c<0 for c in counts) or sum(counts)<1:
            raise ValueError("XDATCAR requires a VASP 5 element/count header.")
        return lattice*scale,scale,[s for s,n in zip(symbols,counts) for _ in range(n)]

    coords, cells, frame_ids = [], [], []
    mode_pattern = re.compile(r"^\s*(Direct|Cartesian)\s+configuration\s*=\s*(\d+)\s*$",re.I)
    with Path(filename).open(encoding="utf-8") as stream:
        cell, scale, elements = read_header(stream.readline(),stream)
        for line in stream:
            if not line.strip():
                continue
            match = mode_pattern.fullmatch(line)
            if match is None:
                cell,scale,sequence = read_header(line,stream)
                if sequence != elements:
                    raise ValueError("Element order changes in XDATCAR.")
                match = mode_pattern.fullmatch(stream.readline())
            if match is None:
                raise ValueError("Expected an XDATCAR configuration marker.")
            values = np.array([stream.readline().split()[:3] for _ in elements],float)
            if values.shape != (len(elements),3) or not np.isfinite(values).all():
                raise ValueError("Incomplete or invalid XDATCAR coordinates.")
            coords.append(values@cell if match[1].lower()=="direct" else values*scale)
            cells.append(cell)
            frame_ids.append(int(match[2]))
            if end_frame is not None and len(coords)>=end_frame:
                break
    if not coords:
        raise ValueError("XDATCAR contains no frames.")
    return np.array(coords),np.array(cells),elements,np.array(frame_ids)


def read_pcdat(filename):
    """Read the first PCDAT RDF block, using the native distance conversion."""
    def first(stream, convert):
        tokens = stream.readline().split()
        if not tokens:
            raise ValueError("Missing PCDAT header field or truncated first RDF block.")
        return convert(tokens[0])

    with Path(filename).open(encoding="utf-8") as stream:
        for _ in range(6):
            stream.readline()
        count = first(stream, int)
        unit = first(stream, float)
        increment = first(stream, float)
        if (not 1 <= count <= 10_000_000 or not np.isfinite([unit, increment]).all()
                or min(unit, increment) <= 0):
            raise ValueError("Invalid PCDAT count or distance units.")
        for _ in range(3):
            stream.readline()
        values = np.fromiter((first(stream, float) for _ in range(count)), float)
    if not np.isfinite(values).all():
        raise ValueError("PCDAT RDF contains non-finite values.")
    return dict(distance_a=np.arange(count)*increment/unit, rdf=values,
                source_format="PCDAT", source_file=str(filename), block=1,
                statistics_only=True, distance_unit_factor=unit, increment=increment,
                columns={"distance_a": {"formula": "zero_based_bin * increment / distance_unit_factor",
                                        "unit": "angstrom"},
                         "rdf": {"source_column": 1, "unit": "dimensionless"}},
                losses=["atom_ids", "coordinates", "time_axis", "other_columns_and_blocks"])


def read_indexed_velocities(filename, frames, atoms):
    """Read ordered one-based frame/atom rows with Cartesian velocity in Å/ps."""
    rows = np.loadtxt(filename,ndmin=2)
    expected = np.column_stack((np.repeat(np.arange(1,frames+1),atoms),
                                np.tile(np.arange(1,atoms+1),frames)))
    if rows.shape != (frames*atoms,5) or not np.array_equal(rows[:,:2],expected) or not np.isfinite(rows).all():
        raise ValueError("Velocity file must contain every original frame and atom in order.")
    return rows[:,2:].reshape(frames,atoms,3)/1000


def export_trajectory(coords, cells, elements, pbc, source_frames, atom_ids,
                      format, output, unwrapped, times_fs=None):
    """Export selected frames, preserving source IDs in ExtXYZ and metadata."""
    from canvas.core.structure import Structure

    target = Path(output)
    def structure(xyz,cell,labels):
        return Structure._from_native(lattice=cell,frac_coords=xyz@np.linalg.inv(cell),
                         elements=list(labels),pbc_dimension=sum(pbc))

    if format == "frames":
        target.mkdir(parents=True,exist_ok=True)
        files = []
        for frame,x,h in zip(source_frames,coords,cells):
            path = target/f"TRAJECTORY_{frame:05d}.vasp"
            frac = x@np.linalg.inv(h)
            frac[:,np.asarray(pbc,bool)] %= 1
            structure(frac@h,h,elements).to_poscar(path)
            files.append(str(path))
        return files
    target.parent.mkdir(parents=True,exist_ok=True)
    if format == "poscar":
        # The aggregate POSCAR holds one cell with each atom's path in adjacent rows.
        cartesian = coords.transpose(1,0,2).reshape(-1,3)
        structure(cartesian,cells[0],np.repeat(elements,len(coords))).to_poscar(target,direct=False)
    elif format == "extxyz":
        with target.open("w",encoding="utf-8") as out:
            for k, (frame,x,h) in enumerate(zip(source_frames,coords,cells)):
                cell = " ".join(f"{v:.16g}" for v in h.ravel())
                flags = " ".join("T" if v else "F" for v in pbc)
                stamp = "" if times_fs is None else f"Time={times_fs[k]:.16g} time_unit=fs "
                ids = "" if atom_ids is None else ":id:I:1"
                out.write(f'{len(elements)}\nLattice="{cell}" pbc="{flags}" Frame={frame} '
                          f'{stamp}length_unit=angstrom Unwrapped={"T" if unwrapped else "F"} '
                          f'Properties=species:S:1:pos:R:3{ids}\n')
                for i, (symbol, row) in enumerate(zip(elements, x)):
                    label = "" if atom_ids is None else f" {atom_ids[i]}"
                    out.write(f'{symbol} {row[0]:.16g} {row[1]:.16g} {row[2]:.16g}{label}\n')
    elif format == "pdb":
        if len(elements)>99999 or np.any(coords<-999.999) or np.any(coords>9999.999):
            raise ValueError("PDB serial or coordinate would exceed its fixed-width field.")
        with target.open("w",encoding="utf-8") as out:
            for index,(x,h) in enumerate(zip(coords,cells),1):
                lens = np.linalg.norm(h,axis=1)
                unit = h/lens[:,None]
                angles = np.degrees(np.arccos(np.clip(np.sum(unit*np.roll(unit,1,axis=0),axis=1),-1,1)))[[2,0,1]]
                out.write(f'MODEL     {index:4d}\n')
                out.write('CRYST1'+''.join(f'{v:9.3f}' for v in lens)+''.join(f'{v:7.2f}' for v in angles)+' P 1           1\n')
                for j,(symbol,row) in enumerate(zip(elements,x),1):
                    position = ''.join(f'{v:8.3f}' for v in row)
                    out.write(f'ATOM  {j:5d} {symbol:>4s} MOL A   1    {position}  1.00  0.00          {symbol:>2s}\n')
                out.write('TER\nENDMDL\n')
    else:
        raise ValueError("Trajectory export format must be frames, poscar, pdb or extxyz.")
    return [str(target)]
