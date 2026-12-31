"""Bounded reads of numerical sidecars registered in CANVAS receipts."""

import base64
from contextlib import ExitStack, contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
from zipfile import BadZipFile, ZipFile

import numpy as np

from canvas.md.analysis import _to_json

MAX_PAGE_BYTES = 64 * 1024
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_TRAJECTORY_BYTES = 512 * 1024 * 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_VALUES = 1024


@contextmanager
def open_workspace_file(root, file):
    """Open a regular workspace file without following symlinks."""
    parts = file.relative_to(root).parts
    if not parts or ".." in parts:
        raise ValueError("File must be inside the authorized workspace.")
    with ExitStack() as stack:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, directory)
        for part in parts[:-1]:
            directory = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory,
            )
            stack.callback(os.close, directory)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Workspace file must be a regular file.")
            yield stream


def open_registered(root, file, limit):
    """Read a bounded regular file without following links beneath the root."""
    with open_workspace_file(root, file) as stream:
        if os.fstat(stream.fileno()).st_size > limit:
            raise ValueError("Registered file exceeds the size limit.")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Registered file exceeds the size limit.")
    return data


def array_catalog(receipt):
    """Advertise only arrays backed by a registered, checksummed sidecar."""
    data = receipt.get("data", {})
    file = data.get("array_file")
    checksum = data.get("array_sha256")
    if (not isinstance(file, str) or not file.endswith(".npz")
            or Path(file).name != file or not checksum):
        return None
    arrays = {
        meta["key"]: {**meta, "field": name, "task_index": index,
                      "unit": task.get("units", {}).get(name),
                      "source": f"/data/tasks/{index}/arrays/{name}"}
        for index, task in enumerate(data.get("tasks", []))
        for name, meta in task.get("arrays", {}).items()
    }
    return {"artifact_id": "result_arrays", "sha256": checksum,
            "arrays": arrays} if arrays else None


def _read_array(data, meta):
    """Check archive member and NPY header before allocating a numeric array."""
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            name = meta["key"] + ".npy"
            member = archive.getinfo(name)
            if member.file_size > MAX_MEMBER_BYTES:
                raise ValueError("Array exceeds the decompressed size limit.")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                reader = {
                    (1, 0): np.lib.format.read_array_header_1_0,
                    (2, 0): np.lib.format.read_array_header_2_0,
                }.get(version)
                if reader is None:
                    raise ValueError("Unsupported numerical array format.")
                shape, order, dtype = reader(stream)
                if (dtype.kind not in "biufc" or list(shape) != meta["shape"]
                        or dtype.name != meta["dtype"]):
                    raise ValueError("Array metadata differs from the registered result.")
                size = math.prod(shape) * dtype.itemsize
                if size != member.file_size - stream.tell():
                    raise ValueError("Array payload size differs from its header.")
                values = stream.read(size + 1)
                if len(values) != size:
                    raise ValueError("Array payload is incomplete.")
    except (BadZipFile, EOFError, KeyError) as error:
        raise ValueError("The registered numerical archive is invalid.") from error
    return np.frombuffer(values, dtype=dtype).reshape(shape, order="F" if order else "C")


def _registered_array(root, location, receipt, artifact_id, array, sha256=None):
    """Verify the archive against the receipt before loading the named array."""
    catalog = array_catalog(receipt)
    if catalog is None or artifact_id != catalog["artifact_id"]:
        raise ValueError("Unknown readable artifact ID for this run.")
    if array not in catalog["arrays"]:
        raise ValueError("Unknown registered array. See read_result detail view.")
    expected = catalog["sha256"]
    if sha256 is not None and sha256 != expected:
        raise ValueError("Artifact digest differs from the requested snapshot.")
    file = location.parent / receipt["data"]["array_file"]
    data = open_registered(root, file, MAX_ARCHIVE_BYTES)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Registered artifact checksum mismatch.")
    meta = catalog["arrays"][array]
    return _read_array(data, meta), meta, expected


def read_array(root, location, receipt, array):
    """Load one bounded array for server-side scientific diagnostics."""
    return _registered_array(root, location, receipt, "result_arrays", array)[0]


def read_page(root, location, receipt, *, artifact_id, array, start=0, stop=None,
              axis=None, sha256=None):
    """Return a half-open page, flattened in C order unless an axis is supplied."""
    values, meta, expected = _registered_array(
        root, location, receipt, artifact_id, array, sha256,
    )
    if axis is not None and axis >= values.ndim:
        raise ValueError("Array axis is out of range.")
    total = values.size if axis is None else values.shape[axis]
    if start > total or stop is not None and (stop < start or stop > total):
        raise ValueError("Array interval is out of range.")
    width = 1 if axis is None or total == 0 else values.size // total
    count = MAX_VALUES // max(1, width)
    stop = min(total, start + count) if stop is None else stop
    if (stop - start) * width > MAX_VALUES or not count and total > start:
        raise ValueError("Page has too many values. Select a smaller or flattened page.")
    if axis is None:
        page = values.flat[start:stop]
    else:
        index = [slice(None)] * values.ndim
        index[axis] = slice(start, stop)
        page = values[tuple(index)]
    result = {**meta, "artifact_id": artifact_id, "sha256": expected,
              "axis": axis, "order": "C", "start": start, "stop": stop, "total": total,
              "next_start": stop if stop < total else None, "values": _to_json(page)}
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode()) > MAX_PAGE_BYTES:
        raise ValueError("Serialized page exceeds 64 KiB. Request a smaller interval.")
    return result


@contextmanager
def _checked_snapshot(root, file, limit, expected):
    """Hash and read a fixed file descriptor with bounded memory."""
    with open_workspace_file(root, file) as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > limit:
            raise ValueError("Workspace file exceeds the size limit.")
        sha = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            block = stream.read(min(remaining, 1024 * 1024))
            if not block:
                raise ValueError("Workspace file changed while being read.")
            sha.update(block)
            remaining -= len(block)
        digest = sha.hexdigest()
        if expected is not None and digest != expected:
            raise ValueError("Workspace file differs from the requested snapshot.")
        stream.seek(0)
        yield stream, before.st_size, digest
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("Workspace file changed while being read.")


def read_figure(root, file, *, start=0, count=32768, sha256=None):
    """Read a bounded byte range of an existing PDF or PNG."""
    signatures = {".pdf": (b"%PDF-", "application/pdf"),
                  ".png": (b"\x89PNG\r\n\x1a\n", "image/png")}
    signature, media_type = signatures[file.suffix.lower()]
    with _checked_snapshot(root, file, MAX_ARCHIVE_BYTES, sha256) as (stream, total, digest):
        if stream.read(len(signature)) != signature or start > total:
            raise ValueError("Invalid figure signature or byte offset.")
        stop = min(total, start + count)
        stream.seek(start)
        page = stream.read(stop - start)
    return {"file": str(file.relative_to(root)), "sha256": digest,
            "media_type": media_type, "start": start, "stop": stop,
            "total_bytes": total, "next_start": stop if stop < total else None,
            "base64": base64.b64encode(page).decode("ascii")}


def _file_identity(raw):
    stat_result = os.fstat(raw.fileno())
    return (stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
            stat_result.st_mtime_ns, stat_result.st_ctime_ns)


def _trajectory_frame(index, frame, rows):
    pos, cell, _, pbc, unwrapped, frame_id, time, _, _, meta = frame
    ids = meta.get("_atom_ids")
    return dict(index=index, frame_id=frame_id, recorded_time_fs=time,
                cell_angstrom=cell.tolist(), pbc=list(pbc), unwrapped=unwrapped,
                positions_angstrom=pos[rows].tolist(),
                atom_ids=ids[rows] if ids is not None else None)


def _indexed_page(root, file, cached, start, count, atom_start, atom_count, expected):
    """Read an indexed page if the verified local file identity still matches."""
    from canvas.md.trajectory import _iter_extxyz_frames

    identity, offsets, header = cached
    with open_workspace_file(root, file) as raw:
        if _file_identity(raw) != identity:
            return None
        if expected is not None and expected != header["sha256"]:
            raise ValueError("Workspace file differs from the requested snapshot.")
        if start >= len(offsets) or atom_start >= header["total_atoms"]:
            raise ValueError("Frame or atom offset out of range.")
        with io.TextIOWrapper(raw, encoding="utf-8") as stream:
            stream.seek(offsets[start])
            end = min(start + count, len(offsets))
            rows = slice(atom_start, atom_start + atom_count)
            frames = [_trajectory_frame(index, frame, rows) for index, frame in enumerate(
                _iter_extxyz_frames(stream, end_frame=end - start,
                                    atom_ids=True, frame_offset=start), start,
            )]
            if _file_identity(raw) != identity or len(frames) != end - start:
                raise ValueError("Workspace file changed while being read.")
    return _page(dict(header), frames, start, atom_start, atom_count)


def _page(header, frames, start, atom_start, atom_count):
    end = start + len(frames)
    atom_stop = min(atom_start + atom_count, header["total_atoms"])
    result = {**header, "start": start, "stop": end,
              "next_start": end if end < header["total_frames"] else None,
              "atom_start": atom_start, "atom_stop": atom_stop,
              "elements": header["elements"][atom_start:atom_stop], "frames": frames}
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode()) > MAX_PAGE_BYTES:
        raise ValueError("Serialized page exceeds 64 KiB. Request fewer frames or atoms.")
    return result


def read_trajectory(root, file, *, start=0, count=1, atom_start=0,
                    atom_count=64, sha256=None, index_cache=None):
    """Validate a saved ExtXYZ once and seek directly on later pages."""
    from canvas.md.trajectory import _iter_extxyz_frames

    if index_cache is not None and file in index_cache:
        cached = index_cache.pop(file)
        page = _indexed_page(root, file, cached, start, count, atom_start, atom_count, sha256)
        if page is not None:
            index_cache[file] = cached
            return page
    offsets = []

    def remember(offset):
        if len(offsets) < 250000:
            offsets.append(offset)

    frames = []
    first = previous = None
    nonincreasing = missing_times = variable_cell = repeated = False
    identifier_gaps = False
    have_ids = True
    total = 0
    with _checked_snapshot(root, file, MAX_TRAJECTORY_BYTES, sha256) as (
        raw, _, digest,
    ):
        identity = _file_identity(raw)
        stream = io.TextIOWrapper(raw, encoding="utf-8")
        try:
            for frame in _iter_extxyz_frames(
                stream, atom_ids=True, on_frame=remember if index_cache is not None else None,
            ):
                pos, cell, elements, _, _, frame_id, time, _, _, meta = frame
                if time is not None and not math.isfinite(time):
                    raise ValueError("Nonfinite trajectory frame time.")
                ids = meta.get("_atom_ids")
                if ids is not None and len(set(ids)) != len(ids):
                    raise ValueError("Duplicate ExtXYZ atom IDs in a frame.")
                if first is None:
                    if atom_start >= len(elements):
                        raise ValueError("Atom offset exceeds the number of atoms.")
                    first = cell, ids, elements
                elif ids is not None and first[1] is not None and ids != first[1]:
                    raise ValueError("ExtXYZ atom ID order changes across frames.")
                variable_cell |= not np.array_equal(cell, first[0])
                missing_times |= time is None
                have_ids &= ids is not None
                if previous is not None:
                    old_time, old_pos, old_frame = previous
                    identifier_gaps |= frame_id != old_frame + 1
                    nonincreasing |= time is not None and old_time is not None and time <= old_time
                    repeated |= np.array_equal(pos, old_pos)
                previous = time, pos, frame_id
                if start <= total < start + count:
                    rows = slice(atom_start, atom_start + atom_count)
                    frames.append(_trajectory_frame(total, frame, rows))
                total += 1
        finally:
            stream.detach()
    if first is None or start >= total:
        raise ValueError("Empty trajectory or frame offset out of range.")
    header = {
        "file": str(file.relative_to(root)), "sha256": digest,
        "total_frames": total, "total_atoms": len(first[2]), "elements": first[2],
        "quality": dict(atom_ids="consistent" if have_ids else "unverified",
                        missing_recorded_times=missing_times,
                        nonincreasing_recorded_times=nonincreasing,
                        adjacent_repeated_positions=repeated, variable_cell=variable_cell,
                        nonconsecutive_frame_ids=identifier_gaps),
    }
    if index_cache is not None and len(offsets) == total:
        index_cache[file] = identity, offsets, header
        if len(index_cache) > 4:
            del index_cache[next(iter(index_cache))]
    return _page(header, frames, start, atom_start, atom_count)
