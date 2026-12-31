"""Two-grain kinematics from tracked, potentially reordered grain records."""

import numpy as np

from canvas.local_structure.populations import track_groups
from .matching import boundary_motion


def grain_motion(frames, boundary_z, lengths_a):
    """Track persistent grain cores and compute slip relative to normal motion.

    Centers in angstrom must describe persistent cores, not centroids whose
    motion includes atoms transformed at a migrating wall. Boundaries are
    supplied in fractional z with persistent order. All component increments
    must be smaller than half the box. Positive slip is grain 1 minus grain 0.
    """
    box = np.asarray(lengths_a, float)
    if (box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0.)
            or len(frames) < 2 or any(len(g) != 2 for g in frames)):
        raise ValueError("Require two grains per frame and positive box lengths")
    tracks = track_groups(frames, np.diag(box))
    coordinates = []
    for frame, ids in zip(frames, tracks["track_ids"]):
        if sorted(ids) != [0, 1]:
            raise ValueError("Lost a persistent grain or detected a split/merger")
        centers = np.asarray([g["center_a"] for g in frame], float)
        coordinates.append(centers[np.argsort(ids)]/box)
    for series in (coordinates, boundary_z):
        if np.any(np.isclose(np.diff(series, axis=0) % 1., .5, rtol=0, atol=1.e-12)):
            raise ValueError("Ambiguous half-box displacement")
    result = boundary_motion(coordinates, boundary_z, lengths_a=box,
                             area_a2=float(box[0]*box[1]))
    return dict(result, **tracks)
