"""Periodic probe-grid clearance and winding analysis."""
from collections import deque
import numpy as np

from canvas.core.geometry import minimum_image


def probe_network(structure, radii_a, *, probe_a, shape, reservoirs=()):
    """Trace six-connected free voxel components and integer windings."""
    dims = np.asarray(shape)
    radii = np.asarray(radii_a, float)
    if (dims.shape != (3,) or dims.dtype.kind not in "iu" or np.any(dims < 3)
            or not all(structure.pbc) or not 0 <= probe_a < np.inf
            or radii.shape != (len(structure),) or not np.isfinite(radii).all()
            or np.any(radii <= 0.) or not len(radii)):
        raise ValueError("Specify a periodic cell, positive atom radii, probe and grid")
    cell = structure.lattice
    xyz = (np.indices(dims).reshape(3,-1).T+.5)/dims @ cell
    clearance = np.full(len(xyz), np.inf)
    for center, r in zip(structure.cartesian_coords, radii):
        delta = minimum_image(xyz-center, cell, structure.pbc)
        clearance = np.minimum(clearance, np.linalg.norm(delta, axis=1)-r)
    free = (clearance >= probe_a).reshape(dims)
    # Reservoir seeds are voxel indices inside a declared fluid region.
    # A winding cavity and one connected to a reservoir are distinct notions.
    seeds = set()
    for index in reservoirs:
        p = np.asarray(index)
        if (p.shape != (3,) or p.dtype.kind not in "iu"
                or np.any(p < 0) or np.any(p >= dims) or not free[tuple(p)]):
            raise ValueError("Reservoir seeds must identify free grid voxels")
        seeds.add(tuple(p))
    accessible = 0
    pending = set(map(tuple, np.argwhere(free)))
    directions = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
    components = []
    through = 0
    while pending:
        root = pending.pop()
        queue = deque([root])
        coords = {root: np.array(root)}
        winding = np.zeros(3, bool)
        while queue:
            current = coords[queue.popleft()]
            for step in directions:
                candidate = current+step
                wrapped = tuple(candidate % dims)
                if wrapped in pending:
                    pending.remove(wrapped)
                    coords[wrapped] = candidate
                    queue.append(wrapped)
                elif wrapped in coords:
                    winding |= candidate != coords[wrapped]
        if winding.any():
            through += len(coords)
        if seeds and not seeds.isdisjoint(coords):
            accessible += len(coords)
        components.append(dict(voxels=len(coords), winding=winding.tolist()))
    area = 0.
    for k in range(3):
        i, j = (k+1)%3, (k+2)%3
        face = np.linalg.norm(np.cross(cell[i]/dims[i],cell[j]/dims[j]))
        area += np.count_nonzero(free != np.roll(free, 1, axis=k))*face
    return dict(void_fraction=float(free.mean()), through_fraction=through/free.size,
                clearance_a=clearance.reshape(dims), voxel_surface_a2=float(area),
                accessible_fraction=accessible/free.size if seeds else None,
                components=sorted(components, key=lambda r:-r["voxels"]))
