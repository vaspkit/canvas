"""Row-vector geometry maps for traced structure edits."""

import numpy as np


def atom_correspondence(parent, child, *, rotation=None, origin=None,
                        tolerance=1e-7):
    """Find unique parent sites and integer images, without guessing ties.

    Rows of parent.lattice are in angstrom. For a proper Cartesian rotation
    R, x_child = (x_parent + n @ lattice) @ R.T + origin. A vacancy removes
    a row, and replicated cells can map many rows to one parent. An unresolved
    row carries index -1 and its reason, never a nearest-site assignment.
    """
    rotation = np.asarray(np.eye(3) if rotation is None else rotation, float)
    origin = np.asarray(np.zeros(3) if origin is None else origin, float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
            or np.linalg.det(rotation) < 0):
        raise ValueError("A proper orthonormal Cartesian rotation is required")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Origin must be a Cartesian three-vector in angstrom")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Positive mapping tolerance required")
    if tuple(parent.pbc) != tuple(child.pbc):
        raise ValueError("Parent and child PBC must agree")
    from canvas.core.geometry import minimum_image

    cell = parent.lattice
    inverse = np.linalg.inv(cell)
    xyz = parent.cartesian_coords
    species = np.asarray(parent.elements)
    indices = np.full(child.num_atoms, -1, int)
    images = np.zeros((child.num_atoms, 3), int)
    reasons = []
    for i, pos in enumerate((child.cartesian_coords - origin) @ rotation):
        ids = np.flatnonzero(species == child.elements[i])
        if len(ids):
            delta = pos - xyz[ids]
            nearest = minimum_image(delta, cell, parent.pbc)
            match = np.flatnonzero(np.linalg.norm(nearest, axis=1) <= tolerance)
            if len(match) == 1:
                j = match[0]
                indices[i] = ids[j]
                images[i] = np.rint((delta[j] - nearest[j]) @ inverse).astype(int)
                reasons.append("unique")
                continue
            if len(match):
                reasons.append("ambiguous")
                continue
        reasons.append("unmatched")
    return dict(parent_indices=indices, lattice_images=images, status=reasons,
                cell_transform=child.lattice @ rotation @ inverse,
                rotation=rotation.copy(), origin_angstrom=origin.copy())


def map_site_values(mapping, values, kind):
    """Reindex scalars, rotate polar vectors/tensors or constraint projectors.

    A free-axis mask represents P=diag(mask) in its Cartesian basis. R P R^T
    need not be diagonal. Returning the projector preserves tilted constraints.
    """
    indices = np.asarray(mapping["parent_indices"])
    if np.any(indices < 0):
        raise ValueError("Resolve all ambiguous or unmatched atoms first")
    array = np.asarray(values)
    shapes = {"scalar": (), "vector": (3,), "tensor": (3, 3), "mask": (3,)}
    if (not array.ndim or array.shape[1:] != shapes.get(kind)
            or len(array) <= indices.max(initial=-1)):
        raise ValueError("Invalid parent field shape or kind")
    selected = array[indices]
    rotation = mapping["rotation"]
    if kind == "scalar":
        return selected
    if kind == "vector":
        return selected @ rotation.T
    if kind == "mask":
        if not np.isin(selected, [0, 1]).all():
            raise ValueError("A free-axis mask requires Boolean components")
        selected = selected[:, :, None] * np.eye(3)
    return rotation @ selected @ rotation.T
