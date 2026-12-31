"""Minimum-image collective coordinates and analytical Cartesian derivatives."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.md.bias import _bond_coordinate


def _indices(group, n):
    if (
        not isinstance(group, list)
        or not group
        or any(type(i) is not int or not 1 <= i <= n for i in group)
        or len(set(group)) != len(group)
    ):
        raise ValueError("Supply distinct one-based atom indices in each CV group.")
    return np.asarray(group) - 1


def _torsion(bonds):
    """Signed angle between consecutive plane normals and its four derivatives."""
    a, b, c = bonds
    left, right = np.cross(a, b), np.cross(b, c)
    length = np.linalg.norm(b)
    if min(length, np.linalg.norm(left), np.linalg.norm(right)) < 1e-12:
        raise ValueError("Undefined dihedral for collinear or coincident sites.")
    phi = np.arctan2(np.cross(left, right) @ b / length, left @ right)
    first = -length * left / (left @ left)
    last = length * right / (right @ right)
    mid = ((a @ b) * first - (c @ b) * last) / (b @ b)
    return phi, np.array([first, -first - mid, mid - last, last])


def collective_variable(structure, spec):
    """Return a scalar and its N by 3 Jacobian using one-based selection."""
    if not isinstance(spec, dict):
        raise ValueError("Each CV must be a mapping with a kind.")
    kind = spec.get("kind")
    xyz = structure.cartesian_coords

    def image(delta):
        return minimum_image(delta, structure.lattice, structure.pbc)

    gradient = np.zeros_like(xyz, dtype=float)
    if kind == "path":
        ids = _indices(spec.get("atoms"), len(xyz))
        nodes = np.asarray(spec.get("nodes_a"), float)
        width = spec.get("width_a")
        if (nodes.ndim != 3 or nodes.shape[1:] != (len(ids),3) or len(nodes) < 2
                or not np.isfinite(nodes).all() or not isinstance(width,(int,float))
                or not 0 < width < np.inf):
            raise ValueError("Use at least two labelled path images and a positive width in Å.")
        dx = image(xyz[ids]-nodes)
        d2 = np.sum(dx**2,axis=(1,2))/len(ids)
        weight = np.exp(-.5*(d2-d2.min())/width**2)
        weight /= weight.sum()
        grid = np.linspace(0.,1.,len(nodes))
        cv = weight @ grid
        gradient[ids] = -np.einsum("i,ijk->jk",weight*(grid-cv),dx)/(width**2*len(ids))
        return float(cv), gradient
    if kind == "projection":
        ids = _indices(spec.get("atoms"), len(xyz))
        axis = np.asarray(spec.get("direction"), float)
        if (len(ids) != 2 or axis.shape != (3,) or not np.isfinite(axis).all()
                or np.linalg.norm(axis) < 1e-12):
            raise ValueError("Projection requires two atoms and a finite direction")
        axis = axis / np.linalg.norm(axis)
        gradient[ids] = [-axis, axis]
        return float(image(xyz[ids[1]]-xyz[ids[0]]) @ axis), gradient
    if kind in ("distance", "angle", "dihedral"):
        ids = _indices(spec.get("atoms"), len(xyz))
        if (
            set(spec) != {"kind", "atoms"}
            or len(ids) != {"distance": 2, "angle": 3, "dihedral": 4}[kind]
        ):
            raise ValueError("Check the atom count and keys for " + kind)
        if kind != "dihedral":
            return _bond_coordinate(structure, spec["atoms"])
        value, gradient[ids] = _torsion(image(np.diff(xyz[ids], axis=0)))
        return float(value), gradient
    if kind not in ("com_distance", "coordination", "contacts"):
        raise ValueError("Unknown collective variable kind.")
    keys = {"kind", "group_a", "group_b"}
    if kind != "com_distance":
        keys.add("r0")
    if set(spec) != keys:
        raise ValueError(f"{kind} requires {sorted(keys)}.")
    a, b = (_indices(spec[k], len(xyz)) for k in ("group_a", "group_b"))
    if np.intersect1d(a, b).size:
        raise ValueError("CV groups must be disjoint.")
    if kind == "com_distance":

        def center(group):
            mass = np.asarray(structure.masses)[group]
            weights = mass / mass.sum()
            origin = xyz[group[0]]
            return origin + weights @ image(xyz[group] - origin), weights

        x, wa = center(a)
        y, wb = center(b)
        d = image(x - y)
        length = np.linalg.norm(d)
        if length < 1e-12:
            raise ValueError("The two centers of mass coincide.")
        gradient[a] = wa[:, None] * d / length
        gradient[b] = -wb[:, None] * d / length
        return float(length), gradient
    r0 = spec["r0"]
    if type(r0) not in (int, float) or not np.isfinite(r0) or r0 <= 0:
        raise ValueError("Supply a positive finite switching distance r0 in angstrom.")
    delta = image(xyz[a, None] - xyz[b])
    z = np.sum(delta**2, axis=-1) / r0**2
    switch = 1 / (1 + z**3)
    norm = len(a) if kind == "coordination" else 1
    deriv = (-6 * z**2 * switch**2 / (r0**2 * norm))[..., None] * delta
    gradient[a] = deriv.sum(axis=1)
    gradient[b] = -deriv.sum(axis=0)
    return float(switch.sum() / norm), gradient


def displacement(values, centers, periodic):
    """Wrap torsion differences in radians, including broadcast grid inputs."""
    delta = np.asarray(values) - np.asarray(centers)
    return np.where(periodic, (delta + np.pi) % (2 * np.pi) - np.pi, delta)


def evaluate_cvs(structure, specs):
    """Evaluate a small vector of coordinates on a single snapshot."""
    values, jacobian = zip(*(collective_variable(structure, s) for s in specs))
    return np.asarray(values), np.asarray(jacobian)


def restraint(values, jacobian, row, periodic):
    """Independent harmonic springs with alternating centers and stiffnesses."""
    diff = displacement(values, row[::2], periodic)
    slopes = diff * row[1::2]
    return float(0.5 * slopes @ diff), -np.einsum("i,ijk->jk", slopes, jacobian)
