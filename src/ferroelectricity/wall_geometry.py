"""Coherent (100) reversal pairs and (101) twins of tetragonal ABO3."""

from itertools import product

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.interface.matching import match_lattices
from canvas.polarization.engine import E_A2_TO_C_M2, mapped_path

from .bias import relax, response
from .domains import partition, wall_profile


def parent(struct, p):
    """Check the ordered five-site parent before constructing a wall."""
    if not all(struct.pbc) or not np.all(struct.selective_mask):
        raise ValueError("Provide an unconstrained 3D polar primitive cell")
    ref, delta, _ = mapped_path(struct, p)
    b, _, _ = partition(ref, np.ones(3, int), p["b_site"])
    lengths = np.linalg.norm(ref.lattice, axis=1)
    basis = ref.lattice / lengths[:, None]
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1e-8, rtol=0) or (
        np.linalg.det(basis) < 0 or abs(lengths[0] - lengths[1]) > 1e-7
    ):
        raise ValueError("Require a right-handed tetragonal parent with polar c")
    delta -= delta.mean(0)
    if np.max(abs(delta @ basis[:2].T)) > 1e-5 or not np.any(abs(delta) > 1e-6):
        raise ValueError("Use a c-polar distortion of the nonpolar reference")
    return ref, b, basis


def references(struct, model, p):
    """Relax both variants at matched strain and check actual bound charge."""
    ref, b, axes = parent(struct, p)
    if not hasattr(model, "electric_response") or any(model.electric_field):
        raise ValueError("A wall needs a zero-field MACE-Field model")
    twin = p["wall_angle"] == 90
    idx = p["wall_axis"]
    x, z = axes[idx], axes[2]
    y = np.cross(z, x)
    a, c = np.linalg.norm(ref.lattice[[idx, 2]], axis=1)
    normal = c * x + a * z if twin else x.copy()
    normal /= np.linalg.norm(normal)
    tangent = np.cross(normal, y)
    reflect = np.eye(3) - 2 * np.outer(tangent, tangent)
    offsets = (ref.frac_coords - ref.frac_coords[b]) @ axes @ np.array([x, y, z]).T
    offsets = np.rint(2 * offsets).astype(int) % 2 * -0.5
    # The twin exchanges the two oxygen sublattices as well as the polar axis.
    swap = [np.flatnonzero(np.all(offsets == row[::-1], axis=1))[0] for row in offsets]
    first = np.array([a * x, a * y, c * z])
    second = first[[2, 1, 0]] @ reflect if twin else first.copy()
    lanes = []
    for lattice in (first, second):
        rows = np.array([lattice[1], lattice[2] - int(twin) * lattice[0]])
        lanes.append(rows @ np.array([y, tangent]).T)
    _, _, _, strain = match_lattices(*lanes, 0, 1, 1e-8)
    if not np.allclose(lanes[0], lanes[1], atol=1e-8, rtol=0):
        raise ValueError("Incompatible coherent wall nets")
    controls = dict(p, field_relax="positions", linear_response=True)
    plus, ra = relax(struct.copy(), model, controls)
    delta = minimum_image(plus.cartesian_coords - ref.cartesian_coords, ref.lattice)
    delta -= delta.mean(0)
    other = ref.copy()
    index = [idx, 1 - idx, 2]
    lattice = second[index].copy()
    if idx:
        lattice[0] *= -1
    other.lattice = lattice
    base = ref.frac_coords @ lattice
    other.cartesian_coords = base + (delta[swap] if twin else delta) @ reflect
    minus, rb = relax(other, model, controls)
    du = minimum_image(minus.cartesian_coords - base, lattice)
    du -= du.mean(0)
    pa, pb = (np.asarray(response(s, model)[1]) for s in (plus, minus))
    sigma = float((pa - pb) @ normal)
    if min(np.linalg.norm(pa), np.linalg.norm(pb)) <= p["domain_threshold"]:
        raise ValueError(
            "Relaxed reference is not polar enough to identify two domains"
        )
    if abs(sigma) > 1e-5 or not np.allclose(pb, pa @ reflect, atol=1e-5, rtol=0):
        raise ValueError("Charged or non-equivalent variants at the requested wall")
    if abs(pa @ z) < 0.999 * np.linalg.norm(pa):
        raise ValueError("The relaxed parent lost its c-axis orientation")
    record = dict(
        reference_energies_ev=[ra["energy_ev"], rb["energy_ev"]],
        reference_fmax_ev_a=[ra["fmax_ev_a"], rb["fmax_ev_a"]],
        polarization_c_m2=[pa.tolist(), pb.tolist()],
        bound_charge_c_m2=sigma,
        normal=normal.tolist(),
        plane=([int(idx == 0), idx, int(twin)]),
        in_plane_strain=strain.tolist(),
        plane_net_a=lanes[0].tolist(),
        actual_angle_deg=float(
            np.degrees(
                np.arccos(
                    np.clip(pa @ pb / np.linalg.norm(pa) / np.linalg.norm(pb), -1, 1)
                )
            )
        ),
    )
    return dict(
        ref=ref,
        bulk=(plus, minus),
        atom_ids=struct.site_properties.get("workflow_atom_id"),
        offsets=offsets,
        steps=np.array([first[0], second[0]]),
        y=first[1],
        t=first[2] - int(twin) * first[0],
        delta=np.array([delta, du]),
        axis=tangent * np.sign(pa @ z),
        normal=normal,
        twin=twin,
        record=record,
        born=model.electric_response(ref)["born_e"],
    )


def build(g, n, p, moved=False):
    """Tile parent sites using one continuous, piecewise affine lattice map."""
    twin = g["twin"]
    size = np.array([2 * n, *p["wall_repeat"]])
    i, j, k = grid = np.indices(size).reshape(3, -1)
    pair = p["wall_motion"] == "pair"
    start, end = int(moved and pair), n + int(moved)
    variant = np.ones(2 * n, int)
    variant[start:end] = 0
    steps = g["steps"][variant]
    origin = np.vstack((np.zeros(3), np.cumsum(steps, axis=0)))
    total = origin[-1].copy()
    if twin:
        total += n * g["t"]
    lattice = np.array([total, size[1] * g["y"], size[2] * g["t"]])
    ideal, positions, owners, planes = [], [], [], []
    shift = 0.5 if p["wall_center"] == "between" else 0.0
    for s, offset in enumerate(g["offsets"]):
        u, v, w = offset
        q = i + u + twin * w + shift
        h = np.floor(q).astype(int)
        periods, r = np.divmod(h, 2 * n)
        anchor = periods[:, None] * origin[-1] + origin[r] + (q - h)[:, None] * steps[r]
        base = anchor + (j + v)[:, None] * g["y"] + (k + w)[:, None] * g["t"]
        side = variant[r]
        opposite = np.where(q == h, variant[r - 1], side)
        dr = (g["delta"][side, s] + g["delta"][opposite, s]) / 2
        ideal.append(base)
        positions.append(base + dr)
        planes.append((q - shift) % (2 * n))
        # P15 cage weights in layer coordinates (x+z,y,z) for a (101) twin.
        neighbors = []
        for dx, dy, dz in product(*[(-1, 0) if f else (0,) for f in offset]):
            cells = grid.T + [dx + twin * dz, dy, dz]
            if twin:
                # The normal cell vector includes n extra in-plane translations.
                cells[:, 2] -= n * (cells[:, 0] // (2 * n))
            cells %= size
            neighbors.append(np.ravel_multi_index(cells.T, size))
        owners.append(neighbors)
    ref = g["ref"]
    cell = Structure._from_native(
        lattice=lattice,
        elements=np.repeat(ref.elements, int(size.prod())).tolist(),
        coords=np.vstack(positions),
        coords_are_cartesian=True,
    )
    if g["atom_ids"] is not None:
        # Carry the basis identity and image through the size-changing task.
        cell.add_site_property(
            "workflow_atom_id",
            [f"{atom}@{i},{j},{k}" for atom in g["atom_ids"] for i, j, k in grid.T],
        )
    if p["wall_pin"]:
        # Advancing a twin pair adds steps[1] - steps[0] to the first
        # core. The second core retains its registry at both endpoints.
        centers = [n + n // 2]
        if p.get("wall_anchor", "both") == "both":
            centers.append(n // 2)
        cell.selective_mask = np.repeat(
            (~np.isin(np.concatenate(planes), centers))[:, None], 3, axis=1
        )
    area = float(np.linalg.norm(np.cross(*lattice[1:])))
    return dict(
        cell=cell,
        ideal=np.vstack(ideal),
        owners=owners,
        area=area,
        size=size,
        step=cell.volume / (area * 2 * n),
        counts=(np.bincount(variant) * size[1:].prod()).tolist(),
    )


def _ordered_walls(walls, geom):
    """Use the same periodic wall identities for structural and polar signals."""
    n = geom["size"][0] // 2
    # The two crossings lie on opposite arcs between the domain cores.
    return sorted(
        walls,
        key=lambda w: (w["center_a"] / geom["step"] - n // 2) % (2 * n),
        reverse=True,
    )


def cage_centers(cell, geom, g):
    """Locate a twin pair from B displacements relative to six neighboring O."""
    xyz = cell.cartesian_coords.reshape(5, -1, 3)
    # The five-site parent has one B site, three face oxygens and one A.
    indices = np.count_nonzero(g["offsets"], axis=1)
    b = xyz[indices == 0][0]
    displacement = np.zeros(len(b))
    for oxygen in np.flatnonzero(indices == 1):
        # Visit both adjacent B sites, including repeated periodic neighbors.
        for ids in geom["owners"][oxygen]:
            bond = minimum_image(b[ids] - xyz[oxygen], cell.lattice)
            np.add.at(displacement, ids, bond @ g["axis"] / 6)
    values = displacement.reshape(geom["size"]).mean((1, 2))
    # Only remove roundoff in the geometric zero, in angstroms.
    resolution = np.spacing(np.linalg.norm(cell.lattice))
    values[abs(values) < resolution] = 0.0
    walls = wall_profile(values, geom["step"], resolution)
    if len(walls) != 2:
        raise ValueError("Cannot resolve two B-site cage crossings for the twin")
    return [w["center_a"] for w in _ordered_walls(walls, geom)]


def profile(cell, geom, g, p):
    """Track the signed tangential polarization in material layer coordinates."""
    delta = cell.cartesian_coords - geom["ideal"]
    shifts = minimum_image(delta, cell.lattice)
    shifts -= shifts.mean(0)
    limit = 0.25 * min(np.linalg.norm(g["ref"].lattice, axis=1))
    if np.max(np.linalg.norm(shifts, axis=1)) >= limit:
        # A rigid offset near half a period can split a single cluster.
        shifts = minimum_image(delta - delta[0], cell.lattice)
        shifts -= shifts.mean(0)
    if np.max(np.linalg.norm(shifts, axis=1)) >= limit:
        raise ValueError("Ambiguous ABO3 site identity in wall cell")
    shape = geom["size"]
    local = np.zeros((shape.prod(), 3))
    for z, du, shares in zip(g["born"], shifts.reshape(5, -1, 3), geom["owners"]):
        for ids in shares:
            np.add.at(local, ids, du @ z.T / len(shares))
    polar = local * E_A2_TO_C_M2 * shape.prod() / cell.volume
    vectors = polar.reshape(*shape, 3).mean((1, 2))
    values = vectors @ g["axis"]
    threshold = p["domain_threshold"]
    walls = wall_profile(values, geom["step"], threshold)
    if len(walls) != 2:
        raise ValueError(f"Expected two surviving walls, observed {len(walls)}")
    n = shape[0] // 2
    for row in (polar @ g["axis"]).reshape(shape[0], -1).T:
        if len(wall_profile(row, geom["step"], threshold)) != 2:
            raise ValueError("Inconsistent wall count between lateral columns")
        if row[n // 2] < threshold or row[n + n // 2] > -threshold:
            raise ValueError("Far-field order lost or globally reversed")
    ordered = _ordered_walls(walls, geom)
    return dict(
        layer_distance_a=(geom["step"] * np.arange(2 * n)).tolist(),
        local_p_c_m2=vectors.tolist(),
        projected_p_c_m2=values.tolist(),
        centers_a=[w["center_a"] for w in ordered],
        widths_a=[w["width_a"] for w in ordered],
        width_reason=[w["reason"] for w in ordered],
    )
