"""Reference-based ABO3 local dipoles, periodic domains and wall profiles."""

from itertools import product

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.io.json_files import digest_file
from canvas.phonon.nac import WangNAC
from canvas.polarization.normalization import E_A2_TO_C_M2

from .sampling import directions, frames, rotation


def partition(ref, shape, b_site):
    """Split the B-centered cage among 1 B, 6 half O and 8 eighth A sites."""
    symbols = list(ref.elements)
    if (
        not all(ref.pbc)
        or len(symbols) != 5
        or symbols.count(b_site) != 1
        or symbols.count("O") != 3
        or b_site == "O"
    ):
        raise ValueError("Expected one ideal five-site ABO3 polar_reference")
    b = symbols.index(b_site)
    offsets = ref.frac_coords - ref.frac_coords[b]
    scaled = np.rint(2 * offsets).astype(int)
    if (
        not np.allclose(2 * offsets, scaled, rtol=0, atol=1e-6)
        or len(set(map(tuple, scaled % 2))) != 5
    ):
        raise ValueError(
            "Require ideal corner A, body B and three distinct face O sites"
        )
    grid = np.indices(shape).reshape(3, -1).T
    owners = []
    for index, doubled in enumerate(scaled):
        count = int(sum(doubled % 2))
        if count != (0 if index == b else 1 if symbols[index] == "O" else 3):
            raise ValueError("Inconsistent B-centered perovskite topology")
        offsets = list(product(*[sorted({v // 2, (v + 1) // 2}) for v in doubled]))
        cells = (grid[:, None] + offsets) % shape
        owners.append(np.ravel_multi_index(cells.transpose(2, 0, 1), shape))
    return b, grid, owners


def map_sites(frame, ref, shape, b):
    """Index atoms by reference basis and cell, rejecting site exchanges.

    The circular mean of B coordinates defines an origin modulo one
    primitive translation. All residual displacements use exact images.
    """
    n = int(np.prod(shape))
    if frame.num_atoms != 5 * n or not all(frame.pbc):
        raise ValueError("Structure must match polar_supercell and 3D ABO3 reference")
    labels = np.asarray(frame.elements)
    frac = frame.frac_coords * shape
    lattice = frame.lattice / shape[:, None]
    phase = frac[labels == ref.elements[b]] - ref.frac_coords[b]
    if len(phase) != n:
        raise ValueError("Incorrect B-site count")
    mean = np.exp(2j * np.pi * phase).mean(0)
    if min(abs(mean)) < 0.5:
        raise ValueError("Ambiguous B-site origin")
    origin = np.angle(mean) / (2 * np.pi)
    # The half-plane separation bounds the distance to a competing site.
    limit = 0.25 / np.linalg.norm(np.linalg.inv(lattice), axis=0).max()
    mapping = np.full((5, n), -1, int)
    shifts = np.zeros((5, n, 3))
    for basis, symbol in enumerate(ref.elements):
        atoms = np.flatnonzero(labels == symbol)
        d = frac[atoms] - origin - ref.frac_coords[basis]
        du = minimum_image(d @ lattice, lattice)
        keep = np.linalg.norm(du, axis=1) < limit
        site = np.rint(d[keep] - du[keep] @ np.linalg.inv(lattice)).astype(int) % shape
        idx = np.ravel_multi_index(site.T, shape)
        if len(np.unique(idx)) != n or len(idx) != n:
            raise ValueError(
                "Ambiguous or missing local site. Check the reference and atomic motion"
            )
        shifts[basis, idx] = du[keep]
        mapping[basis, idx] = atoms[keep]
    if len(np.unique(mapping)) != 5 * n:
        raise ValueError("Local mapping is not one to one")
    return mapping, shifts - shifts.mean(axis=(0, 1))


def connected(labels, shape):
    """Count face-connected domains, with wraparound on all three axes."""
    ids = np.zeros(len(labels), int)
    counts = []
    for first, label in enumerate(labels):
        if label == 0 or ids[first]:
            continue
        stack = [first]
        cluster = len(counts) + 1
        ids[first] = cluster
        size = 0
        while stack:
            point = stack.pop()
            size += 1
            pos = np.array(np.unravel_index(point, shape))
            for direction in np.eye(3, dtype=int):
                for step in (-1, 1):
                    k = np.ravel_multi_index((pos + step * direction) % shape, shape)
                    if not ids[k] and labels[k] == label:
                        ids[k] = cluster
                        stack.append(k)
        counts.append(dict(component=cluster, label=int(label), cells=size))
    return ids.tolist(), counts


def wall_profile(values, spacing, threshold):
    """Locate periodic sign changes and resolved 10–90% transitions.

    Require two plateau samples per side within 5% of the corresponding
    extremum, a monotone transition and at least two interior samples.
    """
    v = np.asarray(values, float)
    n = len(v)
    active = np.flatnonzero(abs(v) >= threshold)
    walls = []
    for a, b in zip(active, np.roll(active, -1)):
        if v[a] * v[b] >= 0:
            continue
        sign = np.sign(v[b])
        end = (b - a) % n
        local = sign * v[(a + np.arange(end + 1)) % n]
        crossings = np.flatnonzero((local[:-1] < 0) & (local[1:] >= 0))
        if len(crossings) != 1:
            continue
        k = int(crossings[0])
        center = a + k - local[k] / (local[k + 1] - local[k])
        if local[k + 1] == 0:
            zeros = np.flatnonzero(local == 0)
            center = a + float(np.mean(zeros))
        width = None
        if n >= 8:
            x = np.arange(-n + 1, n + 1)
            y = sign * v[(a + x) % n]
            left = np.flatnonzero((x <= 0) & (y <= 0.95 * y.min()))
            right = np.flatnonzero((x >= end) & (y >= 0.95 * y.max()))
            if len(left) >= 2 and len(right) >= 2:
                i, j = left[-1], right[0]
                segment = y[i : j + 1]
                levels = y.min() + np.array([0.1, 0.9]) * np.ptp(y)
                if (
                    left[-2] == i - 1
                    and right[1] == j + 1
                    and j - i < n
                    and np.all(np.diff(segment) >= 0)
                    and sum((segment > levels[0]) & (segment < levels[1])) >= 2
                ):
                    width = float(
                        np.diff(np.interp(levels, segment, x[i : j + 1]))[0] * spacing
                    )
        walls.append(
            dict(
                center_a=float(center % n * spacing),
                width_a=width,
                reason=(
                    None
                    if width is not None
                    else "unresolved plateaus or insufficient samples"
                ),
            )
        )
    return walls


def analyze(frame, ref, shape, topology, born, p):
    """Compute nonaffine vectors in the current laboratory frame."""
    b, grid, owners = topology
    mapping, du = map_sites(frame, ref, shape, b)
    rot = rotation(shape[:, None] * ref.lattice, frame.lattice)
    n = len(grid)
    volume = frame.volume / n
    axes = directions(p["polar_axis"])[0]
    if born is None:
        # Distortion = B displacement minus the mean of its six oxygens.
        contributions = du.copy()
        for i, symbol in enumerate(ref.elements):
            if i != b:
                contributions[i] *= -1 / 3 if symbol == "O" else 0.0
    else:
        contributions = np.einsum("sij,snj->sni", rot @ born @ rot.T, du)
    local = np.zeros((n, 3))
    for shares, values in zip(owners, contributions):
        for indices in shares.T:
            np.add.at(local, indices, values / shares.shape[1])
    reference_total = contributions.sum(axis=(0, 1))
    np.testing.assert_allclose(local.sum(0), reference_total, rtol=1e-11, atol=1e-10)
    vectors = local if born is None else E_A2_TO_C_M2 * local / volume
    choices = p["domain_axes"] if p["domain_axes"] is not None else [axes, -axes]
    unit = directions(choices) @ rot.T
    cos = vectors @ unit.T / np.maximum(np.linalg.norm(vectors, axis=1)[:, None], 1e-30)
    close = cos >= np.cos(np.deg2rad(p["domain_angle"]))
    resolved = (np.linalg.norm(vectors, axis=1) >= p["domain_threshold"]) & (
        close.sum(1) == 1
    )
    labels = np.where(resolved, cos.argmax(1) + 1, 0)
    components, counts = connected(labels, shape)
    axis = p["wall_axis"]
    normal = np.linalg.inv(frame.lattice)[:, axis]
    spacing = 1 / (np.linalg.norm(normal) * shape[axis])
    normal = normal / np.linalg.norm(normal)
    profile = (
        (vectors @ (rot @ axes))
        .reshape(tuple(shape))
        .mean(axis=tuple(i for i in range(3) if i != axis))
    )
    origin = ref.frac_coords[b]
    centers = ((grid + origin) % shape / shape) @ frame.lattice
    x = int(np.argmax(abs(normal)))
    y = max((i for i in range(3) if i != x), key=lambda i: abs((rot @ axes)[i]))
    row = dict(
        quantity="distortion" if born is None else "ΔP",
        centers_a=centers.tolist(),
        lattice_a=frame.lattice.tolist(),
        indices=grid.tolist(),
        atom_map=mapping.T.tolist(),
        vectors=vectors.tolist(),
        labels=labels.tolist(),
        components=components,
        clusters=counts,
        fractions=(np.bincount(labels, minlength=len(unit) + 1) / n).tolist(),
        directions=unit.tolist(),
        normal=normal.tolist(),
        distance_a=(np.arange(len(profile)) * spacing).tolist(),
        profile=profile.tolist(),
        walls=wall_profile(profile, spacing, p["domain_threshold"]),
        plot_axes=[x, y],
    )
    if born is not None:
        row.update(
            dipoles_e_a=local.tolist(),
            total_e_a=reference_total.tolist(),
            linear_p=vectors.mean(0).tolist(),
            volume_a3=volume,
        )
    return row


def local_polarization(cell, potential, p, prefix):
    """Analyze one static cell or each frame against the same ideal basis."""
    ref = Structure.from_file(p["polar_reference"], backend=None)
    shape = np.asarray(p["polar_supercell"])
    topology = partition(ref, shape, p["b_site"])
    born = None
    provenance = dict(reference_sha256=digest_file(p["polar_reference"]))
    if p.get("born_file"):
        born = WangNAC.from_file(p["born_file"]).born
        provenance["born_sha256"] = digest_file(p["born_file"])
    elif p["local_model_born"]:
        if not hasattr(potential, "electric_response"):
            raise ValueError("local_model_born requires MACE-Field")
        born = potential.electric_response(ref)["born_e"]
        provenance.update(
            model_sha256=digest_file(potential.model_path),
            head=potential.dataset_type,
            field_v_a=list(potential.electric_field),
        )
    if born is not None and (
        np.shape(born) != (5, 3, 3) or not np.isfinite(born).all()
    ):
        raise ValueError("Expected five finite reference Born tensors")
    source = p["polar_trajectory"]
    if source:
        provenance["trajectory_sha256"] = digest_file(source)
    stream = frames(source) if source else [(0, 0, 0.0, cell, {})]
    samples = []
    previous = {}
    for run, step, time, frame, meta in stream:
        row = analyze(frame, ref, shape, topology, born, p)
        if run in previous and row["atom_map"] != previous[run]:
            raise ValueError(
                "Inconsistent local site identities between trajectory frames"
            )
        previous[run] = row["atom_map"]
        row.update(run=run, step=step, time_fs=time)
        if p["local_model_born"]:
            if "field_v_a" in meta and not np.array_equal(
                np.asarray(meta["field_v_a"].split(), dtype=float),
                potential.electric_field,
            ):
                raise ValueError("Local trajectory field differs from model")
            base = ref.copy()
            base.lattice = frame.lattice / shape[:, None]

            def response(struct):
                return potential.electric_response(struct, tensors=False)[
                    "polarization_e_a2"
                ]

            direct = (response(frame) - response(base)) * E_A2_TO_C_M2
            row.update(
                direct_p=direct.tolist(), residual=(direct - row["linear_p"]).tolist()
            )
        samples.append(row)
    return dict(
        fe_mode="local_polarization",
        status="analyzed",
        schema_version=1,
        units=dict(vector="Å" if born is None else "C/m²", distance="Å", time="fs"),
        conditions=dict(
            supercell=shape.tolist(),
            domain_threshold=p["domain_threshold"],
            domain_angle=p["domain_angle"],
            wall_axis=p["wall_axis"],
            axis=p["polar_axis"],
            born_e=None if born is None else born.tolist(),
        ),
        diagnostics=dict(
            method="B minus oxygen cage" if born is None else "linear Born",
            charge_sum=None if born is None else born.sum(0).tolist(),
            unclassified_label=0,
        ),
        provenance=provenance,
        samples=samples,
    )
