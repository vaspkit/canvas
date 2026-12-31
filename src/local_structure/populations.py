"""Connected components and nearest reference-site populations."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from canvas.core.structure import Structure


def size_distribution(groups):
    """Count groups by atom population, excluding unassigned sites."""
    counts = Counter(group["size"] for group in groups)
    return [{"size": n, "count": counts[n]} for n in sorted(counts)]


def clusters(rows, centers, ids, element):
    """Label the induced cutoff graph by decreasing size, then input order."""
    active = np.array([not element or row["element"] == element for row in rows])
    if not active.any():
        raise ValueError(f"cluster_element '{element}' is absent from the structure.")
    total = len(rows)
    edges = csr_matrix(
        (np.ones(len(ids), dtype=bool), (centers, ids)), shape=(total, total)
    )
    _, labels = connected_components(edges[active][:, active], directed=False)
    sizes = np.bincount(labels)
    order = np.argsort(-sizes, kind="stable")
    numbers = np.zeros(total, dtype=int)
    numbers[active] = np.argsort(order)[labels] + 1
    for row, number in zip(rows, numbers):
        row["cluster_id"] = int(number)
    return [
        dict(cluster_id=i + 1, size=int(sizes[j])) for i, j in enumerate(order)
    ]


def _nearest_sites(points, sites, basis):
    """Bound the unvisited images by the smallest periodic plane spacing."""
    dim = len(basis)
    if dim:
        dual = np.linalg.pinv(basis)
        spacing = 1 / np.linalg.norm(dual, axis=0).max()
        points = points - np.floor(points @ dual) @ basis
        sites = sites - np.floor(sites @ dual) @ basis
    tree = cKDTree(sites)
    if len(sites) > 1 and tree.query_pairs(1e-10):
        raise ValueError("Remove duplicate Wigner-Seitz reference sites.")
    distance = np.full(len(points), np.inf)
    owner = np.full(len(points), -1)
    tied = np.zeros(len(points), dtype=bool)
    layer = 0
    while True:
        for image in product(range(-layer, layer + 1), repeat=dim):
            if layer and max(map(abs, image)) != layer:
                continue
            dist, index = tree.query(points - np.asarray(image) @ basis, k=2)
            best = dist[:, 0]
            closer = best < distance - 1e-10
            tied[closer] = False
            tied |= (np.abs(best - distance) <= 1e-10) & (index[:, 0] != owner)
            tied |= (best <= distance + 1e-10) & (dist[:, 1] - best <= 1e-10)
            owner[closer] = index[closer, 0]
            distance[closer] = best[closer]
        if not dim or layer * spacing > distance.max() + 1e-10:
            break
        layer += 1
    if tied.any():
        atom = int(np.flatnonzero(tied)[0]) + 1
        raise ValueError(
            f"Atom {atom} lies on a Wigner-Seitz boundary. Check alignment."
        )
    return owner, distance


def occupancy(structure, filename, rows):
    """Map the current cell to the reference and count atoms per lattice site."""
    ref = Structure.from_file(filename, backend="native")
    if filename.suffix.lower() in (".xyz", ".extxyz"):
        if not np.array_equal(ref.pbc, structure.pbc):
            raise ValueError("Reference and current periodic axes differ.")
    transform = np.linalg.solve(structure.lattice, ref.lattice)
    owner, distances = _nearest_sites(
        structure.cartesian_coords @ transform,
        ref.cartesian_coords,
        ref.lattice[np.asarray(structure.pbc, dtype=bool)],
    )
    populations = [Counter() for _ in ref.elements]
    for row, index, distance in zip(rows, owner, distances):
        populations[index][row["element"]] += 1
        row.update(ws_site=int(index) + 1, ws_distance_a=float(distance))
    sites = []
    for i, (element, species) in enumerate(zip(ref.elements, populations)):
        n = sum(species.values())
        sites.append(dict(
            site=i + 1, element=element, occupancy=n, species=dict(species),
            substitution=n == 1 and element not in species,
        ))
    return dict(
        sites=sites,
        vacancies=sum(s["occupancy"] == 0 for s in sites),
        interstitials=sum(max(0, s["occupancy"] - 1) for s in sites),
        substitutions=sum(s["substitution"] for s in sites),
    )


def track_groups(frames, cell, pbc=(True, True, True)):
    """Track groups by persistent member IDs and their supplied Cartesian centers.

    Each group has keys atom_ids and center_a. One-to-one overlap retains
    identity. Splits and mergers start new tracks with explicit parent links.
    """
    from canvas.core.geometry import minimum_image

    previous, events, tracked = [], [], []
    serial = 0
    for t, groups in enumerate(frames):
        seen, current = set(), []
        for group in groups:
            ids = group.get("atom_ids")
            if not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("Ambiguous group identity. Supply unique persistent member IDs.")
            seen.update(ids)
            center = np.asarray(group["center_a"], float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError("Require a resolved Cartesian group center.")
            parents = [old for old in previous if set(old["atom_ids"]).intersection(ids)]
            current.append(dict(atom_ids=sorted(ids), center_a=center, parents=parents))
        children = {row["id"]:sum(any(x["id"] == row["id"] for x in g["parents"]) for g in current)
                    for row in previous}
        for old in previous:
            if not children[old["id"]]:
                events.append(dict(frame=t, kind="annihilation", id=old["id"]))
        for row in sorted(current,key=lambda r:r["atom_ids"]):
            parents = row.pop("parents")
            origins = [x["id"] for x in parents]
            if len(origins) == 1 and children[origins[0]] == 1:
                row["id"] = origins[0]
                dx = row["center_a"]-parents[0]["center_a"]
                step = minimum_image(dx, cell, pbc)
                if not np.allclose(dx,step,rtol=0,atol=1e-9):
                    events.append(dict(frame=t,kind="boundary_crossing",id=row["id"],
                                       image_shift=np.rint((step-dx)@np.linalg.inv(cell)).astype(int).tolist()))
            else:
                row["id"] = serial
                serial += 1
                types = ["nucleation"] if not origins else []
                if len(origins) > 1:
                    types.append("merge")
                if any(children[i] > 1 for i in origins):
                    types.append("split")
                for kind in types:
                    events.append(dict(frame=t,kind=kind,id=row["id"],parents=origins))
        tracked.append([row["id"] for row in current])
        previous = current
    return dict(track_ids=tracked, events=events)
