"""Per-site analysis with explicitly enumerated periodic images."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.local_structure.populations import clusters, occupancy, size_distribution
from canvas.local_structure.schema import resolve_local_structure_params
from canvas.md.neighborlist import neighbor_list
from canvas.md.ordering import _fit_affine, _qlm_neighbors


def _signature(graph, row):
    """Recognize the common-neighbor chains used by the four templates."""
    sub = graph[row][:, row]
    size = len(sub)
    degrees = sorted(sub.sum(axis=1))
    if degrees == [1, 1, 1, 1]:
        return 421
    if degrees == [0, 1, 1, 2]:
        return 422
    if size in (4, 5, 6) and degrees == [2] * size:
        # Exclude two disconnected triangles in a six-site graph.
        if size != 6 or not (sub[0] & sub[sub[0]]).any():
            return 111 * size
    return 0


def _nearest_shells(structure, missing):
    """Complete the 14 nearest images only where the radial list is too short.

    At layer m, any unvisited image has a fractional separation of at least
    m along one periodic axis. Dual-vector norms bound its distance below.
    """
    if not len(missing):
        return {}
    xyz = structure.cartesian_coords
    basis = structure.lattice[np.asarray(structure.pbc, dtype=bool)]
    dim = len(basis)
    if dim:
        dual = np.linalg.pinv(basis)
        spacing = 1 / np.linalg.norm(dual, axis=0).max()
        xyz = xyz - np.floor(xyz @ dual) @ basis
    tree = cKDTree(xyz)
    pending = missing
    best = np.empty((len(pending), 0, 3))
    result = {}
    layer = 0
    while len(pending):
        for image in product(range(-layer, layer + 1), repeat=dim):
            if layer and max(map(abs, image)) != layer:
                continue
            targets = xyz[pending] - np.asarray(image) @ basis
            _, ids = tree.query(targets, k=range(1, min(len(xyz), 15) + 1))
            if not any(image):
                ids = ids[ids != pending[:, None]].reshape(len(pending), -1)
            vectors = np.concatenate((best, xyz[ids] - targets[:, None]), axis=1)
            order = np.argsort(np.linalg.norm(vectors, axis=2), axis=1)[:, :14]
            best = np.take_along_axis(vectors, order[:, :, None], axis=1)
        if not dim:
            result.update(zip(pending, best))
            break
        if best.shape[1] == 14:
            done = np.linalg.norm(best[:, -1], axis=1) < layer * spacing
            result.update(zip(pending[done], best[done]))
            pending, best = pending[~done], best[~done]
        layer += 1
    return result


def _cna(vectors, radii, cutoff, adaptive):
    """Test close-packed and body-centered local shells independently."""
    for count in (12, 14):
        if len(vectors) < count:
            continue
        radius = cutoff
        if adaptive:
            lengths = radii[:count].copy()
            if count == 14:
                lengths[:8] *= 2 / np.sqrt(3)
            radius = lengths.mean() * (1 + np.sqrt(2)) / 2
        elif np.count_nonzero(radii < radius) != count:
            continue
        graph = cdist(vectors[:count], vectors[:count]) < radius
        np.fill_diagonal(graph, False)
        codes = Counter(_signature(graph, row) for row in graph)
        for label, expected in (
            ("FCC", {421: 12}),
            ("HCP", {421: 6, 422: 6}),
            ("ICO", {555: 12}),
            ("BCC", {444: 6, 666: 8}),
        ):
            if codes == expected:
                return label
    return "Other"


def _strain(structure, filename, cutoff, rows):
    """Fit F on full reference shells and return the Green-Lagrange tensor.

    Use minimum-image bond changes relative to the homogeneous cell map.
    Multiple images of a site are distinct observations in small cells.
    """
    ref = Structure.from_file(filename, backend="native")
    if not np.array_equal(ref.elements, structure.elements):
        raise ValueError("reference_structure must match atom count and species order.")
    if filename.suffix.lower() in (".xyz", ".extxyz"):
        if not np.array_equal(ref.pbc, structure.pbc):
            raise ValueError("Reference and current periodic axes differ.")
    ref.pbc = structure.pbc
    centers, ids, bonds = neighbor_list("ijD", ref, cutoff)
    if np.any(np.linalg.norm(bonds, axis=1) < 1e-10):
        raise ValueError("Coincident reference sites cannot define local strain.")
    cell_map = np.linalg.solve(ref.lattice, structure.lattice)
    offset = structure.cartesian_coords - ref.cartesian_coords @ cell_map
    current = bonds @ cell_map + minimum_image(
        offset[ids] - offset[centers], structure.lattice, structure.pbc
    )
    counts = np.bincount(centers, minlength=len(rows))
    start = 0
    for row, count in zip(rows, counts):
        group = slice(start, start + count)
        start += count
        rank, gradient, residual = _fit_affine(bonds[group], current[group])
        row.update(
            reference_neighbors=int(count),
            fit_rank=int(rank),
            deformation_gradient=None,
            strain=None,
            d2min_a2=None,
            shear_strain=None,
            hydrostatic_strain=None,
        )
        if rank < 3:
            continue
        strain = (gradient.T @ gradient - np.eye(3)) / 2
        mean = np.trace(strain) / 3
        shear = np.linalg.norm(strain - mean * np.eye(3)) / np.sqrt(2)
        row.update(
            deformation_gradient=gradient.tolist(),
            strain=strain.tolist(),
            d2min_a2=float(residual),
            shear_strain=float(shear),
            hydrostatic_strain=float(mean),
        )


def _grains(data, labels, minimum, rows):
    """Use PTM graph clustering and normalize grain IDs to 1-based labels."""
    import ovito
    from ovito.modifiers import GrainSegmentationModifier

    if len(rows) < minimum:
        for row in rows:
            row["grain_id"] = 0
        return []
    data.apply(GrainSegmentationModifier(min_grain_size=minimum, orphan_adoption=False))
    table = data.tables["grains"]
    shift = int(ovito.version >= (3, 17, 0))
    for row, gid in zip(rows, data.particles["Grain"]):
        row["grain_id"] = int(gid) + shift
    grains = []
    for i, size in enumerate(table["Grain Size"]):
        grains.append(
            dict(
                grain_id=i + 1,
                size=int(size),
                ptm=labels[int(table["Structure Type"][i])],
                orientation_xyzw=np.asarray(table["Orientation"][i]).tolist(),
            )
        )
    return grains


def _optional(structure, p, rows):
    """Run optional OVITO algorithms without importing Qt on the native path."""
    try:
        from ovito.data import DataCollection
    except ImportError as exc:
        raise ImportError(
            "PTM, grains and Voronoi require the optional OVITO Python package."
        ) from exc
    from ovito.modifiers import (
        PolyhedralTemplateMatchingModifier,
        VoronoiAnalysisModifier,
    )

    grains = None
    data = DataCollection()
    data.create_cell(
        np.column_stack([structure.lattice.T, np.zeros(3)]), pbc=tuple(structure.pbc)
    )
    data.create_particles().create_property("Position", data=structure.cartesian_coords)
    if p["calculate_ptm"]:
        mod = PolyhedralTemplateMatchingModifier(
            output_orientation=True,
            output_interatomic_distance=True,
            output_rmsd=True,
            rmsd_cutoff=p["ptm_rmsd_cutoff"],
        )
        for item in mod.structures:
            item.enabled = True
        data.apply(mod)
        labels = {item.id: item.name for item in mod.structures}
        for i, row in enumerate(rows):
            code = int(data.particles["Structure Type"][i])
            row.update(
                ptm=labels[code],
                orientation_xyzw=(
                    np.asarray(data.particles["Orientation"][i]).tolist()
                    if code
                    else None
                ),
                ptm_distance_a=(
                    float(data.particles["Interatomic Distance"][i]) if code else None
                ),
                rmsd=float(data.particles["RMSD"][i]) if code else None,
            )
        if p["calculate_faults"]:
            from ovito.modifiers import IdentifyFCCPlanarFaultsModifier

            data.apply(IdentifyFCCPlanarFaultsModifier())
            for row, code in zip(rows, data.particles["Planar Fault Type"]):
                row["fault_type"] = int(code)
        if p["calculate_grains"]:
            grains = _grains(data, labels, p["min_grain_size"], rows)
    if p["calculate_voronoi"]:
        if not all(structure.pbc):
            raise ValueError("Voronoi volumes require a fully periodic cell.")
        data.apply(VoronoiAnalysisModifier(compute_indices=True))
        for i, row in enumerate(rows):
            row.update(
                voronoi_neighbors=int(data.particles["Coordination"][i]),
                cavity_radius_a=float(data.particles["Cavity Radius"][i]),
                volume_a3=float(data.particles["Atomic Volume"][i]),
                voronoi_index=np.asarray(data.particles["Voronoi Index"][i]).tolist(),
            )
    return grains


def analyze_structure(structure, params=None):
    """Analyze a structure and save per-site JSON plus optional plots.

    Pass a CANVAS Structure and a local_structure parameter dictionary.
    The optional reference_structure must preserve the current atom order.
    Distances use Å. Missing shells and rank-deficient fits yield nulls.
    """
    p = resolve_local_structure_params(params)
    cutoff = p["neighbor_cutoff"]
    n = p["neighbor_count"]
    directory = Path((params or {}).get("__config_directory__", "."))
    centers, ids, delta, shifts = neighbor_list("ijDS", structure, cutoff)
    if np.any(np.linalg.norm(delta, axis=1) < 1e-10):
        raise ValueError("Coincident atoms cannot define bond directions.")
    graph = []
    rows = []
    a, b = np.triu_indices(n, 1)
    count = np.bincount(centers, minlength=structure.num_atoms)
    offsets = np.cumsum(count)
    shells = (
        _nearest_shells(structure, np.flatnonzero(count < 14))
        if p["adaptive_cna"]
        else {}
    )
    for i, indices in enumerate(np.split(np.arange(len(ids)), offsets[:-1])):
        # A fixed count may split an exactly tied shell. Break ties by
        # original site and integer image, never by neighbor-list traversal.
        distances = np.linalg.norm(delta[indices], axis=1)
        sx, sy, sz = shifts[indices].T
        indices = indices[np.lexsort((sz, sy, sx, ids[indices], distances))]
        vectors = delta[indices]
        radii = np.linalg.norm(vectors, axis=1)
        shell = shells.get(i, vectors)
        lengths = np.linalg.norm(shell, axis=1) if i in shells else radii
        graph.append(list(zip(ids[indices[:n]], vectors[:n])))
        csp = None
        if len(indices) >= n:
            weights = np.sum((vectors[a] + vectors[b]) ** 2, axis=1)
            csp = float(np.sort(weights)[: n // 2].sum())
        rows.append(
            dict(
                site=i + 1,
                element=structure.elements[i],
                neighbors=len(indices),
                cna=_cna(shell, lengths, cutoff, p["adaptive_cna"]),
                csp_a2=csp,
            )
        )
        if p["neighbor_details"]:
            rows[-1].update(
                neighbor_species=dict(
                    Counter(structure.elements[j] for j in ids[indices])
                ),
                bonds=[
                    dict(
                        site=int(ids[k]) + 1,
                        image=shifts[k].tolist(),
                        distance_a=float(r),
                    )
                    for k, r in zip(indices, radii)
                ],
            )
    for degree in (4, 6):
        q, counts = _qlm_neighbors(graph, degree)
        values = np.linalg.norm(q, axis=1) * np.sqrt(4 * np.pi / (2 * degree + 1))
        for row, value, count in zip(rows, values, counts):
            row[f"q{degree}"] = float(value) if count == n else None
    result = dict(sites=rows, counts=dict(Counter(r["cna"] for r in rows)))
    if p["calculate_clusters"]:
        groups = clusters(rows, centers, ids, p["cluster_element"])
        result["clusters"] = groups
        result["cluster_sizes"] = size_distribution(groups)
    if p["ws_reference"]:
        filename = directory / Path(p["ws_reference"]).expanduser()
        result["wigner_seitz"] = occupancy(structure, filename, rows)
    if p["reference_structure"]:
        ref = directory / Path(p["reference_structure"]).expanduser()
        _strain(structure, ref, cutoff, rows)
        result["invalid_fits"] = sum(row["fit_rank"] < 3 for row in rows)
    if p["calculate_ptm"] or p["calculate_voronoi"]:
        grains = _optional(structure, p, rows)
        if p["calculate_faults"]:
            names = ("non_hcp", "indeterminate", "intrinsic", "twin", "multilayer")
            counts = Counter(row["fault_type"] for row in rows)
            result["fault_counts"] = {name: counts[i] for i, name in enumerate(names)}
        if grains is not None:
            result["grain_sizes"] = size_distribution(grains)
            result["grains"] = grains
            result["unassigned"] = sum(row["grain_id"] == 0 for row in rows)
    if p["calculate_dxa"]:
        from canvas.local_structure.dislocations import _extract_series

        series = p["dxa_trajectory"]
        trajectory = directory / Path(series).expanduser() if series else None
        result["dxa"] = _extract_series(
            structure, p["dxa_lattice"], trajectory, p["dxa_frame_geometry"]
        )
    path = Path(f"{p['output_prefix']}_local_structure.json")
    if not path.is_absolute():
        path = directory / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if p["auto_plot"]:
        from canvas.local_structure.plotter import plot_sites

        plot_sites(rows, path.with_suffix(""))
        if p["calculate_dxa"]:
            from canvas.local_structure.plotter import plot_network

            plot_network(result["dxa"], path.with_suffix(""))
    return result
