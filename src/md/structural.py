"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.structural
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Universal Atom Selection Integration:
   - Integrates AtomSelector engine to resolve 1-based index expressions ('1-16', '1-16, 33').
   - Supports chemical element unions ('Fe, H', 'Mo'), wildcards ('all', '*'), and AtomGroup objects.
2. Radial Distribution Function (RDF, g_ab(r)) via Supercell Expansion:
   - Replicates unit cell periodic boundary images beyond standard Minimum Image Convention (MIC).
   - Accurately computes pair distributions when r_max > L / 2 without artificial box-edge dropoff.
   - Rigorously normalizes g(r) -> 1.0 for large distances matching VASPKIT get_rdf_selected_atoms.
3. Cumulative Coordination Number (N_ab(r)):
   - Integrates radial density profiles using discrete shell integration:
     N(r) = 4 * pi * rho_B * int_0^r s^2 * g(s) ds
4. Bond Angle Distribution Function (BADF / ADF, P(theta)):
   - Triplet bond-angle probability distribution within a configurable cutoff radius.

Mathematical & Theoretical Foundations:
========================================
1. Dynamic Supercell Expansion Factor (VASPKIT Formulation):
       n_a = floor[ r_max / (|a| * cos_alpha) ] + 1
       n_b = floor[ r_max / (|b| * cos_beta) ] + 1
       n_c = floor[ r_max / (|c| * cos_gamma) ] + 1
   Any neighbor coordinate is translated by:
       r_{B, expanded} = ( s_B + n ) * H,  where n in [-n_x, n_x] x [-n_y, n_y] x [-n_z, n_z]

2. Pair Correlation Function Normalization:
       dv(r) = (4/3) * pi * [ (r + dr)^3 - r^3 ]
       density_B = N_B / <Volume>
       g_{AB}(r) = hist_{AB}(r) / [ density_B * dv(r) * N_frames * N_A ]
   Self-interaction safeguard:
       delta_r >= 1e-5 Angstrom (strictly excludes the atom paired with itself at origin).
"""

from __future__ import annotations

import itertools
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from canvas.core import _native
from canvas.core.execution import ordered_map
from canvas.md._geometry import pair_distances, selection, validate_trajectory

try:
    from canvas.core.selector import AtomGroup, AtomSelector
except ImportError:
    try:
        from canvas.utils.selector import AtomGroup, AtomSelector
    except ImportError:
        from canvas.selector import AtomGroup, AtomSelector


def _resolve_atom_indices(
    selection: Union[str, Sequence[int], np.ndarray, Any],
    elements: List[str],
) -> np.ndarray:
    """
    Resolves atom selections into zero-based integer index arrays.

    Parameters
    ----------
    selection : Union[str, Sequence[int], np.ndarray, Any]
        Selection input (index string, list of ints, or AtomGroup).
    elements : List[str]
        List of element symbols for all atoms in the structure.

    Returns
    -------
    np.ndarray
        1D array of resolved zero-based integer indices.
    """
    num_atoms = len(elements)

    if hasattr(selection, "indices"):
        return _resolve_atom_indices(np.asarray(selection.indices), elements)

    if isinstance(selection, (list, tuple, np.ndarray, range)):
        raw_indices = np.asarray(selection)
        if not np.issubdtype(raw_indices.dtype, np.integer):
            raise ValueError("Atom indices must be integers.")
        indices = np.asarray(selection, dtype=np.int64)
        if len(indices) == 0:
            raise ValueError(f"Atom selection '{selection}' matched 0 atoms.")
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= num_atoms):
            raise ValueError("Atom selection contains out-of-range indices.")
        return np.unique(indices)

    if isinstance(selection, str):
        sel_str = selection.strip()

        if ";" in sel_str:
            raise ValueError("Resolve multiple channels with AtomSelector.resolve_groups before analysis.")
        parsed_indices = AtomSelector.parse_index_expression(sel_str, num_atoms, elements)
        if parsed_indices:
            return np.asarray(parsed_indices, dtype=np.int64)

    raise ValueError(
        f"Atom selection '{selection}' matched 0 atoms in system with {num_atoms} atoms."
    )


def _image_sites(coords, cell, center_indices, neighbor_indices, cutoff, pbc, prune):
    """Enumerate all periodic images inside a sphere, including self images."""
    flags = np.asarray(pbc, dtype=bool)
    cell = np.asarray(cell, dtype=float)
    if flags.shape != (3,) or cell.shape != (3, 3) or not np.all(np.isfinite(cell)) or abs(np.linalg.det(cell)) < 1e-10:
        raise ValueError("A finite nonsingular cell and three PBC flags are required.")
    inv = np.linalg.inv(cell)
    frac = np.asarray(coords) @ inv
    frac[:, flags] %= 1.0
    positions = frac @ cell
    bounds = np.where(flags, np.ceil(cutoff * np.linalg.norm(inv, axis=0)).astype(int) + 1, 0)
    if np.prod(2.0 * bounds + 1) * max(1, len(neighbor_indices)) > 2000000:
        raise ValueError("Neighbor image search is too large; reduce cutoff or use a better conditioned cell.")
    shifts = np.array(list(itertools.product(*(range(-n, n + 1) for n in bounds))), dtype=int)
    translations = shifts @ cell
    if prune and len(center_indices) and len(neighbor_indices):
        # Remove only disjoint image boxes. Include a conservative roundoff
        # margin, then let the original kd-tree decide cutoff membership.
        centers, base = positions[center_indices], positions[neighbor_indices]
        scale = max(1., np.max(abs(positions)), np.max(abs(translations)))
        margin = cutoff + 16 * np.finfo(float).eps * scale
        low = centers.min(axis=0) - base.max(axis=0) - margin
        high = centers.max(axis=0) - base.min(axis=0) + margin
        keep = np.all((low <= translations) & (translations <= high), axis=1)
        shifts, translations = shifts[keep], translations[keep]
    translated = (positions[neighbor_indices][None, :, :]
                  + translations[:, None, :]).reshape(-1, 3)
    atom_ids = np.tile(neighbor_indices, len(shifts))
    origin = np.repeat(np.all(shifts == 0, axis=1), len(neighbor_indices))
    tree = cKDTree(translated)
    neighborhoods = tree.query_ball_point(positions[center_indices], cutoff)
    return positions, translated, atom_ids, origin, neighborhoods


def _frame_neighbors(coords, cell, center_indices, neighbor_indices, cutoff, pbc):
    """Yield all per-center vectors, retaining the historical image order."""
    positions, translated, atom_ids, origin, neighborhoods = _image_sites(
        coords, cell, center_indices, neighbor_indices, cutoff, pbc, False
    )
    for center, candidates in zip(center_indices, neighborhoods):
        candidates = np.asarray(candidates, dtype=int)
        candidates = candidates[~((atom_ids[candidates] == center) & origin[candidates])]
        vectors = translated[candidates] - positions[center]
        yield vectors, np.linalg.norm(vectors, axis=1)


def _validate_trajectory(coords, cells, elements, stride):
    if int(stride) != stride or stride <= 0:
        raise ValueError("Trajectory stride must be a positive integer.")
    if np.shape(coords) != (len(coords), len(elements), 3) or len(coords) == 0 or not np.all(np.isfinite(coords)):
        raise ValueError("Trajectory must be a finite nonempty (frames, atoms, 3) array.")
    if np.shape(cells) != (len(coords), 3, 3):
        raise ValueError("One cell is required per trajectory frame.")


def _radial_histogram(item):
    """Accumulate directed image counts at the frame's own cell and origin."""
    positions, cell, centers, neighbors, edges, pbc = item
    bins = len(edges)-1
    native = _native.select("radial", len(centers) >= 64)
    threads = _native.thread_budget()
    if (native and len(centers) and 0 < bins * threads <= 2**20
            and isinstance(edges, np.ndarray) and edges.ndim == 1
            and edges.dtype == np.float64 and edges.flags.c_contiguous):
        xyz, translated, ids, origin, lists = _image_sites(
            positions, cell, centers, neighbors, edges[-1], pbc, True
        )
        histogram = np.zeros((threads, bins), dtype=np.int64)
        # Bound temporary vector storage for dense frames. Only the zero
        # translation of the same site is excluded, including for A != B.
        offset = 0
        while offset < len(lists):
            end, count = offset, 0
            while end < len(lists) and count < 65536:
                count += len(lists[end])
                end += 1
            part = lists[offset:end]
            i = np.repeat(centers[offset:end], [len(row) for row in part])
            j = np.concatenate(part).astype(np.intp, copy=False)
            keep = ~((i == ids[j]) & origin[j])
            lengths = np.linalg.norm(translated[j[keep]] - xyz[i[keep]], axis=1)
            native(len(lengths), bins, lengths, edges, histogram)
            offset = end
        return histogram.sum(axis=0).astype(float)
    counts = np.zeros(len(edges) - 1)
    for _, lengths in _frame_neighbors(
        positions, cell, centers, neighbors, edges[-1], pbc
    ):
        counts += np.histogram(lengths, bins=edges)[0]
    return counts


def compute_rdf(
    coords: np.ndarray,
    cells: np.ndarray,
    elements: List[str],
    center_selection: Union[str, Sequence[int], np.ndarray, Any],
    neighbor_selection: Union[str, Sequence[int], np.ndarray, Any],
    r_max: Optional[float] = None,
    cutoff: Optional[float] = None,
    bin_width: Optional[float] = 0.02,
    n_bins: Optional[int] = None,
    stride: int = 1,
    pbc: Sequence[bool] = (True, True, True),
) -> Tuple[np.ndarray, np.ndarray]:
    """Image-resolved RDF with 3D number-density normalization.

    For slabs/clusters this is a cell-volume normalized radial descriptor;
    it is not an intrinsic two-dimensional or isolated-system bulk g(r).
    """
    _validate_trajectory(coords, cells, elements, stride)
    ci = _resolve_atom_indices(center_selection, elements)
    ni = _resolve_atom_indices(neighbor_selection, elements)
    radius = cutoff if cutoff is not None else r_max
    if radius is None:
        radius = min(0.5 / np.max(np.linalg.norm(np.linalg.inv(c), axis=0)) for c in cells)
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("RDF cutoff must be finite and positive.")
    if n_bins is None:
        width = .02 if bin_width is None else float(bin_width)
        if not np.isfinite(width) or width <= 0:
            raise ValueError("RDF bin width must be finite and positive.")
        n_bins = int(np.ceil(radius / width))
    if int(n_bins) != n_bins or n_bins < 1:
        raise ValueError("RDF bin count must be a positive integer.")
    edges = np.linspace(0, radius, int(n_bins) + 1)
    shells = 4 * np.pi / 3 * np.diff(edges**3)
    gr = np.zeros(int(n_bins))
    frames = range(0, len(coords), stride)
    jobs = ((coords[f], cells[f], ci, ni, edges, pbc) for f in frames)
    for f, hist in zip(frames, ordered_map(_radial_histogram, jobs)):
        density = len(ni) / abs(np.linalg.det(cells[f]))
        gr += hist / (len(ci) * density * shells)
    return .5 * (edges[:-1] + edges[1:]), gr / len(frames)


def _trajectory_coordination(coords, cells, elements, center_selection, neighbor_selection,
                             r_max=6., cutoff=None, stride=5, pbc=(True, True, True)):
    _validate_trajectory(coords, cells, elements, stride)
    ci = _resolve_atom_indices(center_selection, elements)
    ni = _resolve_atom_indices(neighbor_selection, elements)
    radius = float(r_max if cutoff is None else cutoff)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Coordination cutoff must be finite and positive.")
    edges = np.linspace(0, radius, int(np.ceil(radius / .02)) + 1)
    hist = np.zeros(len(edges) - 1)
    frames = range(0, len(coords), stride)
    jobs = ((coords[f], cells[f], ci, ni, edges, pbc) for f in frames)
    for frame_histogram in ordered_map(_radial_histogram, jobs):
        hist += frame_histogram
    return .5 * (edges[:-1] + edges[1:]), np.cumsum(hist) / (len(frames) * len(ci))


def compute_coordination_number(
    r_centers: np.ndarray,
    gr: np.ndarray,
    bulk_density: float,
) -> np.ndarray:
    """
    Computes cumulative radial coordination number N(r) via spherical volume integration:
        N(r) = 4 * pi * rho_B * int_0^r s^2 * g(s) ds

    Parameters
    ----------
    r_centers : np.ndarray
        Radial distance points (bin centers) in Angstroms.
    gr : np.ndarray
        Pair distribution function values g(r).
    bulk_density : float
        Bulk number density of neighbor atoms (N_B / <V>) in Å⁻³.

    Returns
    -------
    np.ndarray
        Cumulative coordination number progression N(r).
    """
    r = np.asarray(r_centers, dtype=float)
    if len(r) < 2 or np.any(np.diff(r) <= 0) or not np.allclose(np.diff(r), r[1] - r[0]):
        raise ValueError("Coordination integration requires at least two uniform radial bin centers.")
    edges = np.r_[max(0., r[0] - .5 * (r[1] - r[0])), r + .5 * (r[1] - r[0])]
    return np.cumsum(4 * np.pi / 3 * np.diff(edges**3) * np.asarray(gr) * bulk_density)


def compute_bond_angle_distribution(
    coords: np.ndarray,
    cells: np.ndarray,
    elements: List[str],
    center_selection: Union[str, Sequence[int], np.ndarray, Any],
    neighbor_selection: Union[str, Sequence[int], np.ndarray, Any],
    r_cut: float = 3.2,
    n_bins: int = 180,
    stride: int = 5,
    pbc: Sequence[bool] = (True, True, True),
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes 3-body bond angle distribution P(theta) centered on center_selection atoms."""
    c_idx = _resolve_atom_indices(center_selection, elements)
    n_idx = _resolve_atom_indices(neighbor_selection, elements)

    angle_bins = np.linspace(0.0, 180.0, n_bins + 1)
    hist = np.zeros(n_bins, dtype=np.float64)

    _validate_trajectory(coords, cells, elements, stride)
    if not np.isfinite(r_cut) or r_cut <= 0 or int(n_bins) != n_bins or n_bins < 1:
        raise ValueError("Angle cutoff and bin count must be positive.")
    for f in range(0, len(coords), stride):
        for vectors, distances in _frame_neighbors(coords[f], cells[f], c_idx, n_idx, r_cut, pbc):
            vectors = vectors[distances > 1e-12]
            distances = distances[distances > 1e-12]
            if len(vectors) < 2:
                continue
            unit = vectors / distances[:, None]
            cosines = np.clip(unit @ unit.T, -1., 1.)
            angles = np.degrees(np.arccos(cosines[np.triu_indices(len(unit), 1)]))
            hist += np.histogram(angles, bins=angle_bins)[0]

    total_angles = np.sum(hist)
    p_theta = hist / (total_angles * (180.0 / n_bins)) if total_angles > 0 else np.zeros_like(hist)
    theta_centers = 0.5 * (angle_bins[:-1] + angle_bins[1:])

    return theta_centers, p_theta


def _validate_complete_shells(cells, radius, pbc):
    """Reject shells larger than half the shortest periodic translation."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("RDF radius must be finite and positive.")
    flags = np.asarray(pbc,bool)
    if not flags.any():
        return
    periodic = np.unique(np.asarray(cells)[:,flags],axis=0)
    for basis in periodic:
        gram = basis@basis.T
        shortest = np.sqrt(np.min(np.diag(gram)))
        if not np.allclose(gram,np.diag(np.diag(gram)),rtol=0,atol=1e-13*np.max(abs(gram))):
            bounds = np.ceil(shortest*np.linalg.norm(np.linalg.pinv(basis),axis=0)).astype(int)
            if np.prod(2*bounds+1,dtype=float)>5_000_000:
                raise ValueError("RDF radius search needs a reduced lattice basis.")
            integers = np.array(list(itertools.product(*(range(-n,n+1) for n in bounds))))
            vectors = integers[np.any(integers!=0,axis=1)]@basis
            shortest = min(shortest,np.min(np.linalg.norm(vectors,axis=1)))
        if 2*radius > shortest+1e-13*max(1,shortest):
            raise ValueError(f"RDF radius exceeds the complete-shell limit ({shortest/2:.8g} Å).")


def compute_time_resolved_rdf(coords,cells,group_a,group_b,r_max=6.,n_bins=120,block_frames=20,pbc=(True,True,True)):
    """3D partial g_AB(r) for non-overlapping/overlapping groups, by frame block."""
    x,h=validate_trajectory(coords,cells);ia=selection(group_a,x.shape[1]);ib=selection(group_b,x.shape[1])
    if r_max<=0 or n_bins<1 or block_frames<1:raise ValueError('Invalid RDF grid or block length')
    _validate_complete_shells(h,r_max,pbc)
    edges=np.linspace(0,r_max,n_bins+1);shell=4*np.pi/3*np.diff(edges**3)
    out=[];frames=[]
    overlap=len(np.intersect1d(ia,ib));npairs=len(ia)*len(ib)-overlap
    if not npairs:raise ValueError('No distinct selected atom pairs')
    for start in range(0,len(x),block_frames):
        hist=np.zeros(n_bins);nums=0
        for t in range(start,min(len(x),start+block_frames)):
            _,r=pair_distances(x[t],h[t],ia,ib,pbc)
            counts=np.histogram(r[r<r_max],edges)[0]
            vol=abs(np.linalg.det(h[t]))
            hist+=counts*vol/(npairs*shell);nums+=1
        out.append(hist/nums);frames.append((start,min(len(x),start+block_frames)))
    return (edges[:-1]+edges[1:])/2,np.array(out),np.array(frames)


def _selected_pairs(xyz, cell, centers, neighbors, cutoff, pbc, normal=None):
    """Return each directed site pair once, even when many images qualify."""
    from canvas.core.neighborlist import half_neighbors
    from ._geometry import min_image

    sites = np.union1d(centers, neighbors)
    positions = xyz[sites]
    if normal is not None:
        positions = positions - (positions @ normal)[:, None] * normal
    # Use the tree only for candidates. Project original differences again
    # to preserve the rounding order at bin edges and at the strict cutoff.
    scale = max(np.max(np.abs(xyz)), np.max(np.abs(cell)), cutoff)
    radius = cutoff + 64 * np.finfo(float).eps * scale
    # For a small selection or a short periodic cell the image list may
    # exceed the direct product. Avoid enumerating distant copies in that case.
    periodic = cell[np.asarray(pbc, bool)]
    dense = min(len(centers), len(neighbors)) <= 4
    if len(periodic) and normal is None:
        dense |= radius * np.linalg.norm(np.linalg.pinv(periodic), axis=0).max() > 1
    if dense:
        a = np.repeat(centers, len(neighbors))
        b = np.tile(neighbors, len(centers))
        keep = a != b
        a, b = a[keep], b[keep]
    else:
        i, j = half_neighbors(positions, cell, pbc, radius)[:2]
        a = np.concatenate((sites[i], sites[j]))
        b = np.concatenate((sites[j], sites[i]))
        keep = (a != b) & np.isin(a, centers) & np.isin(b, neighbors)
        # Sorting packed indices groups edges by center without a 2D sort.
        a, b = np.divmod(np.unique(a[keep] * len(xyz) + b[keep]), len(xyz))
    delta = xyz[b] - xyz[a]
    if normal is not None:
        delta -= (delta @ normal)[:, None] * normal
    vectors = min_image(delta, cell, pbc)
    distances = np.linalg.norm(vectors, axis=1)
    keep = distances < cutoff
    return a[keep], b[keep], vectors[keep], distances[keep]


def compute_rdf_2d(coords,cells,group_a,group_b,r_max=6.,n_bins=120,plane=(0,1),
                   pbc=(True,True,False),block_frames=None):
    """Area-normalized RDF using a 2D minimum image in the selected lattice plane."""
    x,h = validate_trajectory(coords,cells)
    ia, ib = selection(group_a,x.shape[1]), selection(group_b,x.shape[1])
    if len(plane)!=2 or len(set(plane))!=2 or any(a not in (0,1,2) for a in plane) or r_max<=0 or n_bins<1:
        raise ValueError("Invalid plane or radial grid.")
    block = len(x) if block_frames is None else block_frames
    if not isinstance(block,int) or block<1:
        raise ValueError("RDF block length must be positive.")
    edges = np.linspace(0,r_max,n_bins+1)
    annulus = np.pi*np.diff(edges**2)
    pairs = len(ia) * len(ib) - len(np.intersect1d(ia, ib))
    if pairs == 0:
        raise ValueError("No distinct atom pairs.")
    flags = np.zeros(3,bool)
    flags[list(plane)] = np.asarray(pbc)[list(plane)]
    _validate_complete_shells(h,r_max,flags)
    frames,values = [],[]
    for start in range(0,len(x),block):
        stop = min(len(x),start+block)
        norm = np.zeros(n_bins)
        for xyz,cell in zip(x[start:stop],h[start:stop]):
            u,v = cell[list(plane)]
            normal = np.cross(u,v)
            area = np.linalg.norm(normal)
            plane_cell = np.array([u,v,normal/area])
            _, _, _, r = _selected_pairs(
                xyz, plane_cell, ia, ib, r_max,
                (pbc[plane[0]], pbc[plane[1]], False), plane_cell[2],
            )
            norm += np.histogram(r, edges)[0]*area/(pairs*annulus)
        frames.append((start,stop))
        values.append(norm/(stop-start))
    radii = (edges[:-1]+edges[1:])/2
    return (radii,values[0]) if block_frames is None else (radii,np.array(values),np.array(frames))


def compute_bond_histogram(coords,cells,group_a,group_b,cutoff,bin_width,
                           group_c=None,pbc=(True,True,True)):
    """Ordered pair lengths or A-B-C angles with distinct endpoint atoms."""
    x,h = validate_trajectory(coords,cells)
    ia,ib = selection(group_a,x.shape[1]),selection(group_b,x.shape[1])
    ic = None if group_c is None else selection(group_c,x.shape[1])
    upper = cutoff if ic is None else 180.
    if not np.isfinite([cutoff,bin_width]).all() or min(cutoff,bin_width)<=0:
        raise ValueError("Positive finite cutoff and bin width required.")
    bins = max(1,int(np.rint(upper/bin_width)))
    edges = np.linspace(float(np.float32(1e-5)),upper,bins+1)
    counts = np.zeros(bins,int)
    for xyz,cell in zip(x,h):
        endpoints = ia if ic is None else np.union1d(ia, ic)
        centers, sites, vectors, lengths = _selected_pairs(
            xyz, cell, ib, endpoints, cutoff, pbc
        )
        if ic is None:
            counts += np.histogram(lengths, edges)[0]
            continue

        # Preserve ordered A-B-C triples even for partially overlapping groups.
        is_a = np.isin(sites, ia) & (lengths > 0)
        is_c = np.isin(sites, ic) & (lengths > 0)
        boundaries = np.flatnonzero(np.diff(centers)) + 1
        for group in np.split(np.arange(len(centers)), boundaries):
            left = group[is_a[group]]
            right = group[is_c[group]]
            if not len(left) or not len(right):
                continue
            a, c = np.where(sites[left, None] != sites[right])
            first, last = left[a], right[c]
            cos = np.sum(vectors[first] * vectors[last], axis=1)
            cos /= lengths[first] * lengths[last]
            values = np.degrees(np.arccos(np.clip(cos, -1, 1)))
            counts += np.histogram(values[values < upper], edges)[0]
    total = counts.sum()
    return dict(centers=(edges[1:]+edges[:-1])/2,counts=counts,
                percent=100*counts/total if total else np.zeros_like(counts,float))



def slab_rdf(coords, cell, pbc, centers, neighbors, r_max, n_bins, bounds_a, block_frames):
    """RDF for a uniform reference density between two parallel hard planes.

    Plane distances in Å are measured along the inward unit normal to the
    periodic lattice plane. Integrate pi*(r²-z²) between clipped heights.
    """
    from scipy.stats import t as student

    axes = np.asarray(pbc, bool)
    if axes.sum() != 2 or not np.isfinite(r_max) or r_max <= 0:
        raise ValueError("A planar slab with two periodic axes and positive r_max is required.")
    if (type(n_bins) is not int or n_bins < 1 or type(block_frames) is not int
            or not 1 <= block_frames <= len(coords)):
        raise ValueError("Use positive integer bins and a valid block length.")
    a, b = cell[axes]
    normal = np.cross(a, b)
    area = np.linalg.norm(normal)
    normal = normal / area
    normal *= np.sign(normal @ cell[~axes][0])
    if 2*r_max > area/max(np.linalg.norm(a), np.linalg.norm(b)):
        raise ValueError("Reduce r_max below half the periodic plane heights.")
    lo, hi = bounds_a
    if not np.isfinite([lo, hi]).all() or not lo < hi:
        raise ValueError("Supply increasing slab-plane positions in Å.")
    z = coords @ normal
    values = z[:, np.union1d(centers, neighbors)]
    if values.min() < lo or values.max() > hi:
        raise ValueError("Selected atoms lie outside bounds_a.")
    edges = np.linspace(0, r_max, n_bins+1)
    density = (len(neighbors)-np.isin(centers, neighbors))/(area*(hi-lo))
    if not density.any():
        raise ValueError("No distinct center-neighbor pairs.")
    hist, expected = [], []
    for frame, xyz in enumerate(coords):
        _, lengths = pair_distances(xyz, cell, centers, neighbors, pbc)
        hist.append(np.histogram(lengths, bins=edges)[0])
        h = z[frame, centers, None]
        lower = np.maximum(lo-h, -edges)
        upper = np.minimum(hi-h, edges)
        sphere = np.pi*((upper-lower)*edges**2 - (upper**3-lower**3)/3)
        expected.append(density @ np.diff(sphere, axis=1))
    count = len(coords)//block_frames
    used = count*block_frames
    counts, ideal = np.asarray(hist), np.asarray(expected)
    def blocks(data):
        return data[:used].reshape(count, block_frames, n_bins).sum(axis=1)
    block_rdf = blocks(counts)/blocks(ideal)
    interval = None
    if count >= 3:
        margin = student.ppf(.975, count-1)*block_rdf.std(axis=0, ddof=1)/np.sqrt(count)
        interval = np.array([block_rdf.mean(axis=0)-margin, block_rdf.mean(axis=0)+margin])
    return dict(radius_a=(edges[1:]+edges[:-1])/2, pair_count=counts.sum(axis=0),
                ideal_count=ideal.sum(axis=0), rdf=counts.sum(axis=0)/ideal.sum(axis=0),
                complete_blocks=count, excluded_tail=len(coords)-used,
                block_mean_interval95=interval, block_rdf=block_rdf)
