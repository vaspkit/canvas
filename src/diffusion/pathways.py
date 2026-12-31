"""Explicit periodic bonds retain distinct translations between the same sites."""

import numpy as np

from canvas.core.geometry import image_translations, minimum_image
from canvas.core.selector import AtomSelector
from canvas.defect.generator import DefectGenerator


def site_positions(host, p):
    """Return wrapped fractional positions in the selected site order."""
    kind = p["site_type"]
    if kind == "lattice":
        expr = p["select_atoms"]
        ids = AtomSelector(host).select(atoms=None if expr == "all" else expr)
        sites = host.frac_coords[ids]
    elif kind == "explicit":
        sites = np.array(p["sites"], float)
    elif kind in ("interstitial", "tetrahedral", "octahedral"):
        sites = DefectGenerator(host)._voids()
        if kind != "interstitial":
            sites = _regular_voids(host, sites, kind, p["symmetry_prec"])
    else:
        raise ValueError("Unknown site_type")
    if (sites.ndim != 2 or sites.shape[1] != 3 or not len(sites)
            or not np.isfinite(sites).all()):
        raise ValueError("Provide finite N by 3 sites")
    sites[:, np.asarray(host.pbc, bool)] %= 1
    for i, x in enumerate(sites[1:], 1):
        dr = minimum_image((x-sites[:i]) @ host.lattice, host.lattice, host.pbc)
        if np.min(np.linalg.norm(dr, axis=1)) < 1e-6:
            raise ValueError("Periodic duplicate site")
    return sites


def catalogue(host, sites, radius):
    """List one representative per reversal pair, including cell-spanning loops."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected positive search_radius")
    offsets = image_translations(host.lattice, host.pbc, radius)
    for i, a in enumerate(sites):
        for j in range(i, len(sites)):
            vectors = (sites[j]-a+offsets) @ host.lattice
            for n in np.flatnonzero(np.linalg.norm(vectors, axis=1) <= radius):
                if i == j and tuple(offsets[n]) <= (0, 0, 0):
                    continue
                yield dict(start=i+1, end=j+1, translation=offsets[n].tolist(),
                           length_A=float(np.linalg.norm(vectors[n])),
                           displacement_A=vectors[n].tolist())


def path_orbits(host, sites, paths, tol):
    """Group undirected bonds using the symmetry of the actual host and sites.

    If R x_i + t = x_p(i) + L_i in fractional column notation, the
    transformed image vector is R n + L_j - L_i. Keep each translation
    separately for KMC. Orbit sizes must not multiply explicit rates.
    """
    flags = np.asarray(host.pbc, bool)
    generator = DefectGenerator(host, {"symmetry_prec": tol})
    rotations, shifts = generator._symmetry()
    lookup = generator._lookup(sites)
    maps = np.stack([lookup(i) for i in range(len(sites))], axis=1)

    def key(i, j, n):
        return min((i, j, *n), (j, i, *(-n)))

    index = {key(r["start"]-1, r["end"]-1, np.array(r["translation"])): k
             for k, r in enumerate(paths)}
    groups = [{k} for k in range(len(paths))]
    for rot, shift, ids in zip(rotations, shifts, maps):
        if min(ids) < 0 or len(set(ids)) != len(sites):
            continue
        delta = sites @ rot.T + shift - sites[ids]
        offsets = np.rint(delta).astype(int)
        offsets[:, ~flags] = 0
        if np.max(np.linalg.norm((delta-offsets) @ host.lattice, axis=1)) > tol:
            continue
        mapped = []
        for row in paths:
            i, j = row["start"]-1, row["end"]-1
            image = rot @ row["translation"] + offsets[j] - offsets[i]
            mapped.append(index.get(key(ids[i], ids[j], np.rint(image).astype(int))))
        if None in mapped or len(set(mapped)) != len(paths):
            continue
        for i, j in enumerate(mapped):
            if groups[i] is not groups[j]:
                combined = groups[i] | groups[j]
                for k in combined:
                    groups[k] = combined
    return [sorted(j+1 for j in g) for i, g in enumerate(groups) if i == min(g)]



def _regular_voids(host, sites, kind, tol):
    """Identify regular coordination polyhedra, including repeated images.

    Match nearest-shell radii and all pair distances in Å. For radius r,
    tetrahedral edges are sqrt(8/3) r. Octahedra have twelve sqrt(2) r
    edges and three opposite pairs at 2r. Distorted sites remain available
    through the unfiltered interstitial catalogue.
    """
    from scipy.spatial.distance import pdist

    cell = host.lattice
    atoms = host.frac_coords % 1
    expected = (np.full(6, np.sqrt(8/3)) if kind == "tetrahedral"
                else np.repeat([np.sqrt(2.), 2.], [12, 3]))
    selected = []
    for site in sites:
        dr = minimum_image((atoms - site) @ cell, cell, host.pbc)
        radius = np.linalg.norm(dr, axis=1).min()
        shifts = image_translations(cell, host.pbc, radius + tol)
        vectors = (atoms[:, None] - site + shifts).reshape(-1, 3) @ cell
        shell = vectors[np.linalg.norm(vectors, axis=1) <= radius + tol]
        if len(shell) == (4 if kind == "tetrahedral" else 6):
            if np.allclose(np.sort(pdist(shell)), expected * radius, atol=tol, rtol=0):
                selected.append(site)
    if not selected:
        raise ValueError(f"No regular {kind} voids at the specified symmetry_prec")
    return np.asarray(selected)
