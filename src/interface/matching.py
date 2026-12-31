"""Smallest-area commensurate search at a prescribed in-plane rotation."""

from itertools import product

import numpy as np


def rotation(degrees):
    """Counterclockwise active rotation of Cartesian row vectors."""
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def reduce_rows(matrix, lattice):
    """Gauss-reduce a positive planar integer basis by unimodular operations."""
    u, v = matrix.copy()
    while True:
        x, y = np.array([u, v]) @ lattice
        if y @ y < x @ x - 1e-12:
            u, v = v, -u
        elif abs(x @ y) <= 0.5 * (x @ x) + 1e-12:
            return np.array([u, v])
        else:
            v -= int(np.rint(x @ y / (x @ x))) * u


def integer_rows(vector, top, inverse, tolerance):
    """Bound possible integer rows using the minimum singular value of F."""
    # If u F = v, then ||u-v|| <= ||v|| epsilon / (1-epsilon).
    radius = np.linalg.norm(vector) * tolerance / (1 - tolerance) + 1e-9
    center = vector @ inverse
    margins = radius * np.linalg.norm(inverse, axis=0)
    low = np.ceil(center - margins).astype(int)
    high = np.floor(center + margins).astype(int)
    for row in product(*(range(i, j + 1) for i, j in zip(low, high))):
        if np.linalg.norm(row @ top - vector) <= radius:
            yield row


def match_lattices(lower, upper, angle, limit, tolerance, *, all_matches=False):
    """Search row Hermite forms and bounded integer upper correspondences.

    Minimize lower area first, then maximum absolute principal engineering
    strain. Reject a residual rigid rotation to preserve the requested twist.
    """
    top = upper @ rotation(angle)
    if min(np.linalg.det(lower), np.linalg.det(top)) <= 0:
        raise ValueError("Both in-plane lattices must be right-handed")
    inverse = np.linalg.inv(top)
    matches = []
    for area in range(1, limit + 1):
        best = None
        for a in range(1, area + 1):
            if area % a:
                continue
            d = area // a
            for b in range(d):
                m = reduce_rows(np.array([[a, b], [0, d]]), lower)
                common = m @ lower
                choices = [integer_rows(v, top, inverse, tolerance) for v in common]
                for rows in product(*choices):
                    n = np.asarray(rows)
                    if not 1 <= round(np.linalg.det(n)) <= limit:
                        continue
                    f = np.linalg.solve(n @ top, common)
                    if not np.allclose(f, f.T, atol=1e-9, rtol=0):
                        continue
                    strains = np.linalg.eigvalsh(f) - 1
                    error = float(abs(strains).max())
                    if error > tolerance + 1e-10:
                        continue
                    if all_matches:
                        matches.append((m, n, f, strains))
                    if best is None or error < best[0]:
                        best = (error, m, n, f, strains)
        if not all_matches and best is not None:
            return best[1:]
    if matches:
        return matches
    raise ValueError(
        "No coherent match found. Check twist_angle, max_area_multiple and max_strain."
    )


def shared_matches(lower, upper, angle, *, limit, tolerance, stiffness_nm):
    """Share principal mismatch under a diagonal two-sheet elastic cost."""
    stiffness = np.asarray(stiffness_nm, float)
    if (not 0 <= tolerance < .25 or stiffness.shape != (2,)
            or not np.isfinite(stiffness).all() or np.any(stiffness <= 0)):
        raise ValueError("Use positive in-plane moduli and 0 <= tolerance < .25")
    options = match_lattices(lower, upper, angle, limit, 2*tolerance/(1-tolerance),
                             all_matches=True)
    rows = []
    for m, n, f, _ in options:
        area = np.array([np.linalg.det(m@lower), np.linalg.det(n@upper)])
        k1, k2 = stiffness * area
        stretch, basis = np.linalg.eigh(f)
        if stretch.min() <= 0.:
            continue
        x = (k1 + k2*stretch) / (k1 + k2*stretch**2)
        y = stretch*x
        if max(abs(x-1).max(), abs(y-1).max()) > tolerance + 1.e-10:
            continue
        bottom = (basis*x)@basis.T
        top = (basis*y)@basis.T
        common = m@lower@bottom
        if not np.allclose(common, n@upper@rotation(angle)@top, atol=1.e-8, rtol=0.):
            raise ValueError("Strain sharing failed to close the supercell")
        size = np.linalg.det(common)
        cost = .5*(k1*np.sum((x-1)**2)+k2*np.sum((y-1)**2))/size
        rows.append(dict(lower_matrix=m, upper_matrix=n, lower_deformation=bottom,
                         upper_deformation=top, common=common, area_a2=float(size),
                         strain_cost_j_m2=float(cost), twist_deg=angle))
    if not rows:
        raise ValueError("No match within the two strain bounds")
    return sorted(rows, key=lambda r: (r["strain_cost_j_m2"], r["area_a2"]))


def reconstruction(initial, relaxed, lower, *, substrate, isolated_ev, bilayer_ev):
    """Return drift-corrected displacements and local registry in a primitive basis."""
    from canvas.core.geometry import minimum_image

    mask = np.asarray(lower)
    primitive = np.asarray(substrate, float)
    if (mask.shape != (len(initial),) or mask.dtype.kind != "b" or mask.all() or not mask.any()
            or primitive.shape != (2, 2) or not np.isfinite(primitive).all()
            or np.linalg.det(primitive) <= 0 or not np.allclose(initial.lattice, relaxed.lattice)
            or list(initial.elements) != list(relaxed.elements) or not all(initial.pbc[:2])
            or tuple(initial.pbc) != tuple(relaxed.pbc) or np.shape(isolated_ev) != (2,)
            or not np.isfinite([*isolated_ev, bilayer_ev]).all()):
        raise ValueError("Require matching layers, ordered sites, primitive xy cell and references")
    inv = np.linalg.inv(primitive)
    repeats = initial.lattice[:2, :2] @ inv
    if (not np.allclose(repeats, np.rint(repeats), atol=1.e-7, rtol=0.) or
            not np.allclose(initial.lattice[:2, 2], 0.)):
        raise ValueError("Substrate does not close on the bilayer cell")
    delta = minimum_image(relaxed.cartesian_coords - initial.cartesian_coords,
                          initial.lattice, initial.pbc)
    delta -= delta[mask].mean(axis=0)
    registry = (initial.cartesian_coords[~mask, :2]+delta[~mask, :2]) @ inv % 1.
    area = abs(np.linalg.det(initial.lattice[:2,:2]))
    return dict(displacement_a=delta, registry=registry,
                binding_ev_a2=float((bilayer_ev-sum(isolated_ev))/area))


def stacking_texture(registry, pz_pc_m, *, source, threshold_pc_m):
    """Interpolate a periodic stacking table onto an equal-area moiré grid.

    Registry[i,j] is the two-component top-minus-bottom shift in the
    primitive basis, including relaxation. The panel must use one reference
    sublattice, field, layer spacing and polarization convention. Table[a,b]
    gives signed Pz in pC/m at (a/nu,b/nv), without repeated periodic ends.
    This is a local stacking approximation, not a self-consistent field.
    Positive and negative patches are separated by an unresolved band.
    They do not by themselves establish switchable ferroelectric domains.
    """
    from scipy.ndimage import map_coordinates

    shifts = np.asarray(registry, float)
    table = np.asarray(pz_pc_m, float)
    if (shifts.ndim != 3 or shifts.shape[-1] != 2 or min(shifts.shape[:2]) < 1
            or table.ndim != 2 or min(table.shape) < 2
            or not np.isfinite(shifts).all() or not np.isfinite(table).all()):
        raise ValueError("Expected finite [nx,ny,2] shifts and a periodic Pz grid")
    if (not isinstance(source, str) or not source.strip()
            or not 0 <= threshold_pc_m < np.inf):
        raise ValueError("Specify field provenance and a nonnegative threshold")
    # Linear interpolation across both seams. grid-wrap has period N, not N-1.
    coords = np.moveaxis((shifts % 1.) * table.shape, -1, 0)
    pz = map_coordinates(table, coords, mode="grid-wrap", order=1)
    labels = np.zeros(pz.shape, int)
    labels[pz > threshold_pc_m] = 1
    labels[pz < -threshold_pc_m] = -1
    return dict(source=source, pz_pc_m=pz, mean_pc_m=float(pz.mean()),
                sign=labels, positive_fraction=float((labels == 1).mean()),
                negative_fraction=float((labels == -1).mean()),
                unresolved_fraction=float((labels == 0).mean()))


def boundary_motion(fractional_centers, boundary_z, *, lengths_a, area_a2):
    """Track two stable grain centers and one or more boundaries in an orthogonal cell."""
    grains, walls = np.asarray(fractional_centers, float), np.asarray(boundary_z, float)
    lengths = np.asarray(lengths_a, float)
    if (grains.ndim != 3 or grains.shape[1:] != (2,3) or len(grains) < 2
            or walls.ndim != 2 or len(walls) != len(grains) or not walls.size
            or lengths.shape != (3,) or np.any(lengths <= 0.) or not 0 < area_a2 < np.inf
            or not all(np.isfinite(x).all() for x in (grains, walls, lengths))):
        raise ValueError("Require centers and boundary positions with stable IDs at every frame")
    g = np.unwrap(grains, period=1., axis=0)*lengths
    g -= g[0].copy()
    w = np.unwrap(walls, period=1., axis=0)*lengths[2]
    w -= w[0].copy()
    return dict(slide_a=g[:,1,:2]-g[:,0,:2], migration_a=w-g[:,:,2].mean(1)[:,None],
                interfaces=walls.shape[1], area_a2=area_a2)
