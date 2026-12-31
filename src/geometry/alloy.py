"""Binary fixed-lattice decoration and isolated screw-dislocation seeds."""
import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure


def map_parent(parent, relaxed, tolerance_a):
    """Map each parent site to one atom after removing homogeneous strain."""
    if (len(parent) != len(relaxed) or tuple(parent.pbc) != tuple(relaxed.pbc)
            or not np.isfinite(tolerance_a) or tolerance_a <= 0):
        raise ValueError("Require matching site count, PBC and positive distance tolerance")
    delta = (parent.frac_coords[:, None] - relaxed.frac_coords) @ parent.lattice
    dist = np.linalg.norm(minimum_image(delta, parent.lattice, parent.pbc), axis=2)
    ok = dist <= tolerance_a
    if np.any(ok.sum(0) != 1) or np.any(ok.sum(1) != 1):
        raise ValueError("Ambiguous or missing parent assignment. Separate reconstructed structures")
    return ok.argmax(axis=1)


def correlations(spins, orbits):
    """Constant, point and normalized binary pair correlations by row."""
    columns = [np.ones(len(spins)), np.mean(spins, axis=1)]
    for pairs in orbits:
        i, j = np.asarray(pairs).T
        columns.append(np.mean(spins[:, i]*spins[:, j], axis=1))
    return np.column_stack(columns)


def pair_shells(parent, *, tolerance_a=1.e-6):
    """Group distinct site pairs by minimum-image distance (Å) and site class.

    This is a radial cluster basis, not a claim of point-group equivalence.
    Each unordered pair occurs once. Self-images do not contribute.
    """
    if not 0 < tolerance_a < np.inf or len(parent) < 2:
        raise ValueError("Use at least two sites and a positive shell tolerance")
    i, j = np.triu_indices(len(parent), k=1)
    delta = (parent.frac_coords[i] - parent.frac_coords[j]) @ parent.lattice
    distances = np.linalg.norm(
        minimum_image(delta, parent.lattice, parent.pbc), axis=1
    )
    shells = []
    order = sorted(range(len(i)), key=lambda k: (
        sorted((parent.elements[i[k]], parent.elements[j[k]])), distances[k]
    ))
    for idx in order:
        a, b = int(i[idx]), int(j[idx])
        species = sorted((parent.elements[a], parent.elements[b]))
        distance = float(distances[idx])
        if distance <= tolerance_a:
            raise ValueError("Parent has overlapping sites")
        if (not shells or distance-shells[-1]["distance_a"] > tolerance_a
                or shells[-1]["species"] != species):
            shells.append(dict(distance_a=distance, species=species, pairs=[]))
        shells[-1]["pairs"].append([a, b])
    return shells


def pair_sqs(parent, species, count, orbits, *, seed, steps):
    """Seeded fixed-composition swaps targeting uncorrelated binary pairs."""
    if (len(species) != 2 or species[0] == species[1] or not 0 < count < len(parent)
            or type(count) is not int or type(steps) is not int or steps < 1 or not orbits):
        raise ValueError("Require two species, a positive minority count, orbits and swap budget")
    for pairs in orbits:
        ij = np.asarray(pairs)
        if (ij.ndim != 2 or ij.shape[1] != 2 or ij.dtype.kind not in "iu"
                or np.any(ij < 0) or np.any(ij >= len(parent)) or np.any(ij[:, 0] == ij[:, 1])):
            raise ValueError("Use non-self pair indices within the parent lattice")
    rng = np.random.default_rng(seed)
    spin = np.ones(len(parent), int)
    spin[count:] = -1
    rng.shuffle(spin)
    target = spin.mean()**2

    def score(s):
        return float(np.sum((correlations(s[None], orbits)[0, 2:] - target)**2))

    error = score(spin)
    for _ in range(steps):
        if error == 0.:
            break
        i = rng.choice(np.flatnonzero(spin > 0))
        j = rng.choice(np.flatnonzero(spin < 0))
        spin[i], spin[j] = -1, 1
        candidate = score(spin)
        if candidate <= error:
            error = candidate
        else:
            spin[i], spin[j] = 1, -1
    labels = np.where(spin > 0, species[1], species[0]).tolist()
    cell = Structure(parent.lattice, parent.frac_coords.copy(), labels,
                     selective_mask=parent.selective_mask)
    cell.pbc = tuple(parent.pbc)
    return cell, dict(spins=spin.tolist(), target=float(target), error=error,
                      correlations=correlations(spin[None], orbits)[0, 2:].tolist())


def sublattice_sqs(parent, species, count, orbits, active, *, seed, steps):
    """Decorate a subset of equivalent sites. Pair indices refer to the parent."""
    idx = np.asarray(active)
    if (idx.ndim != 1 or idx.dtype.kind not in "iu" or len(set(idx)) != len(idx)
            or np.any(idx < 0) or np.any(idx >= len(parent))):
        raise ValueError("Require valid unique active sites")
    site = {v: k for k, v in enumerate(idx)}
    try:
        pairs = [[[site[a], site[b]] for a, b in shell] for shell in orbits]
    except KeyError as exc:
        raise ValueError("SQS pairs must lie on the active sublattice") from exc
    subset = Structure(parent.lattice, parent.frac_coords[idx],
                       [parent.elements[i] for i in idx], pbc=parent.pbc)
    region, result = pair_sqs(subset, species, count, pairs, seed=seed, steps=steps)
    elements = list(parent.elements)
    for i, symbol in zip(idx, region.elements):
        elements[i] = symbol
    cell = Structure(parent.lattice, parent.frac_coords.copy(), elements,
                     pbc=parent.pbc, selective_mask=parent.selective_mask.copy())
    return cell, dict(result, active=idx.tolist())


def screw_dipole(parent, cores_xy, burgers_a):
    """Seed opposite screw lines on an orthorhombic torus with line axis z.

    The two Cartesian cores (Å) have Burgers vectors +b and -b. For
    z = x + i y, the displacement u_z is b/(2π) times the phase of the
    Jacobi theta ratio θ₁(π(z-z₁)/Lx)/θ₁(π(z-z₂)/Lx). The uniform tilt
    -b(x₁-x₂)y/(Lx Ly) cancels its y quasi-period. Thus a circuit has
    the signed Burgers winding while opposite cell edges agree modulo b.
    Each atomic column must repeat by b and the parent must be aligned
    with the Cartesian axes. This far-field seed is not a relaxed core.
    """
    cores = np.asarray(cores_xy, float)
    a, h, length = np.diag(parent.lattice)
    if (cores.shape != (2, 2) or not np.isfinite(cores).all()
            or not all(parent.pbc) or min(a, h, length) <= 0
            or not np.allclose(parent.lattice, np.diag([a, h, length]), atol=1e-10)
            or not 0 < burgers_a < np.inf
            or not np.isclose(length/burgers_a, round(length/burgers_a),
                              atol=1.e-9, rtol=0.)
            or min(a, h) < .5*max(a, h)):
        raise ValueError("Require a periodic aligned cell, repeat b and x/y aspect 0.5–2")
    cores = cores % [a, h]
    if np.linalg.norm(cores[0]-cores[1]) < 1.e-9:
        raise ValueError("Opposite screw cores must be distinct")
    xyz = parent.cartesian_coords.copy()
    if length > burgers_a + 1.e-9:
        columns = set(zip(parent.elements, *np.round(parent.frac_coords.T % 1., 9)))
        moved = parent.frac_coords.copy()
        moved[:, 2] += burgers_a/length
        if set(zip(parent.elements, *np.round(moved.T % 1., 9))) != columns:
            raise ValueError("Burgers length does not preserve the decorated parent")
    x, y = (xyz[:, :2] % [a, h]).T
    phase = -2*np.pi*(cores[0, 0]-cores[1, 0])*y/(a*h)
    for sign, (cx, cy) in zip([1, -1], cores):
        arg = np.pi*((x-cx)+1j*(y-cy))/a
        # θ₁ Fourier series, nomes exp(-π h/a). For this aspect interval
        # terms beyond n=9 are below double precision even at |y-cy|=h.
        theta = sum((-1)**j*np.exp(-np.pi*(j+.5)**2*h/a)*np.sin((2*j+1)*arg)
                    for j in range(10))
        if np.any(abs(theta) < 1.e-12):
            raise ValueError("A screw line cannot pass through an atomic column")
        phase += sign*np.angle(theta)
    xyz[:, 2] += burgers_a*np.angle(np.exp(1j*phase))/(2*np.pi)
    result = parent.copy()
    result.cartesian_coords = xyz
    return result


def screw_seed(parent, core_xy, burgers_a):
    """Apply the isotropic screw displacement to a z-periodic open cylinder."""
    if (tuple(parent.pbc) != (False, False, True)
            or not np.allclose(parent.lattice[2, :2], 0.) or np.shape(core_xy) != (2,)
            or not np.isfinite(core_xy).all() or not np.isfinite(burgers_a) or not burgers_a):
        raise ValueError("Require a finite core, nonzero Burgers length and periodic z axis only")
    xyz = parent.cartesian_coords.copy()
    dx, dy = (xyz[:, :2] - core_xy).T
    if np.any(np.hypot(dx, dy) < 1e-9):
        raise ValueError("A site lies on the singular line")
    xyz[:, 2] += burgers_a*np.arctan2(dy, dx)/(2*np.pi)
    seed = parent.copy()
    seed.cartesian_coords = xyz
    return seed
