"""Mass-weighted phonon subspaces, strain derivatives and circular polarization."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _groups(values, tolerance):
    """Return frequency groups even when the band path has been reconnected."""
    order = np.argsort(values, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(values[order]) > tolerance) + 1)


def _overlaps(left, right, left_groups, right_groups):
    """Assign complete eigenspaces globally using projector overlap per state."""
    overlap = abs(left.conj().T @ right) ** 2
    scores = overlap.copy()
    for ids in left_groups:
        if len(ids) > 1:
            scores[ids] = scores[ids].mean(axis=0)
    for ids in right_groups:
        if len(ids) > 1:
            scores[:, ids] = scores[:, ids].mean(axis=1, keepdims=True)
    rows, columns = linear_sum_assignment(-(scores + 1e-10 * overlap))
    # Report projection onto the entire matched subspace, not its average.
    for ids in right_groups:
        if len(ids) > 1:
            scores[:, ids] *= len(ids)
    return columns, scores[rows, columns]


def volume_response(
    frequencies, vectors, minus, plus, step, tolerance=1e-5, *, match=True
):
    """Project the central difference of D (THz²) at a fixed reduced q.

    Inputs minus and plus are pairs of signed frequencies and column eigenvectors.
    Return one-based side indices, overlap scores and signed frequencies. Resolve
    a reference degeneracy by its first-order splitting, never by raw band index.
    """
    if not np.isfinite(step) or not 0 < step < 1:
        raise ValueError("volume_step must be between zero and one.")
    sides = (minus, plus)
    matrices = []
    for freq, basis in sides:
        matrices.append((basis * (freq * abs(freq))) @ basis.conj().T)
    derivative = (matrices[1] - matrices[0]) / (2 * step)
    rotated = np.asarray(vectors, complex).copy()
    slopes = np.empty(len(frequencies))
    for ids in _groups(frequencies, tolerance):
        subspace = vectors[:, ids]
        slopes[ids], rotation = np.linalg.eigh(
            subspace.conj().T @ derivative @ subspace
        )
        rotated[:, ids] = subspace @ rotation
    gamma = np.full(len(slopes), np.nan)
    valid = frequencies > tolerance
    gamma[valid] = -slopes[valid] / (2 * frequencies[valid] ** 2)
    if not match:
        return gamma
    rows = []
    for freq, basis in sides:
        order, overlap = _overlaps(rotated, basis, (), _groups(freq, tolerance))
        rows.extend((order + 1, overlap, freq[order]))
    return np.column_stack([gamma, *rows])


def polarization(frequencies, vectors, axis="z", tolerance=1e-5):
    """Return site weights [x,y,z,+,-] and angular momenta [x,y,z] in hbar.

    Diagonalize axial spin inside each unresolved multiplet. Average any
    remaining ties as projectors so no arbitrary eigensolver gauge is reported.
    """
    k = "xyz".index(axis)
    i, j = (k + 1) % 3, (k + 2) % 3
    modes = np.asarray(vectors, complex).copy()
    ties = []
    for ids in _groups(frequencies, tolerance):
        if len(ids) == 1:
            continue
        left, right = modes[i::3, ids], modes[j::3, ids]
        product = left.conj().T @ right
        spins, rotation = np.linalg.eigh(-1j * (product - product.conj().T))
        modes[:, ids] = modes[:, ids] @ rotation
        ties.extend(ids[g] for g in _groups(spins, 1e-10) if len(g) > 1)
    e = modes.T.reshape(len(frequencies), -1, 3)
    angular = np.cross(e.conj(), e).imag
    xy = e[..., i], e[..., j]
    circular = np.stack(
        [abs(xy[0] - s * 1j * xy[1]) ** 2 / 2 for s in (1, -1)], axis=-1
    )
    values = np.concatenate([abs(e) ** 2, circular, angular], axis=-1)
    for ids in ties:
        values[ids] = values[ids].mean(axis=0)
    return values


def soft_branches(result, threshold):
    """Follow signed frequencies on each connected path in the atomic gauge."""
    positions = result.fc_data.primitive.cartesian_coords
    rows = []
    previous = None
    groups = ()
    for index, (point, freq, modes) in enumerate(
        zip(result.q_coords_cart, result.bands, result.eigenvectors)
    ):
        if np.isnan(point).all():
            previous = None
            continue
        phase = np.repeat(np.exp(-1j * (positions @ point)), 3)
        basis = phase[:, None] * modes
        if previous is None:
            order = np.arange(len(freq))
            scores = np.ones(len(freq))
            start = index + 1
        else:
            order, scores = _overlaps(previous, basis, groups, _groups(freq, 1e-5))
        previous = basis[:, order]
        groups = _groups(freq[order], 1e-5)
        for branch, mode in enumerate(order):
            rows.append(
                (
                    start,
                    branch + 1,
                    index + 1,
                    mode + 1,
                    freq[mode],
                    scores[branch],
                    freq[mode] < -threshold,
                )
            )
    data = np.asarray(rows, float)
    selected = set(map(tuple, data[data[:, -1] == 1, :2]))
    return data[[tuple(pair) in selected for pair in data[:, :2]]]


def layer_indices(layer_ids):
    """Require consecutive one-based labels for two or more layers."""
    ids = np.asarray(layer_ids)
    if (ids.ndim != 1 or ids.size < 2 or ids.dtype.kind not in "iu"
            or np.any(ids < 1) or any(isinstance(i, bool) for i in layer_ids)
            or len(np.unique(ids)) != ids.max() or ids.max() < 2):
        raise ValueError("layer_ids must be consecutive integers starting at 1 "
                         "for at least two layers.")
    return ids


def layer_modes(frequencies, vectors, masses, layer_ids, normal, tolerance=1e-5):
    """Project mass-weighted Gamma columns onto rigid layer motion.

    Frequencies in THz, masses in amu. For normalized column e, the layer
    centroid is sum_i sqrt(m_i) e_i / M_layer. Subtract the global centroid
    before projecting on the unit normal and plane. Return multiplet traces
    divided by rank, plus raw complex centroids in inverse sqrt(amu).
    """
    ids = layer_indices(layer_ids)
    freq = np.asarray(frequencies, float)
    e = np.asarray(vectors, complex)
    m = np.asarray(masses, float)
    n = np.asarray(normal, float)
    if (m.shape != ids.shape or not np.isfinite(m).all() or np.any(m <= 0)
            or n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) == 0):
        raise ValueError("Supply one layer and positive mass per atom and a finite normal.")
    if (freq.ndim != 1 or not len(freq) or e.shape != (3 * len(m), len(freq))
            or not np.isfinite(freq).all() or not np.isfinite(e).all()
            or not np.isfinite(tolerance) or tolerance < 0
            or not np.allclose(e.conj().T @ e, np.eye(len(freq)), atol=1e-7, rtol=0)):
        raise ValueError("Expected orthonormal columns and signed Gamma frequencies.")
    n = n / np.linalg.norm(n)
    membership = np.arange(1, ids.max() + 1)[:, None] == ids
    M = membership @ m
    centers = np.einsum("la,axj->jlx", membership * np.sqrt(m),
                        e.reshape(len(m), 3, -1)) / M[None, :, None]
    mean = np.average(centers, axis=1, weights=M)
    relative = centers - mean[:, None]
    normal_part = (relative @ n)[..., None] * n
    shear = relative - normal_part
    translation = M.sum() * np.sum(abs(mean)**2, axis=1)
    breathing = np.einsum("jlx,l->j", abs(normal_part)**2, M)
    lateral = np.einsum("jlx,l->j", abs(shear)**2, M)
    internal = 1 - translation - breathing - lateral
    weights = np.column_stack((translation, breathing, lateral, internal))
    layer_weights = np.sum(abs(relative)**2, axis=-1) * M
    ranks = np.empty(len(freq), int)
    for group in _groups(freq, tolerance):
        weights[group] = weights[group].mean(axis=0)
        layer_weights[group] = layer_weights[group].mean(axis=0)
        ranks[group] = len(group)
    names = np.array(["translation", "breathing", "shear", "internal"])
    labels = np.where(weights.max(axis=1) > 0.5 + 1e-10,
                      names[weights.argmax(axis=1)], "mixed")
    return dict(frequencies_thz=freq, layer_ids=ids, layer_masses_amu=M,
                normal=n, centroids=centers, layer_weights=layer_weights,
                weights=weights, columns=names, labels=labels, multiplicity=ranks)
