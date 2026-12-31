"""Separate exact rigid translations from the optical Gamma eigensystem."""

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ


def signed_frequencies(eigenvalues):
    """Convert mass-weighted eigenvalues to cyclic THz, retaining their signs."""
    return np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * EV_AMU_ANG2_TO_THZ


def translation_eigensystem(matrix, masses, assembly_scale, terms, vectors=True):
    """Separate translations when their residual is consistent with roundoff.

    The scale describes contributions before cancellation, not the norm
    of the Gamma matrix, which may vanish in a one-atom primitive.
    Return None for matrices whose existing translation residual is too
    large to justify this numerical separation.
    """
    weights = np.sqrt(np.asarray(masses, dtype=float))
    weights /= np.linalg.norm(weights)
    eye = np.eye(3)
    translations = np.kron(weights[:, None], eye)
    # Allow for assembly, symmetrization and the matrix-vector product.
    budget = 8 * np.finfo(float).eps * (terms + len(matrix)) * assembly_scale
    if np.max(np.abs(matrix @ translations)) > budget:
        return None

    if len(weights) == 1:
        return np.zeros(3), translations if vectors else None

    # A Householder reflection gives a deterministic atomic complement.
    direction = weights.copy()
    direction[0] += 1.0
    tail = np.eye(len(weights))[:, 1:]
    tail -= (2 / np.dot(direction, direction)) * np.outer(direction, direction[1:])
    complement = np.kron(tail, eye)
    reduced = complement.T @ matrix @ complement
    reduced = 0.5 * (reduced + reduced.conj().T)
    if vectors:
        values, modes = np.linalg.eigh(reduced)
        columns = np.column_stack((translations, complement @ modes))
    else:
        values = np.linalg.eigvalsh(reduced)
        columns = None
    values = np.r_[np.zeros(3), signed_frequencies(values)]
    order = np.argsort(values, kind="stable")
    return values[order], columns[:, order] if vectors else None
