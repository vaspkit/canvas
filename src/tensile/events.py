"""Locate bracketed events on an existing loading or unloading branch."""

import numpy as np


def event_windows(strain, stress, stability, *, imag_tol_thz, modes=None,
                  branch_ids=None):
    """Find a stress maximum and first stiffness and finite-q sign changes.

    stability follows sample_stability rows. strain is engineering strain.
    Modes, if supplied, are matched ordered eigenvectors in a common basis.
    """
    x, y, data = (np.asarray(values, float) for values in (strain, stress, stability))
    if (x.ndim != 1 or len(x) < 2 or y.shape != x.shape
            or not np.isfinite([x, y]).all()
            or not (np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0))):
        raise ValueError("Provide one finite monotonic loading or unloading branch")
    if (data.ndim != 2 or data.shape[1] != 9 or not np.isfinite(imag_tol_thz)
            or imag_tol_thz < 0):
        raise ValueError("Expected nine-column stability data and nonnegative tolerance")
    ids = np.zeros(len(x), int) if branch_ids is None else np.asarray(branch_ids)
    if ids.shape != x.shape:
        raise ValueError("Need one branch identifier per sample")
    sample = data[:, 0].astype(int)
    if (not np.all(sample == data[:, 0]) or np.any(np.diff(sample) <= 0)
            or np.any(sample < 0) or np.any(sample >= len(x))
            or not np.allclose(x[sample], data[:, 1], atol=1e-8, rtol=0)):
        raise ValueError("Stability steps and strain path disagree")

    windows, suggestions = {}, set()

    def bracket(key, left, right):
        if len(set(ids[left:right+1])) != 1:
            return
        windows[key] = [float(x[left]), float(x[right])]
        suggestions.update(float(v) for v in (x[left:right]+x[left+1:right+1])/2)

    for i in range(1, len(y)-1):
        if y[i-1] < y[i] > y[i+1]:
            bracket("stress_peak", i-1, i+1)
            break
    for name, column, threshold in [
        ("gamma_curvature", 2, 0.), ("finite_q", 4, -imag_tol_thz)
    ]:
        for k in range(1, len(sample)):
            a, b = data[k-1:k+1, column]
            if not np.isfinite([a, b]).all():
                continue
            crossing = (a >= threshold > b if x[0] < x[-1] else b >= threshold > a)
            if crossing:
                bracket(name, sample[k-1], sample[k])
                break
    overlaps = None
    if modes is not None:
        vectors = np.asarray(modes)
        if vectors.ndim != 2 or len(vectors) != len(x) or not np.isfinite(vectors).all():
            raise ValueError("Supply one finite vector per strain in the same basis")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms <= 0):
            raise ValueError("Cannot compare zero modes")
        u = vectors / norms[:, None]
        overlaps = np.abs(np.sum(u[1:] * u[:-1].conj(), axis=1))**2
        overlaps = overlaps.tolist()
    ordered = sorted(windows, key=lambda name: min(windows[name]))
    ambiguous = [[a, b] for i, a in enumerate(ordered) for b in ordered[i+1:]
                 if max(windows[a]) >= min(windows[b])]
    return dict(direction="loading" if x[-1] > x[0] else "unloading",
                windows=windows, overlapping=ambiguous, mode_overlap_squared=overlaps,
                branch_changes=(np.flatnonzero(ids[1:] != ids[:-1])+1).tolist(),
                suggested_strains=sorted(suggestions))


def refine_events(samples, evaluate, *, imag_tol_thz, rounds):
    """Refine the first event brackets, never extrapolating beyond the branch.

    Each sample has strain, stress, stability row (nine columns as above)
    and a branch ID. A callable returns the same fields for a requested
    engineering strain. Preserve the coarse points and the sign of soft modes.
    """
    if type(rounds) is not int or rounds < 0:
        raise ValueError("Use a nonnegative integral refinement budget")
    rows = list(samples)
    history = []
    for iteration in range(rounds + 1):
        strain = [row["strain"] for row in rows]
        table = [[i, *row["stability"][1:]] for i, row in enumerate(rows)]
        summary = event_windows(
            strain, [r["stress"] for r in rows], table, imag_tol_thz=imag_tol_thz,
            branch_ids=[r["branch_id"] for r in rows],
        )
        history.append(summary)
        additions = sorted(set(summary["suggested_strains"])-set(strain),
                           reverse=strain[0] > strain[-1])
        if iteration == rounds or not additions:
            break
        for x in additions:
            result = evaluate(x)
            if result["strain"] != x:
                raise ValueError("Returned strain does not match requested sample")
            rows.append(result)
        rows.sort(key=lambda r: r["strain"], reverse=strain[0] > strain[-1])
    return dict(samples=rows, history=history)


def mode_continuity(matrices, *, degeneracy_tol):
    """Track the lowest eigenspace at one q in a common mass-weighted basis.

    D has shape (strain, 3N, 3N). The tolerance uses the same squared-frequency
    units as D. Tr(P_i P_j) is invariant under rotations within a degenerate
    subspace. Normalizing by the larger rank penalizes loss of dimensions.
    """
    d = np.asarray(matrices, complex)
    if (d.ndim != 3 or d.shape[0] < 2 or not d.shape[-1]
            or d.shape[-2] != d.shape[-1] or not np.isfinite(d).all()
            or not np.allclose(d, d.conj().swapaxes(1, 2), atol=1e-12, rtol=0)
            or not np.isfinite(degeneracy_tol) or degeneracy_tol < 0):
        raise ValueError("Use finite Hermitian matrices and a nonnegative tolerance")
    values, vectors = np.linalg.eigh(d)
    ranks = np.sum(values - values[:, :1] <= degeneracy_tol, axis=1)
    bases = [m[:, :n] for m, n in zip(vectors, ranks)]
    continuity = [float(np.linalg.norm(u.conj().T @ v)**2/max(u.shape[1], v.shape[1]))
                  for u, v in zip(bases, bases[1:])]
    return dict(lowest=values[:, 0].tolist(), ranks=ranks.tolist(),
                projector_overlap=continuity)
