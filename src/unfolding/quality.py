"""Inspect actual supercell mode weights without extrapolating a Gamma Hessian."""

import numpy as np

from canvas.io.quality_evidence import criterion, finite, missing
from canvas.unfolding.mapper import _integer_matrix


def evaluate(task, f, params):
    """Check projector trace (actual modes divided by cell multiplicity)."""
    out = {
        "weight_trace": missing("Need the host-to-supercell transformation."),
        "finite_k": missing("Need explicit IFC image coverage and q points."),
        "subspace": missing("Need matched degenerate groups and reference weights."),
    }
    out["eigenpairs"] = missing("Need a recorded eigenpair residual and its limit.")
    if "eigenpair_residual" in f and "eigenpair_limit" in f:
        value = float(finite(f["eigenpair_residual"]))
        limit = float(finite(f["eigenpair_limit"]))
        out["eigenpairs"] = criterion(0 <= value <= limit, value=value, limit=limit)
    if f.get("weights") is None:
        return out
    w = finite(f["weights"])
    if w.ndim != 2 or w.shape[1] % 3:
        raise ValueError("Expect q by supercell modes.")
    tol = 1e-7
    out["bounds"] = criterion(w.min() >= -tol and w.max() <= 1 + tol)
    fc = f.get("fc_data")
    sc = f.get("unfolding_supercell")
    host = f.get("reference_primitive")
    matrix = f.get("unfolding_matrix")
    if sc is not None and host is not None:
        matrix = finite(sc.lattice) @ np.linalg.inv(host.lattice)
        if not np.allclose(matrix, np.rint(matrix), atol=1e-7, rtol=0):
            raise ValueError("Incommensurate lattice transformation.")
        matrix = np.rint(matrix)
        out["dimension"] = criterion(w.shape[1] == 3 * sc.num_atoms)
    if matrix is not None:
        matrix = _integer_matrix(matrix)
        count = round(abs(np.linalg.det(matrix)))
        if f.get("weights_by_g") is not None:
            resolved = finite(f["weights_by_g"])
            if resolved.shape != (count, w.shape[1]):
                raise ValueError("Require every G for one common supercell mode basis.")
            deviation = float(np.max(abs(resolved.sum(0) - 1)))
            out["sum_g"] = criterion(
                deviation <= tol
                and resolved.min() >= -tol
                and resolved.max() <= 1 + tol,
                max_error=deviation,
            )
        expected = w.shape[1] / count
        error = float(max(abs(w.sum(axis=1) - expected)))
        out["weight_trace"] = criterion(
            error <= tol, expected=expected, max_error=error
        )
        gamma = f.get("gamma_only")
        if gamma is None and fc is not None and sc is not None:
            gamma = fc.supercell.num_atoms == sc.num_atoms
        if gamma is not None and f.get("q_coords_frac") is not None:
            q = finite(f["q_coords_frac"])
            if q.shape != (len(w), 3):
                raise ValueError("Inconsistent q grid.")
            folded = q @ matrix.T
            commensurate = np.allclose(folded, np.rint(folded), atol=1e-10, rtol=0)
            out["finite_k"] = criterion(
                not gamma
                or (
                    commensurate
                    and not f.get("continuous_dispersion")
                    and f.get("total_dos") is None
                ),
                gamma_only=bool(gamma),
                commensurate=bool(commensurate),
            )
    if f.get("partial_weights") is not None:
        partial = finite(f["partial_weights"])
        if partial.ndim != 3 or partial.shape[1:] != w.shape:
            raise ValueError("Inconsistent partial weights.")
        out["channels"] = missing("Selected channels need not partition all atoms.")
        if f.get("channels_partition_atoms"):
            out["channels"] = criterion(
                np.allclose(partial.sum(axis=0), w, atol=tol, rtol=0)
            )
    if f.get("reference_weights") is not None and f.get("mode_groups"):
        ref = finite(f["reference_weights"])
        groups = f["mode_groups"]
        if ref.shape != w.shape or sorted(i for g in groups for i in g) != list(
            range(w.shape[1])
        ):
            raise ValueError("Subspaces must partition the same mode basis.")
        err = max(np.max(abs((ref[:, g] - w[:, g]).sum(axis=1))) for g in groups)
        out["subspace"] = criterion(err <= tol, max_error=float(err))
    return out
