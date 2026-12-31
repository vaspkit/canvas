"""Offline strain-window and tensor checks shared by SOEC and TOEC."""

from itertools import permutations

import numpy as np

from canvas.io.quality_evidence import finite, missing, sensitivity


def evaluate(task, f, params):
    """Check native response coefficients, with no inferred shear conversion."""
    out = {
        "strain_window": missing("Need paired strains and an inner fit."),
        "tensor_symmetry": missing("No active Voigt tensor."),
        "independent_constants": missing("No independent tensor reference."),
    }
    curves = f.get("raw_curve_data") or {}
    comparisons = {}
    for key, data in curves.items():
        x, y = finite(data["strains"]), finite(data["responses"])
        if x.ndim != 1 or x.shape != y.shape or np.unique(x).size != len(x):
            raise ValueError("Invalid strain observations.")
        if data.get("unit") not in ("GPa", "eV", "N/m", "nN"):
            comparisons[key] = missing("Unknown response unit.")
            continue
        order = (2 if data.get("unit") == "eV" else 1) + int(task == "toec")
        idx = np.argsort(x)
        paired = np.allclose(x[idx], -x[idx][::-1], atol=1e-14, rtol=0)
        if not paired or len(x) - 2 <= order:
            comparisons[key] = dict(
                status="WARNING" if not paired else "NOT_CHECKED",
                reason="Need symmetric positive and negative strains "
                "with inner support.",
            )
            continue
        inner = idx[1:-1]
        full = np.polyfit(x, y, order)[0]
        delta = np.polyfit(x[inner], y[inner], order)[0] - full
        comparisons[key] = sensitivity(
            delta,
            f.get("coefficient_limits", {}).get(key),
            unit=data["unit"],
            order=order,
            full_coefficient=float(full),
        )
    if comparisons:
        from canvas.io.quality import summarize

        out["strain_window"] = dict(status=summarize(comparisons), curves=comparisons)
    key = (
        "toec_tensor_6x6x6"
        if task == "toec"
        else ("stiffness_2d" if f.get("is_2d") else "stiffness_matrix")
    )
    if f.get(key) is None or f.get("is_1d"):
        return out
    tensor = finite(f[key])
    rank = 3 if task == "toec" else 2
    if tensor.ndim != rank or len(set(tensor.shape)) != 1:
        raise ValueError("Invalid Voigt tensor shape.")
    error = max(
        np.abs(tensor - tensor.transpose(p)).max() for p in permutations(range(rank))
    )
    out["tensor_symmetry"] = sensitivity(
        error,
        f.get("symmetry_limit", 0.0),
        criterion="Voigt index permutations of the reported tensor",
    )
    out["point_group"] = missing(
        "Need Cartesian point-group rotations and a full 3D tensor."
    )
    if f.get("strain_rotations_cartesian") is not None and tensor.shape[0] == 6:
        from canvas.core.symmetry import compute_bond_matrix

        rotations = finite(f["strain_rotations_cartesian"])
        if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
            raise ValueError("Expected a stack of Cartesian rotations.")
        residual = 0.0
        for rotation in rotations:
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0):
                raise ValueError("Nonorthogonal point group operation.")
            k = compute_bond_matrix(rotation)
            rotated = (
                k.T @ tensor @ k
                if rank == 2
                else np.einsum("ia,jb,kc,ijk->abc", k, k, k, tensor, optimize=True)
            )
            residual = max(residual, np.max(abs(tensor - rotated)))
        out["point_group"] = sensitivity(
            residual,
            f.get("point_group_limit"),
            operations=len(rotations),
            criterion="Engineering strain invariance",
        )
    ref = f.get("reference_tensor")
    if ref is not None:
        ref = finite(ref)
        if (
            ref.shape != tensor.shape
            or f.get("shear_convention") != "engineering"
            or not f.get("matching_units")
        ):
            raise ValueError("Require matching units and engineering shear.")
        out["independent_constants"] = sensitivity(
            np.max(abs(tensor - ref)), f.get("tensor_limit")
        )
    return out
