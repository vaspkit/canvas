"""Evaluate NEB path and Dimer stationary-point evidence without new forces."""

import numpy as np

from canvas.io.quality_evidence import criterion, finite, missing, sensitivity


def evaluate(task, f, params):
    """Use native CI residuals and the original projected Hessian convention."""
    out = {"saddle_order": missing("No resolved projected Hessian.")}
    if task == "dimer":
        selected = [
            row for row in f.get("searches", []) if row.get("status") == "first_order"
        ]
        if selected and all("spectrum" in row for row in selected):
            eig = [finite(row["spectrum"]) for row in selected]
            counts = [int(np.sum(v < 0)) for v in eig]
            out["saddle_order"] = criterion(
                all(n == 1 and min(abs(v)) > 1e-5 for n, v in zip(counts, eig)),
                negative_counts=counts,
            )
        return out
    out.update(
        path_forces=missing("Need image force vectors and tolerance."),
        barrier_change=missing("Need a matched image refinement."),
    )
    if f.get("reaction_coordinates") is None:
        return out
    s = finite(f["reaction_coordinates"])
    ds = np.diff(s)
    if len(s) < 3 or not (ds > 0).all():
        return dict(out, spacing=criterion(False))
    out["spacing"] = criterion(True, minimum=float(ds.min()), maximum=float(ds.max()))
    ci = f.get("climbing_index") if f.get("climbing_active") else None
    if ci is not None and not 0 < ci < len(s) - 1:
        return dict(out, climbing_image=criterion(False))
    if f.get("perp_forces") is not None and f.get("fmax") is not None:
        forces = finite(f["perp_forces"]).copy()
        if forces.ndim != 3 or len(forces) != len(s) - 2 or forces.shape[-1] != 3:
            raise ValueError("Expected internal image forces in eV/Angstrom.")
        if params.get("auto_neb") or params.get("multi_ci") or ci is not None:
            if f.get("projected_forces") is None:
                return out
            projected = finite(f["projected_forces"])
            if projected.shape != forces.shape:
                raise ValueError("Incompatible CI forces.")
            if params.get("auto_neb") or params.get("multi_ci"):
                forces = projected
            else:
                forces[ci - 1] = projected[ci - 1]
        peak = float(np.linalg.norm(forces, axis=-1).max())
        limit = float(finite(f["fmax"]))
        out["path_forces"] = criterion(
            peak < limit, value=peak, limit=limit, unit="eV/Angstrom", climbing_index=ci
        )
    row = f.get("saddle_check") or {}
    point = row.get("points", {}).get("saddle")
    if point and "eigenvalues" in point and "tolerance" in row:
        eig = finite(point["eigenvalues"])
        tol = float(row["tolerance"])
        count = int(np.sum(eig < -tol))
        out["saddle_order"] = criterion(
            row.get("status") == "first_order"
            and count == 1
            and min(abs(eig)) > max(tol, point.get("asymmetry", 0)),
            negative=count,
        )
    if "previous_barrier_ev" in f and "forward_barrier" in f:
        out["barrier_change"] = sensitivity(
            f["forward_barrier"] - f["previous_barrier_ev"],
            f.get("barrier_limit_ev"),
            unit="eV",
        )
    return out
