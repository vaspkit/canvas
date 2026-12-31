"""Read-only next steps derived from native convergence observations."""

from itertools import combinations
from math import prod

import numpy as np


def next_step(report):
    """Return scoped advice. Never submit a task or replace the accepted setting."""
    state = report.get("status")
    checks = report.get("convergence_checks") or {}
    pending = [k for k, v in checks.items() if v["status"] != "within_tolerance"]
    answer = dict(
        execute=False,
        reason=state,
        proposals=[],
        untested=report.get("unchecked_axes", []),
    )
    if state == "inactive_parameter":
        return dict(
            answer, action="change_observable_or_method",
            untested=report["inactive_axes"],
        )
    if state == "stable" and not pending:
        return dict(answer, action="stop_on_tested_axes")
    if state in ("budget_exhausted", "cancelled", "insufficient_replicas"):
        return dict(answer, action="review_budget_or_replication")
    rows = report.get("rows") or []
    if len(rows) < 2:
        return dict(answer, action="collect_missing_settings")
    if (report.get("task") == "md" and state == "unresolved"
            and "joint_support" not in report and "criterion" in report):
        rule = report["criterion"]
        tail = rows[-rule["stable_steps"] - 1:]
        if (len(tail) > rule["stable_steps"]
                and all(r["half_width_95"] is not None for r in tail)):
            means = np.array([r["mean"] for r in tail])
            half = np.array([r["half_width_95"] for r in tail])
            limit = rule["absolute_tolerance"] + rule["relative_tolerance"] * max(
                abs(means)
            )
            # Separate changes in the means from unresolved sampling noise.
            if np.ptp(means) <= limit < max(means + half) - min(means - half):
                return dict(
                    answer, reason="sampling_uncertainty",
                    action="increase_independent_sampling",
                )
    for axis in pending or [report.get("parameter")]:
        if axis not in (
            "supercell_matrix",
            "qpoint_mesh",
            "finite_disp",
            "smearing_width",
            "strain_range",
            "num_volumes",
            "pair_cutoff",
            "triplet_cutoff",
        ):
            continue
        values = []
        for row in rows:
            setting = row["setting"]
            value = setting.get(axis) if isinstance(setting, dict) else setting
            if value is not None and value not in values:
                values.append(value)
        if len(values) < 2:
            continue
        reason = checks.get(axis, {}).get("message", state)
        x, y = map(np.asarray, values[-2:])
        proposal = None
        kind = "review_sampling"
        if axis in ("supercell_matrix", "qpoint_mesh"):
            kind = (
                "new_ifc2"
                if axis == "supercell_matrix"
                else "integrate_with_verified_ifcs"
            )
            if (
                x.shape == y.shape
                and x.ndim <= 1
                and x.dtype.kind in "iu"
                and y.dtype.kind in "iu"
                and np.all(y >= x)
                and np.any(y > x)
            ):
                proposal = (y + (y - x)).tolist()
        elif axis == "num_volumes" and y.ndim == 0 and y > x:
            proposal = int(y + (y - x))
            kind = "new_volume_support"
        elif axis in ("pair_cutoff", "triplet_cutoff"):
            kind = "identify_next_distinct_ifc3_shell"
        elif axis == "finite_disp":
            kind = "new_displacement_pairs"
        elif axis == "smearing_width":
            kind = "compare_widths_at_fixed_mesh"
        if proposal in values:
            proposal = None
        answer["proposals"].append(
            dict(
                axis=axis,
                previous=values[-1],
                candidate=proposal,
                evidence=reason,
                required=kind,
                approval_required=True,
            )
        )
    return dict(
        answer,
        action="review_refinement" if answer["proposals"] else "inspect_evidence",
    )


def joint_support(points, axes, rows=None):
    """Verify unique Cartesian grid support independently of the scalar range."""
    names = tuple(axes)
    if not axes or any(not len(vals) for vals in axes.values()):
        raise ValueError("An empty grid cannot demonstrate joint support.")
    expected = prod(len(a) for a in axes.values())
    seen = {}
    for row in points:
        if set(row) != set(names):
            raise ValueError("Missing or extra scan axis.")
        index = tuple(axes[name].index(row[name]) for name in names)
        if index in seen:
            raise ValueError("Repeated grid point.")
        seen[index] = len(seen)
    summary = {
        "complete": len(seen) == expected,
        "missing_points": expected - len(seen),
        "observed_points": len(seen),
    }

    if rows is None or not summary["complete"]:
        return summary
    # Mixed differences are descriptive. The existing plateau test is unchanged.
    values = np.empty(tuple(len(axes[k]) for k in names))
    for index, position in seen.items():
        values[index] = rows[position]["mean"]
    if len(rows) != expected or not np.isfinite(values).all():
        raise ValueError("Need one finite mean per setting.")
    summary["max_fixed_background_span"] = {
        name: float(np.ptp(values, axis=i).max()) for i, name in enumerate(names)
    }
    summary["max_mixed_difference"] = {
        names[i] + " / " + names[j]: float(
            np.max(abs(np.diff(np.diff(values, axis=i), axis=j)))
        )
        for i, j in combinations(range(len(names)), 2)
        if min(values.shape[i], values.shape[j]) > 1
    }
    return summary
