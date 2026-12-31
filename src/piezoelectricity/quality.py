"""Branch continuity and response diagnostics in the reported units."""

import numpy as np

from canvas.polarization.normalization import SI_FACTORS


def check_branch(ref, sample, dim, measure):
    """Reject large jumps instead of applying an unverified polarization quantum."""
    for mode in ("clamped", "relaxed"):
        if mode not in sample:
            continue
        change = np.asarray(sample[mode]["proper"]) - ref["proper"]
        shift = change * measure / SI_FACTORS[dim]
        if np.linalg.norm(shift) / len(ref["positions_a"]) > 0.25:
            raise ValueError("Polarization branch jump. Reduce strain and check phase")


def diagnostics(steps):
    """Report discrepancies independently of the material-dependent magnitude."""
    first = steps[0]["measured"]
    result = dict(projection_norm=steps[0]["projection_norm"])
    if len(steps) > 1:
        last = steps[1]["measured"]
        result["step_max_abs"] = {
            k: float(np.max(abs(np.asarray(v) - last[k]))) for k, v in first.items()
        }
    if "e_ion_proper" in first and "e_born" in first:
        delta = np.asarray(first["e_ion_proper"]) - first["e_born"]
        result.update(born_error=delta.tolist(), born_max_abs=float(abs(delta).max()))
    return result


def branch_warnings(rows):
    """Flag a finite offset that persists as a signed strain approaches zero.

    The 0.02 Å screen is a conservative continuity diagnostic, not a phase
    classifier. A linear internal displacement halves with the strain.
    A nearly constant offset instead gives a singular apparent derivative.
    """
    pairs = {}
    for row in rows[1:]:
        if "relaxed" in row:
            key = (row["direction"], int(np.sign(row["strain"])))
            pairs.setdefault(key, []).append(row)
    warnings = []
    for (name, sign), points in pairs.items():
        if len(points) != 2:
            continue
        near, far = sorted(points, key=lambda r: abs(r["strain"]))
        u = np.asarray(near["relaxed"]["internal_a"])
        v = np.asarray(far["relaxed"]["internal_a"])
        intercept = np.linalg.norm(2 * u - v, axis=1).max()
        if intercept > max(0.02, 0.5 * np.linalg.norm(u, axis=1).max()):
            warnings.append(dict(direction=name, sign=sign, offset_a=float(intercept)))
    return warnings


def symmetry_checks(ops, selected, voigt, steps):
    """Test forbidden and signed-equivalent components of the proper tensor.

    In row-major order the symmetry action on e is R e T^{-1}, where
    T acts on engineering strain. Equal or opposite rows of the invariant
    projector enforce signed component relationships in the actual frame.
    """
    projector = np.mean([np.kron(r, np.linalg.inv(t).T) for r, t in ops], axis=0)
    size = len(voigt)
    names = [f"{axis},{j}" for axis in "xyz" for j in voigt]
    forbidden = np.linalg.norm(projector, axis=1) < 1e-8
    relations = []
    for i in range(len(names)):
        if forbidden[i]:
            continue
        for j in range(i):
            if forbidden[j]:
                continue
            for sign in (1, -1):
                if np.linalg.norm(projector[i] - sign * projector[j]) < 1e-8:
                    relations.append((i, j, sign))
    reports = []
    for step in steps:
        residuals = {}
        for key, values in step["measured"].items():
            if not key.endswith("_proper"):
                continue
            raw = np.full((3, size), np.nan)
            raw[:, selected] = values
            x = raw.ravel()
            residuals[key] = dict(
                forbidden={names[i]: float(x[i]) for i in np.flatnonzero(forbidden)
                           if np.isfinite(x[i])},
                equivalent=[dict(left=names[i], right=names[j], sign=s,
                                 residual=float(x[i] - s * x[j]))
                            for i, j, s in relations if np.isfinite([x[i], x[j]]).all()],
            )
        reports.append(dict(strain=step["step"], residuals=residuals))
    return dict(forbidden=[names[i] for i in np.flatnonzero(forbidden)],
                measured_columns=[voigt[i] for i in selected], checks=reports)
