"""Additional scientific screens for native scans, independent of scalar plateaus."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from canvas.io.result_diagnostics import compare_phonon_spectra

BAND_LIMIT_THZ = 0.05
KAPPA_LIMIT = 0.05
AXES = {
    "phonon": ("supercell_matrix", "finite_disp"),
    "qha": ("strain_range", "num_volumes"),
    "anharmonic": ("qpoint_mesh", "pair_cutoff", "triplet_cutoff", "smearing_width"),
}


def profile(task, result, options):
    """Capture only the arrays needed to validate and replay one trial."""
    try:
        if task == "phonon":
            if options.get("input_fc_file"):
                raise ValueError(
                    "A fixed IFC2 cannot test new displacements or supercells."
                )
            q = np.asarray(result.q_coords_frac, float)
            bands = np.asarray(result.bands, float)
            breaks = np.isnan(q).all(axis=1) & np.isnan(bands).all(axis=1)
            if (
                not np.isfinite(q[~breaks]).all()
                or not np.isfinite(bands[~breaks]).all()
            ):
                raise ValueError("Invalid phonon data outside a path break.")
            cell = np.asarray(options.get("supercell_matrix", []))
            if cell.ndim == 1:
                cell = np.diag(cell)
            multiplicity = round(abs(np.linalg.det(cell))) if cell.size else None
            return dict(
                multiplicity=multiplicity,
                q=q[~breaks].tolist(),
                bands=bands[~breaks].tolist(),
                breaks=np.flatnonzero(breaks).tolist(),
                stable=bool(result.is_dynamically_stable),
            )
        if task == "qha":
            from canvas.qha.window import window_profile

            data = window_profile(
                result.temperatures,
                result.raw_volumes,
                result.v0_t,
                result.b_t,
                result.alpha_l,
                result.cv,
                result.num_prim,
            )
            data["inner"] = getattr(result, "volume_window", {})
            return data

        t = np.asarray(result.temperatures, float)
        k = np.asarray(result.kappa_tensors, float)
        if (
            t.ndim != 1
            or not t.size
            or k.shape != (len(t), 3, 3)
            or not np.isfinite(t).all()
            or not np.isfinite(k).all()
        ):
            raise ValueError(
                "Require finite conductivity tensors at every temperature."
            )
        stats = result.symmetry_statistics
        if (
            not stats.get("tensor_consistent")
            or stats.get("negative_linewidths", True)
            or not stats.get("minimum_frequency_thz", -np.inf) >= -0.05
        ):
            raise ValueError("Unverified modal tensor, spectrum or linewidths.")
        bound = stats.get("half_min_plane_spacing")
        if bound is not None:
            for name in ("pair_cutoff", "triplet_cutoff"):
                radius = options.get(name)
                if radius is not None and radius > bound + 1e-4:
                    raise ValueError(
                        f"{name} exceeds half the minimum plane spacing "
                        f"({bound:.5g} Angstrom). Check periodic aliasing."
                    )
        return dict(
            temperatures=t.tolist(),
            kappa=k.tolist(),
            pair_cutoff=stats.get("sampled_pair_count"),
            triplet_cutoff=stats.get("triplet_support_count"),
            imported=bool(options.get("input_fc3_file")),
            mesh=options.get("qpoint_mesh"),
            method=getattr(result, "integration_method", None),
        )
    except (ValueError, AttributeError, TypeError, IndexError) as exc:
        return {"error": str(exc)}


def _transport(axis, a, b):
    """Use the earlier tensor as reference and also test each diagonal."""
    if a["temperatures"] != b["temperatures"]:
        raise ValueError("Transport temperature grids differ.")
    if axis == "smearing_width":
        if a["method"] != "gaussian" or b["method"] != "gaussian":
            raise ValueError("Width scans require Gaussian integration.")
    elif axis == "qpoint_mesh":
        if a["mesh"] is None or b["mesh"] is None:
            raise ValueError("Unknown mesh.")
        delta = np.subtract(b["mesh"], a["mesh"])
        if np.any(delta < 0) or not np.any(delta > 0):
            raise ValueError("Refine the mesh without coarsening another dimension.")
    else:
        if axis == "pair_cutoff" and (a["imported"] or b["imported"]):
            raise ValueError("A fixed IFC3 archive cannot test pair sampling.")
        if not a[axis] or not b[axis] or a[axis] >= b[axis]:
            raise ValueError("No verified increase in sampled IFC3 support.")
    x, y = (np.asarray(p["kappa"]) for p in (a, b))
    scale = np.linalg.norm(x, axis=(1, 2))
    if not scale.any():
        raise ValueError("No nonzero reference conductivity.")
    change = np.linalg.norm(y - x, axis=(1, 2))
    if np.any((scale == 0) & (change != 0)):
        raise ValueError("Undefined relative change from a zero reference tensor.")
    norm = np.divide(change, scale, out=np.zeros_like(change), where=scale > 0)
    diagonal = np.abs(np.diagonal(x, axis1=1, axis2=2))
    delta = np.abs(np.diagonal(y - x, axis1=1, axis2=2))
    if np.any((diagonal == 0) & (delta != 0)):
        raise ValueError("Undefined relative change from a zero diagonal component.")
    ratios = np.divide(delta, diagonal, out=np.zeros_like(delta), where=diagonal > 0)
    worst = np.maximum(norm, ratios.max(axis=1))
    peak = int(worst.argmax())
    return dict(
        support_counts=[a[axis], b[axis]] if axis in ("pair_cutoff", "triplet_cutoff") else None,
        status="within_tolerance" if worst[peak] <= KAPPA_LIMIT else "sensitive",
        relative_limit=KAPPA_LIMIT,
        max_tensor_relative=float(norm.max()),
        max_diagonal_relative=ratios.max(axis=0).tolist(),
        temperature_k=a["temperatures"][peak],
        message=(
            f"Maximum tensor or diagonal change {worst[peak]:.3%} "
            f"at {a['temperatures'][peak]:g} K (screen {KAPPA_LIMIT:g})."
        ),
    )


def compare(task, axis, a, b):
    """Compare two fixed-background settings, without solving a new model."""
    try:
        for p in (a, b):
            if "error" in p:
                raise ValueError(p["error"])
        if task == "phonon":
            if axis == "supercell_matrix" and (
                not a["multiplicity"]
                or not b["multiplicity"]
                or a["multiplicity"] >= b["multiplicity"]
            ):
                raise ValueError("Supercell multiplicity did not increase.")
            if a["breaks"] != b["breaks"]:
                raise ValueError("Different path breaks.")
            check = compare_phonon_spectra(
                a["q"],
                a["bands"],
                b["q"],
                b["bands"],
                tolerance_thz=BAND_LIMIT_THZ,
            )
            delta = check["maximum_difference_thz"]
            changed = len(check["changed_instability_q_indices"])
            stable = a["stable"] and b["stable"]
            check.update(
                status=(
                    "within_tolerance"
                    if stable and not changed and delta <= BAND_LIMIT_THZ
                    else "sensitive"
                ),
                message=(
                    f"Max frequency shift {delta:.5g} THz "
                    f"(limit {BAND_LIMIT_THZ:g}), instability count changed "
                    f"at {changed} q points, both dynamically stable: {stable}."
                ),
            )
            return check
        if task == "qha":
            from canvas.qha.window import compare_windows

            check = compare_windows(a, b)
            for p in (a, b):
                if p["inner"].get("fit_failed"):
                    raise ValueError(p["inner"]["message"])
                if p["inner"].get("status") == "sensitive":
                    check.update(status="sensitive", inner_window=p["inner"])
                    check["message"] += (
                        " Inner window sensitive. " + p["inner"]["message"]
                    )
                    break
            return check
        return _transport(axis, a, b)
    except ValueError as exc:
        return dict(status="insufficient_data", message=str(exc))


def screen(task, settings, profiles, axes, start, steps):
    """Check all pairs on each axis within the proposed rectangular suffix."""
    checks = {}
    # Locate the suffix once. A trial axis can contain vector or matrix settings.
    allowed = {}
    if start is not None:
        for k, v in settings[start].items():
            allowed[k] = {str(x) for x in axes[k][axes[k].index(v) :]}
    for axis in axes:
        if axis not in AXES[task]:
            continue
        groups = defaultdict(list)
        for i, setting in enumerate(settings):
            if allowed and any(str(v) not in allowed[k] for k, v in setting.items()):
                continue
            background = tuple((k, str(v)) for k, v in setting.items() if k != axis)
            groups[background].append(i)
        issue = None
        count = 0
        last = None
        for group in groups.values():
            for i, j in combinations(group, 2):
                check = compare(task, axis, profiles[i], profiles[j])
                last = dict(check, rows=[i, j])
                count += 1
                if check["status"] != "within_tolerance":
                    # No suffix starting at or before this row can pass.
                    issue = last
        entry = (
            issue
            or last
            or dict(
                status="insufficient_data",
                message="No matched comparison.",
            )
        )
        if not groups or min(map(len, groups.values())) <= steps:
            entry = dict(
                entry,
                comparison_status=entry["status"],
                status="insufficient_data",
                message=f"Need {steps + 1} settings. " + entry["message"],
            )
        checks[axis] = dict(entry, comparisons=count)
    return checks
