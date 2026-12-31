"""Evidence-scoped quality checks. A successful solver exit is not a physical test."""

import numpy as np


def _test(ok, **evidence):
    """Record an evaluated criterion separately from untested evidence."""
    return dict(status="PASS" if ok else "FAIL", **evidence)


def _unknown(reason):
    return dict(status="NOT_CHECKED", reason=reason)


def _relax(fields):
    """Apply the active optimizer tolerances, including reduced periodicity."""
    params = fields.get("params", {})
    checks = {
        "optimizer": _test(
            fields["converged"], reason=fields.get("termination_reason", "")
        )
    }
    unit = fields.get("cell_residual_unit", "GPa")
    cell_key = {
        "GPa": "stress_tol",
        "N/m": "in_plane_stress_tol",
        "nN": "axial_force_tol",
    }.get(unit)
    for name, active, key, residual, units in (
        (
            "force",
            params.get("relax_atoms", True),
            "force_tol",
            "final_fmax",
            "eV/Angstrom",
        ),
        ("cell", params.get("relax_cell"), cell_key, "final_cell_residual", unit),
    ):
        if not active:
            continue
        value, tolerance = fields.get(residual), params.get(key)
        if value is None or tolerance is None:
            checks[name] = _unknown("Missing residual or active tolerance.")
        else:
            ok = np.isfinite(value) and 0 <= value < tolerance
            checks[name] = _test(
                ok,
                value=float(value) if np.isfinite(value) else None,
                limit=float(tolerance),
                unit=units,
            )
    return checks


def _elastic(fields):
    """Use the positive-definite stiffness criterion in its native subspace."""
    dim = 1 if fields.get("is_1d") else 2 if fields.get("is_2d") else 3
    unit = {1: "nN", 2: "N/m", 3: "GPa"}[dim]
    matrix = fields.get("stiffness_2d" if dim == 2 else "stiffness_matrix")
    if dim == 1:
        matrix = [[fields["stiffness_1d_nn"]]] if "stiffness_1d_nn" in fields else None
    eig = np.asarray(fields.get("eigenvalues", []), float)
    if matrix is not None:
        c = np.asarray(matrix, float)
        size = {1: 1, 2: 3, 3: 6}[dim]
        if c.shape != (size, size) or not np.isfinite(c).all():
            return {"elastic_stability": _test(False, reason="Invalid stiffness.")}
        eig = np.linalg.eigvalsh((c + c.T) / 2)
    checks = {}
    if eig.size and np.isfinite(eig).all():
        limit = {1: 1e-6, 2: 3 * np.finfo(float).eps * abs(eig).max(), 3: 1e-4}[dim]
        checks["elastic_stability"] = _test(
            fields["is_stable"] and eig.min() > limit,
            minimum=float(eig.min()),
            limit=float(limit),
            unit=unit,
            input_crystal_system=fields.get("input_crystal_system"),
            criterion="Positive definiteness for the full active strain space",
        )
    else:
        checks["elastic_stability"] = (
            _test(False)
            if eig.size or not fields["is_stable"]
            else _unknown("No elastic spectrum.")
        )
    metrics = list(fields.get("fit_metrics", {}).values())
    if metrics and all("rmse" in m and "max_res" in m for m in metrics):
        residuals = np.array([[m["rmse"], m["max_res"]] for m in metrics])
        valid = np.isfinite(residuals).all() and (residuals >= 0).all()
        checks["fit_residuals"] = _test(valid, criterion="Finite nonnegative residuals")
        if valid:
            checks["fit_residuals"].update(
                max_rmse=float(residuals[:, 0].max()),
                max_res=float(residuals[:, 1].max()),
            )
    checks["fit_accuracy"] = _unknown(
        "Check strain range and fit errors in native units."
    )
    return checks


def _phonon(fields):
    """Reuse the native signed spectrum and positive-frequency DOS convention."""
    from canvas.phonon.dos import PhononDosIntegrator

    stable = bool(fields["is_dynamically_stable"])
    fc = fields.get("fc_data")
    checks = {"dynamic_stability": _test(stable)}
    bands = np.asarray(fields.get("bands", []), float)
    omega = np.asarray(fields.get("dos_omega", []), float)
    threshold = PhononDosIntegrator._IMAGINARY_TOL_THZ if omega.size else 1e-4
    if bands.size:
        q = np.asarray(fields.get("q_coords_frac", []))
        if bands.ndim == 2 and q.shape == (len(bands), 3):
            bands = bands[~(np.isnan(q).all(axis=1) & np.isnan(bands).all(axis=1))]
        checks["signed_modes"] = _test(
            np.isfinite(bands).all() and not np.any(bands < -threshold),
            below_limit=int((bands < -threshold).sum()),
            near_zero_negative=int(((bands >= -threshold) & (bands < 0)).sum()),
            limit_thz=-threshold,
        )
    ifc = getattr(fc, "ifc", None)
    if ifc is not None:
        residual = float(np.max(np.abs(np.sum(ifc, axis=2))))
        limit = 1e-11 * max(1.0, float(np.max(np.abs(ifc))))
        checks["translation_asr"] = _test(
            np.isfinite(residual) and residual <= limit,
            value=residual if np.isfinite(residual) else None,
            limit=limit if np.isfinite(limit) else None,
            unit="eV/Angstrom^2",
        )
    else:
        checks["translation_asr"] = _unknown("IFC2 unavailable.")
    count = 3 * getattr(getattr(fc, "primitive", None), "num_atoms", 0)
    if not count and bands.ndim == 2:
        count = bands.shape[1]
    if stable and omega.size and count and fields.get("total_dos") is not None:
        try:
            area = PhononDosIntegrator._mode_count(
                omega, fields["total_dos"], count, 0.005, True
            )
            checks["dos_normalization"] = _test(True, integral=area, modes=int(count))
        except (AssertionError, ValueError) as error:
            checks["dos_normalization"] = _test(False, reason=str(error))
    else:
        checks["dos_normalization"] = _unknown(
            "Requires a stable crystal and a sampled DOS."
        )
    checks["supercell_matrix"] = _unknown("Compare larger supercells.")
    checks["finite_disp"] = _unknown("Compare displacements at fixed supercell.")
    return checks


def _sampling(record):
    state = record.get("status")
    if state == "within_tolerance":
        return _test(True, reason=record.get("message"))
    if state == "sensitive":
        return _test(False, reason=record.get("message"))
    return _unknown(record.get("message", "No comparison recorded."))


def _thermal_consistency(fields):
    """Cross-check full-precision mol-cell quantities, including the zero-Cv limit."""
    from canvas.qha.engine import ANG3_GPA_TO_J_PER_MOL

    keys = ("temperatures", "v0_t", "alpha_v", "b_t", "b_s", "cp", "cv")
    if any(fields.get(k) is None for k in keys):
        return _unknown("Need expansion, moduli and both mol-cell heat capacities.")
    arrays = [np.asarray(fields[k], float) for k in keys]
    t, v, alpha, bt, bs, cp, cv = arrays
    if t.ndim != 1 or not t.size or any(a.shape != t.shape for a in arrays):
        return _unknown("Missing common temperature grid.")
    if not np.isfinite(arrays).all() or np.any(
        (cv < 0) | (t < 0) | (bt <= 0) | (v <= 0)
    ):
        return _test(False, reason="Invalid thermodynamic data.")
    delta = t * v * alpha**2 * bt * ANG3_GPA_TO_J_PER_MOL
    eps = 8 * np.finfo(float).eps
    heat_ok = np.isclose(cp, cv + delta, rtol=eps, atol=0)
    expected = np.divide(bt * cp, cv, out=bt.copy(), where=cv > 0)
    bulk_ok = np.isclose(bs, expected, rtol=eps, atol=0)
    bad = ~(heat_ok & bulk_ok) | ((cv == 0) & (delta > 0))
    return _test(
        not bad.any(),
        failed_indices=np.flatnonzero(bad).tolist(),
        criterion="Cp-Cv = T V alpha_V^2 B_T and B_S/B_T = Cp/Cv for Cv > 0",
    )


def _md(fields, params):
    """Report production data diagnostics without declaring equilibration."""
    from canvas.md.profiles import quality_statistics
    from canvas.soec.sampling import effective_samples

    checks = {
        "equilibration": _unknown("Confirm stationarity across independent blocks."),
        "diffusion_window": _unknown("Run md.diffusion_diagnostics on unwrapped data."),
    }
    checks["equilibration"]["requested_steps"] = params.get("equil_steps")
    t = np.asarray(fields.get("time_points_fs", []), float)
    values = np.asarray(fields.get("temperatures", []), float)
    if not fields.get("thermodynamic_data_available", True) or len(t) < 2:
        checks["production"] = _unknown("Insufficient thermodynamic history.")
        return checks
    if (
        values.shape != t.shape
        or not np.isfinite(values).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or np.any(values < 0)
    ):
        checks["production"] = _test(False, reason="Invalid time or temperature data.")
        return checks
    report = quality_statistics(t, {"T": values}, None)
    stats = report["statistics"]["T"]
    checks["production"] = _test(
        True,
        criterion="Finite temperatures and increasing times",
        frames=len(t),
        span_ps=float(t[-1] - t[0]) / 1000,
        block_means_k=stats["block_means"].tolist(),
        drift_k_ps=float(stats["drift_per_ps"]),
    )
    estimate = None
    if (
        len(t) >= 4
        and np.ptp(values) > 0
        and np.allclose(np.diff(t), t[1] - t[0], rtol=1e-10, atol=1e-10)
    ):
        estimate = effective_samples(values[:, None])
    checks["temperature_ess"] = (
        dict(
            status="WARNING" if estimate < 2 else "PASS",
            value=estimate,
            criterion="At least two estimated effective temperature samples only",
        )
        if estimate is not None
        else _unknown("Need fluctuating, uniformly sampled data.")
    )
    return checks


def _transport(fields):
    stats = fields.get("symmetry_statistics", {})
    checks = {
        axis: _unknown("Vary independently at fixed background.")
        for axis in ("qpoint_mesh", "pair_cutoff")
    }
    if fields.get("triplet_cutoff") is not None:
        checks["triplet_cutoff"] = _unknown("Compare distinct triplet supports.")
    if fields.get("integration_method", "gaussian") == "gaussian":
        checks["smearing_width"] = _unknown("Compare Gaussian widths at fixed mesh.")
    if "tied_image_blocks" in stats:
        count = int(stats["tied_image_blocks"])
        checks["periodic_images"] = dict(
            status="WARNING" if count else "PASS", tied_blocks=count
        )
    else:
        checks["periodic_images"] = _unknown("Missing joint image statistics.")
    bound = stats.get("half_min_plane_spacing")
    if bound:
        for field in ("cutoff", "triplet_cutoff"):
            if fields.get(field) is not None:
                radius = float(fields[field])
                checks[field + "_spacing"] = dict(
                    status="WARNING" if radius > bound + 1e-4 else "PASS",
                    radius_angstrom=radius,
                    half_spacing_angstrom=float(bound),
                    criterion="Conservative image screen only",
                )
    if "tensor_consistent" in stats:
        checks["modal_closure"] = _test(stats["tensor_consistent"])
    if "minimum_frequency_thz" in stats:
        checks["spectrum"] = _test(stats["minimum_frequency_thz"] >= -0.05)
    if "negative_linewidths" in stats:
        checks["linewidths"] = _test(not stats["negative_linewidths"])
    return checks


def assess(task, fields, native, params=None):
    """Interpret only documented native outcomes. Unknown states stay unassessed."""
    state = native.get("status")
    checks = {}
    if task == "single_point" and "energy" in fields:
        for key in ("energy", "forces", "stress", "virial"):
            if fields.get(key) is not None:
                a = np.asarray(fields[key], float)
                checks[key] = _test(
                    a.size and np.isfinite(a).all(), criterion="Finite values"
                )
    elif task == "relax" and "converged" in fields:
        checks = _relax(fields)
    elif task == "ferroelectricity" and "gamma_minima_thz" in native:
        for tag, frequency in native["gamma_minima_thz"].items():
            checks[f"gamma_{tag}"] = _test(
                native["gamma_stable"][tag], minimum_thz=frequency,
                criterion=f"Fixed-cell internal Gamma minimum {frequency:.6g} THz",
            )
        if fields.get("fe_mode") == "wall_migration":
            checks["wall_path"] = _test(
                native["wall_path_converged"],
                criterion="CI-NEB path convergence only",
            )
    elif task == "phonon" and "is_dynamically_stable" in fields:
        checks = _phonon(fields)
    elif task == "soec" and "is_stable" in fields:
        checks = _elastic(fields)
    elif task == "akmc" and "status" in fields:
        checks["termination"] = dict(
            status={
                "completed": "PASS", "time_limit": "PASS",
                "no_verified_event": "WARNING", "search_incomplete": "WARNING",
            }.get(state, "FAIL"),
            reason=state,
        )
        checks["catalog_completeness"] = _unknown(
            "Repeat counts do not bound the rate of undiscovered events."
        )
        checks["transport"] = dict(
            status="WARNING" if native["transport_status"] == "insufficient_sampling"
            else "NOT_CHECKED",
            reason=native["transport_status"],
        )
    elif task == "md":
        checks = _md(fields, params or {})
    elif task == "md.diffusion_diagnostics" and isinstance(fields.get("result"), dict):
        result = fields["result"]
        blocks = result.get("block_uncertainty") or {}
        checks["diffusion_window"] = dict(
            status={"identified": "PASS", "not_identified": "WARNING"}.get(
                state, "NOT_CHECKED"
            ),
            reasons=result.get("reasons", []),
            fit=result.get("fit"),
            block_status=blocks.get("status"),
            block_standard_error_cm2_s=blocks.get("standard_error_cm2_s"),
            block_frames=blocks.get("block_frames"),
            thresholds=result.get("thresholds"),
        )
        if blocks.get("status") == "ok":
            error = blocks.get("standard_error_cm2_s")
            if error is not None:
                checks["block_uncertainty"] = _test(
                    np.isfinite(error) and error >= 0,
                    criterion="Finite nonnegative block standard error",
                )
        else:
            checks["block_uncertainty"] = _unknown("Insufficient disjoint blocks.")
    elif task == "anharmonic":
        checks = _transport(fields)
    elif task == "qha":
        if state in ("within_sampled_volumes", "fit_needs_review"):
            checks["thermodynamics"] = _test(state == "within_sampled_volumes")
        checks["thermal_identities"] = _thermal_consistency(fields)
        for key in ("volume_window", "eos_sensitivity"):
            checks[key] = _sampling(fields.get(key, {}))
        t = fields.get("temperatures", [])
        if len(t) > 1:
            checks["endpoint_derivatives"] = dict(
                status="WARNING",
                reason="One-sided derivatives. Check the temperature spacing.",
                temperatures_k=[float(t[0]), float(t[-1])],
                zero_limit=bool(t[0] == 0),
            )
    elif task == "validation" and "reliability_screen" in fields:
        screen = fields["reliability_screen"]
        checks["model_screen"] = dict(
            status={
                "failed": "FAIL",
                "passed_on_supplied_labels": "PASS",
            }.get(screen["status"], "WARNING"),
            reason=screen["status"], failed=screen["failed"], missing=screen["missing"],
        )
    elif task == "convergence":
        checks["plateau"] = dict(
            status={
                "stable": "PASS",
                "plateau_lost": "FAIL",
                "inactive_parameter": "FAIL",
                "unresolved": "WARNING",
            }.get(state, "NOT_CHECKED"),
            reason=state,
        )
        for axis, check in fields.get("convergence_checks", {}).items():
            checks[axis] = _sampling(check)
        for axis in fields.get("unchecked_axes", []):
            checks[axis] = _unknown("Hold other parameters fixed and scan this axis.")
    elif state in (
        "converged",
        "balanced",
        "first_order",
        "bins_recorded",
        "fit_minimum_inside_samples",
        "validation_recorded",
    ):
        checks["native"] = _test(True, reason=state)
    elif state in (
        "unconverged",
        "budget_needs_review",
        "path_needs_review",
        "fit_needs_review",
        "loss_needs_review",
        "bins_needs_review",
    ):
        checks["native"] = _test(False, reason=state)
    from canvas.io.quality_evidence import evaluate

    checks.update(evaluate(task, fields, params))
    if "uncertainty_inputs" in fields:
        from canvas.validation.uncertainty import propagate

        try:
            record = propagate(**fields["uncertainty_inputs"])
        except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            checks["uncertainty"] = _test(False, reason=str(error))
        else:
            checks["uncertainty"] = dict(
                status="NOT_CHECKED", estimate=record,
                reason=record.get("reason", "Estimate only. No accuracy gate supplied."),
            )
    return checks or {"native": _unknown(native.get("scope", "No native criterion."))}


def summarize(checks):
    """Keep missing evidence visible even when all evaluated checks passed."""
    states = {item["status"] for item in checks.values()}
    if "FAIL" in states:
        return "FAIL"
    if "WARNING" in states or {"PASS", "NOT_CHECKED"} <= states:
        return "WARNING"
    return "PASS" if states == {"PASS"} else "NOT_CHECKED"


def report(task, fields, native, *, prepared=None, potential=None, params=None):
    """Compose independent scientific, input and model checks without changing results."""
    from canvas.io.quality_inputs import model_checks, provenance_model

    from canvas.io.review import RULESET, guidance

    inputs, provenance = prepared or ({}, {})
    result = assess(task, fields, native, params)
    model = model_checks(potential)
    provenance = dict(provenance, **provenance_model(potential))
    status = summarize(result)
    if any(row["status"] == "FAIL" for row in (*inputs.values(), *model.values())):
        status = "FAIL"
    elif status == "PASS" and any(
        row["status"] == "WARNING" for row in (*inputs.values(), *model.values())
    ):
        status = "WARNING"
    return dict(
        status=status,
        rule_version=RULESET,
        follow_up=guidance(dict(inputs=inputs, model=model, checks=result)),
        checks=result,
        inputs=inputs,
        model=model,
        provenance=provenance,
        scope="Recorded numerical criteria only. "
        "Model transferability and independent validation require separate evidence.",
    )


def format_report(quality):
    """Format the same decision stored in a receipt for the main calculation log."""
    lines = [
        "=" * 80,
        "SCIENTIFIC QUALITY ASSESSMENT".center(80),
        f"Recorded checks: {quality['status']}",
    ]
    for section in ("inputs", "model", "checks"):
        for key, item in quality[section].items():
            detail = item.get("reason") or item.get("criterion") or ""
            if "value" in item:
                detail = f"{item['value']} {item.get('unit','')}"
                if item.get("limit") is not None:
                    detail += f" (limit {item['limit']:.5g})"
            elif not detail:
                detail = " ".join(f"{k}={v}" for k, v in item.items() if k != "status")
            lines.append(f"{key:<26} {item['status']:<12} {detail}".rstrip())
    provenance = quality["provenance"]
    if "input_sha256" in provenance:
        lines.append("Input SHA-256: " + provenance["input_sha256"])
    for key, value in provenance.get("files", {}).items():
        if value.get("sha256"):
            lines.append(f"{key} SHA-256: {value['sha256']}")
    lines.extend([quality["scope"], "=" * 80])
    return "\n".join(lines)
