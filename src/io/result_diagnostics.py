"""Project native scientific status and numerical evidence into result receipts."""

import numpy as np


def diagnostic(task, fields):
    """Preserve native outcomes and add the common evidence summary."""
    return _assessed(task, fields)


def _assessed(task, fields, **context):
    from canvas.io.quality import report

    native = _native(task, fields)
    native["quality"] = report(task, fields, native, **context)
    return native


def _native(task, fields):
    """Use recorded result fields and preserve the scope of the native checks."""
    if task == "akmc" and "status" in fields:
        return {
            "status": fields["status"],
            "scope": "Committed jumps only. Repeated hits do not prove completeness.",
            "steps": fields["steps"],
            "time_s": fields["time_s"],
            "transport_status": fields["transport"]["status"],
            "source_fields": ["status", "steps", "time_s", "transport"],
        }
    if task == "ferroelectricity" and fields.get("stability"):
        from canvas.ferroelectricity.wall_stability import diagnostic as wall_check

        return wall_check(fields)
    if task == "dimer" and "searches" in fields:
        rows = fields["searches"]
        verified = [row for row in rows if row.get("status") == "first_order"]
        result = {
            "status": "converged" if verified else "unconverged",
            "scope": "At least one verified first-order saddle in the mobile subspace",
            "search_count": len(rows),
            "first_order_count": len(verified),
            "source_fields": ["searches"],
        }
        if verified:
            result["first_saddle"] = {
                key: _finite(verified[0].get(key))
                for key in ("energy_eV", "force_eV_A", "curvature_eV_A2")
            }
        return result
    if task == "diffusion" and ("sites" in fields or "events" in fields):
        result = {
            "status": "events_recorded" if fields.get("events") else "catalogue_only",
            "scope": "Sampling record only. Check independent replicas and lag windows.",
            "event_count": len(fields.get("events", [])),
            "source_fields": ["events"] if "events" in fields else ["sites"],
        }
        if "transport" in fields:
            transport = fields["transport"]
            tensor = np.asarray(transport["tracer_m2_s"], dtype=float)
            if tensor.shape == (3, 3) and np.isfinite(tensor).all():
                result.update(status="window_fit_only", tracer_m2_s=tensor.tolist(),
                              lags_s=transport["lags_s"])
            else:
                result["status"] = "needs_review"
            result["source_fields"].append("transport")
        return result
    if task == "relax" and "converged" in fields:
        params = fields.get("params", {})
        return {
            "status": "converged" if fields["converged"] else "unconverged",
            "reason": fields.get("termination_reason"),
            "final_fmax": _finite(fields.get("final_fmax")),
            "final_cell_residual": _finite(fields.get("final_cell_residual")),
            "cell_residual_unit": fields.get("cell_residual_unit"),
            "criteria": {name: params[name] for name in (
                "force_tol", "stress_tol", "axial_force_tol", "in_plane_stress_tol",
            ) if name in params},
            "source_fields": ["converged", "final_fmax", "final_cell_residual"],
        }
    if task == "coexistence" and "melting_status" in fields:
        return {"status": fields["melting_status"],
                "accepted_replicas": fields.get("accepted_replicas"),
                "rejected_replicas": fields.get("rejected_replicas"), "bracket_k": fields.get("bracket_k"),
                "source_fields": ["melting_status", "melting_temperature_k",
                                  "accepted_replicas", "rejected_replicas"]}
    if task == "eos" and all(k in fields for k in ("raw_volumes", "v0_ang3", "b0_gpa")):
        volumes = np.asarray(fields["raw_volumes"])
        v0 = fields["v0_ang3"]
        interior = bool(volumes.size and volumes.min() < v0 < volumes.max())
        positive = bool(np.isfinite(fields["b0_gpa"]) and fields["b0_gpa"] > 0)
        return {
            "status": ("fit_minimum_inside_samples" if interior and positive
                       else "fit_needs_review"),
            "minimum_inside_sampled_volumes": interior,
            "positive_bulk_modulus": positive,
            "fit_rmse_ev": _finite(fields.get("rmse_ev")),
            "scope": "fitted minimum and sampled volume interval",
            "source_fields": ["raw_volumes", "v0_ang3", "b0_gpa", "rmse_ev"],
        }
    if task == "qha" and all(key in fields for key in ("raw_volumes", "v0_t", "cp", "cv")):
        report = _qha(fields)
        report["volume_window"] = fields.get("volume_window") or {
            "status": "insufficient_data", "message": "No inner fit recorded.",
        }
        if fields.get("volume_window"):
            report["source_fields"].append("volume_window")
            if report["volume_window"]["status"] != "within_tolerance":
                report["next_checks"] = [
                    "Inspect the inner fit and vary the sampled volume window."
                ]
        return report
    if task == "anharmonic":
        return {
            "status": "not_assessed",
            "scope": "A single calculation cannot establish mesh or IFC3 convergence.",
            "next_checks": [
                "Scan qpoint_mesh with fixed force constants and broadening.",
                "Vary pair_cutoff and any triplet_cutoff separately at fixed mesh.",
            ],
        }
    if task == "soec" and "is_stable" in fields:
        eig = np.abs(np.asarray(fields.get("eigenvalues", []), dtype=float))
        ratio = (float(eig.max() / eig.min()) if eig.size and np.isfinite(eig).all()
                 and eig.min() > 0 else None)
        return {
            "absolute_eigenvalue_ratio": _finite(ratio),
            "status": "mechanically_stable" if fields["is_stable"] else "mechanically_unstable",
            "scope": "native elastic stability criterion",
            "source_fields": ["is_stable", "eigenvalues"],
        }
    if task == "neb" and "reaction_coordinates" in fields:
        path = np.asarray(fields["reaction_coordinates"], dtype=float)
        valid = (path.ndim == 1 and path.size >= 3 and np.isfinite(path).all()
                 and (np.diff(path) > 0).all())
        result = {"path_increasing": bool(valid),
                  "native_converged": bool(fields.get("is_converged")),
                  "source_fields": ["reaction_coordinates", "is_converged"],
                  "scope": "image spacing and native stopping criterion"}
        if not valid:
            result.update(status="path_needs_review",
                          next_checks=["Inspect repeated or unordered images."])
        elif "is_converged" in fields:
            result["status"] = "converged" if fields["is_converged"] else "unconverged"
        else:
            result["status"] = "not_assessed"
        return result
    if task == "crystor" and "statistics" in fields and "structures" in fields:
        stats = fields["statistics"]
        count = len(fields["structures"])
        unresolved = len(stats.get("unresolved_mapping_pairs", ()))
        return {
            "status": ("insufficient_data" if not count else
                       "mapping_needs_review" if unresolved else "candidates_recorded"),
            "retained": count, "failed_quenches": stats.get("failed"),
            "unresolved_pairs": unresolved, "generated": stats.get("raw_generated"),
            "scope": "candidate accounting only, no ground-state guarantee",
            "source_fields": ["structures", "statistics"],
        }
    if task == "train" and "valid_loss" in fields:
        losses = np.asarray(fields["valid_loss"], dtype=float)
        finite = np.isfinite(losses)
        valid = losses.ndim == 1 and losses.size and finite.all()
        return {
            "status": "validation_recorded" if valid else "loss_needs_review",
            "nonfinite_indices": np.flatnonzero(~finite).tolist(),
            "last_minus_best": _finite(losses[-1] - losses.min()) if valid else None,
            "scope": "validation history only",
            "source_fields": ["valid_loss"],
            "next_checks": ["Check split independence and held-out force errors."],
        }
    if task == "active_learning.campaign" and fields.get("label_ledger"):
        ledger = fields["label_ledger"]
        used, reserved, available, limit = (
            ledger[k] for k in ("committed", "reserved", "available", "limit")
        )
        if limit is None:
            return {"status": "not_assessed", "scope": "no finite label limit"}
        valid = min(used, reserved, available) >= 0 and used + reserved + available == limit
        return {"status": "balanced" if valid else "budget_needs_review",
                "source_fields": ["label_ledger"],
                "scope": "label accounting only, no model quality assessment"}
    if task == "md.diffusion_diagnostics" and isinstance(fields.get("result"), dict):
        report = fields["result"]
        return {"status": report.get("status", "not_assessed"),
                "reasons": report.get("reasons", []),
                "scope": "native diffusion regime test", "source_fields": ["result"]}
    if task == "md.msd_fit" and isinstance(fields.get("result"), dict):
        fit = fields["result"]
        values = np.asarray(fit.get("diffusion_cm2_s", []), dtype=float)
        valid = values.size and np.isfinite(values).all() and (values >= 0).all()
        return {"status": "fit_recorded" if valid else "fit_needs_review",
                "negative_indices": np.flatnonzero(values < 0).tolist(),
                "scope": "signed diffusivities, no plateau certification",
                "next_checks": ["Run diffusion_diagnostics and compare fit windows."]}
    if task == "md.rdf" and isinstance(fields.get("result"), (list, tuple)):
        pairs = fields["result"]
        if len(pairs) == 2:
            r, g = (np.asarray(a, dtype=float) for a in pairs)
            valid = (r.ndim == 1 and r.size >= 2 and r.shape == g.shape
                     and np.isfinite(r).all() and (np.diff(r) > 0).all()
                     and np.isfinite(g).all() and (g >= 0).all())
            return {"status": "bins_recorded" if valid else "bins_needs_review",
                    "scope": "finite increasing radii and nonnegative RDF only",
                    "next_checks": ["Verify shell normalization and cutoff against the cell."]}
    for flag in ("converged", "is_converged"):
        if isinstance(fields.get(flag), (bool, np.bool_)):
            return {
                "status": "converged" if fields[flag] else "unconverged",
                "scope": "native stopping criterion",
                "source_fields": [flag],
            }
    if task == "md" and "time_points_fs" in fields:
        time = np.asarray(fields["time_points_fs"], dtype=float)
        energy = np.asarray(fields["conserved_quantities"], dtype=float)
        valid = (time.ndim == 1 and time.size >= 2 and time.shape == energy.shape and
                 np.isfinite(time).all() and np.isfinite(energy).all() and
                 (np.diff(time) > 0).all())
        elapsed = time - time[0] if valid else None
        centered = elapsed - elapsed.mean() if valid else None
        slope = (np.dot(centered, energy - energy[0]) / np.dot(centered, centered)
                 if valid else None)
        return {
            "status": "sampling_recorded" if valid else "insufficient_data",
            "samples": int(time.size),
            "conserved_quantity_change_ev": _finite(energy[-1] - energy[0]) if valid else None,
            "conserved_quantity_slope_ev_ps": _finite(1000 * slope) if valid else None,
            "conserved_quantity_range_ev": _finite(np.ptp(energy)) if valid else None,
            "scope": "recorded conserved quantity, descriptive linear fit without a tolerance",
            "source_fields": ["ensemble", "time_points_fs", "conserved_quantities"],
        }
    if task == "validation" and "reliability_screen" in fields:
        screen = fields["reliability_screen"]
        return dict(
            status=screen["status"], scope=screen["scope"],
            source_fields=["reliability_screen"],
        )
    if task == "convergence" and "status" in fields:
        return {
            "status": fields["status"],
            "scope": "observed parameter window and requested tolerances",
            "convergence_checks": fields.get("convergence_checks", {}),
            "next_step": fields.get("next_step"),
            "joint_support": fields.get("joint_support"),
            "unchecked_axes": fields.get("unchecked_axes", []),
            "observable": fields.get("observable"), "unit": fields.get("unit"),
            "stop_reason": fields.get("stop_reason"),
            "latest_observation": fields["rows"][-1]["mean"] if fields.get("rows") else None,
            "source_fields": ["status", "observable", "recommended", "rows"],
        }
    if task == "phonon" and "is_dynamically_stable" in fields:
        return _phonon(fields)
    return {"status": "not_assessed", "scope": "no applicable native criterion recorded"}


def _qha(fields):
    """Check volume support and thermodynamic consistency independently."""
    samples, volumes, cp, cv = (
        np.asarray(fields[name], dtype=float)
        for name in ("raw_volumes", "v0_t", "cp", "cv")
    )
    sources = ["raw_volumes", "v0_t", "cp", "cv"]
    if (not samples.size or not volumes.size or samples.ndim != 1
            or volumes.ndim != 1 or volumes.shape != cp.shape
            or cp.shape != cv.shape or not np.isfinite(samples).all()
            or samples.min() == samples.max()):
        return {"status": "insufficient_data", "source_fields": sources}
    invalid = (~np.isfinite(volumes) | (volumes <= samples.min())
               | (volumes >= samples.max()))
    delta = cp - cv
    finite = np.isfinite(delta)
    # Limit the round-off allowance to the scale of the two subtracted values.
    allowance = 8 * np.finfo(float).eps * np.maximum(np.abs(cp), np.abs(cv))
    negative = finite & (delta < -allowance)
    temperatures = np.asarray(fields.get("temperatures", []))
    return {
        "status": ("fit_needs_review" if invalid.any() or negative.any()
                   or not finite.all() else "within_sampled_volumes"),
        "boundary_or_outside_indices": np.flatnonzero(invalid).tolist(),
        "negative_cp_minus_cv_indices": np.flatnonzero(negative).tolist(),
        "nonfinite_cp_minus_cv_indices": np.flatnonzero(~finite).tolist(),
        "negative_cp_minus_cv_temperatures_k": (
            temperatures[negative].tolist() if temperatures.shape == delta.shape
            and np.isfinite(temperatures).all() else None
        ),
        "minimum_cp_minus_cv_j_mol_cell_k": _finite(delta[finite].min()) if finite.any() else None,
        "scope": "sampled volume window and heat-capacity difference",
        "source_fields": sources,
    }


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _phonon(fields):
    """Locate the lowest sampled frequency with the native sign and tolerance."""
    from canvas.phonon.dos import PhononDosIntegrator

    bands = np.asarray(fields.get("bands", []), float)
    points = np.asarray(fields.get("q_coords_frac", []), float)
    path_available = (bands.ndim == 2 and points.shape == (len(bands), 3)
                      and np.isfinite(bands).any())
    dos = fields.get("dos_omega")
    has_dos = dos is not None and bool(np.asarray(dos).size)
    result = {
        "status": ("stable_on_sampled_points" if fields["is_dynamically_stable"]
                   else "unstable_on_sampled_points"),
        "scope": "sampled path and DOS mesh" if has_dos else "sampled path only",
        "supercell_convergence": "not_assessed",
        "frequency_unit": "THz",
        "source_fields": ["is_dynamically_stable", "bands", "q_coords_frac"],
        "path_minimum": None,
        "next_checks": ["Verify reference forces and relevant stresses.",
                        "Compare supercell and displacement changes at matched modes."],
    }
    if path_available:
        valid_q = np.isfinite(fields["q_coords_frac"]).all(axis=1)
        mask = np.isfinite(bands) & valid_q[:, None]
        result["sampled_path_points"] = int(np.any(mask, axis=1).sum())
        result["sampled_negative_modes"] = int((mask & (bands < -1e-4)).sum())
        if not mask.any():
            return result
        point, mode = np.unravel_index(
            np.argmin(np.where(mask, bands, np.inf)), bands.shape,
        )
        q = points[point]
        result["path_minimum"] = {
            "frequency": float(bands[point, mode]), "q_index": int(point),
            "mode_index": int(mode), "q_fractional": q.tolist(),
            "imaginary_tolerance": (
                PhononDosIntegrator._IMAGINARY_TOL_THZ if has_dos else 1e-4
            ),
        }
    return result


def compare_phonon_spectra(q_a, bands_a, q_b, bands_b, *, tolerance_thz,
                          q_tolerance=1e-7, imaginary_tolerance_thz=1e-4):
    """Compare signed spectra on a matched path in one fractional convention.

    Return differences between ordered frequencies at common q points.
    Mode polarizations and branch connectivity are outside this comparison.
    """
    for array in (q_a, q_b):
        if np.ndim(array) != 2 or np.shape(array)[1] != 3:
            raise ValueError("Each q path must be an array of fractional triples.")
    for limit in (tolerance_thz, q_tolerance, imaginary_tolerance_thz):
        if isinstance(limit, bool) or not np.isfinite(limit) or limit < 0:
            raise ValueError("Tolerances must be finite and nonnegative.")
    q_a, q_b, bands_a, bands_b = map(np.asarray, (q_a, q_b, bands_a, bands_b))
    if (bands_a.ndim != 2 or bands_b.ndim != 2 or
            bands_a.shape[1] != bands_b.shape[1] or not bands_a.shape[1] or
            len(q_a) != len(bands_a) or len(q_b) != len(bands_b)):
        raise ValueError("Each q point needs the same number of recorded frequencies.")

    def valid(q, bands):
        breaks = np.isnan(q).all(axis=1) & np.isnan(bands).all(axis=1)
        q, bands = q[~breaks], bands[~breaks]
        if not np.isfinite(q).all() or not np.isfinite(bands).all():
            raise ValueError("Nonfinite frequencies or wave vectors outside a path break.")
        return q, np.sort(bands, axis=1), np.flatnonzero(~breaks)

    q_a, bands_a, rows_a = valid(q_a, bands_a)
    q_b, bands_b, rows_b = valid(q_b, bands_b)
    if len(q_a) == 0 or q_a.shape != q_b.shape:
        raise ValueError("Supply both spectra on the same nonempty sampled path.")
    delta_q = q_a - q_b
    if np.max(np.abs(delta_q - np.rint(delta_q))) > q_tolerance:
        raise ValueError("The fractional q paths differ in order or sampling.")
    difference = np.abs(bands_b - bands_a)
    maximum = float(difference.max())
    min_a, min_b = np.min(bands_a, axis=1), np.min(bands_b, axis=1)
    transitions = np.flatnonzero(
        (bands_a < -imaginary_tolerance_thz).sum(axis=1) !=
        (bands_b < -imaginary_tolerance_thz).sum(axis=1)
    )
    return {
        "status": ("within_tolerance" if maximum <= tolerance_thz and not transitions.size
                   else "sensitive_on_sampled_path"),
        "compared_q_points": len(q_a), "modes_per_q": bands_a.shape[1],
        "tolerance_thz": tolerance_thz, "maximum_difference_thz": maximum,
        "minimum_a_thz": float(min_a.min()), "minimum_b_thz": float(min_b.min()),
        "changed_instability_q_indices": transitions.tolist(),
        "path_segments_match": bool(np.array_equal(np.diff(rows_a), np.diff(rows_b))),
        "changed_instability_points": [
            {"comparison_index": int(i), "row_a": int(rows_a[i]),
             "row_b": int(rows_b[i]), "q_fractional_a": q_a[i].tolist(),
             "q_fractional_b": q_b[i].tolist()} for i in transitions
        ],
        "scope": "signed frequency sets at matched q points",
    }
