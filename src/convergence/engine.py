"""Budgeted parameter scans with conservative plateau selection."""

import json
import time
from math import prod
from pathlib import Path

import numpy as np
from scipy.stats import t

from canvas.convergence.schema import resolve_convergence_params


def assess_scan(
    values, samples, *, absolute_tolerance=0.0, relative_tolerance=0.01, stable_steps=2
):
    """Require a whole stable window, including uncertainty on independent means."""
    if len(values) != len(samples) or type(stable_steps) is not int or stable_steps < 1:
        raise ValueError("Check values, sample counts and stable_steps.")
    if any(
        not np.isfinite(v) or v < 0 for v in (absolute_tolerance, relative_tolerance)
    ):
        raise ValueError("Expected finite nonnegative tolerances.")
    rows = []
    best = None
    for x, observation in zip(values, samples):
        a = np.atleast_1d(np.asarray(observation, float))
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Scan observations must be finite scalar samples.")
        mean = float(a.mean())
        half = (
            float(t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
            if len(a) > 1
            else None
        )
        row = dict(
            setting=x,
            mean=mean,
            half_width_95=half,
            samples=a.tolist(),
            absolute_change=None,
            relative_change=None,
            stable=False,
        )
        if rows:
            previous = rows[-1]["mean"]
            scale = max(abs(mean), abs(previous))
            delta = abs(mean - previous)
            row.update(
                absolute_change=delta, relative_change=delta / scale if scale else 0.0
            )
        rows.append(row)
        if len(rows) > stable_steps:
            window = rows[best if best is not None else len(rows) - stable_steps - 1 :]
            span = max(r["mean"] + (r["half_width_95"] or 0.0) for r in window) - min(
                r["mean"] - (r["half_width_95"] or 0.0) for r in window
            )
            scale = max(abs(r["mean"]) for r in window)
            if span <= absolute_tolerance + relative_tolerance * scale:
                row["stable"] = True
                if best is None:
                    best = len(rows) - stable_steps - 1
    end = next((i for i, r in enumerate(rows) if r["stable"]), None)
    status = "unresolved"
    if end is not None:
        status = "stable" if all(r["stable"] for r in rows[end:]) else "plateau_lost"
    return dict(
        status=status,
        rows=rows,
        stable_start=best,
        recommended=values[best] if status == "stable" else None,
    )


def _scalar(result, field):
    """Read a public numeric result, optional dot indices and final reduction."""
    for flag in ("converged", "is_converged"):
        value = (
            result.get(flag, True)
            if isinstance(result, dict)
            else getattr(result, flag, True)
        )
        if not value:
            raise RuntimeError("Unconverged calculation cannot enter a scan.")
    if (
        isinstance(result, dict)
        and result.get("melting_status", "bracketed") != "bracketed"
    ):
        raise RuntimeError("Unresolved melting bracket cannot enter a scan.")
    if field in {"bands.min", "bands.max", "bands.mean", "bands.rms", "bands.std"}:
        if hasattr(result, "q_coords_frac") and hasattr(result, "bands"):
            # Only a fully blank q point and spectrum denote a path break.
            bands = np.asarray(result.bands)
            breaks = np.isnan(result.q_coords_frac).all(axis=1) & np.isnan(bands).all(
                axis=1
            )
            result = {"bands": bands[~breaks]}
    for key in field.split("."):
        if key.startswith("_"):
            raise ValueError("Only public numeric results are supported.")
        if key.isdecimal():
            result = result[int(key)]
        elif isinstance(result, dict):
            result = result[key]
        elif key in ("mean", "min", "max", "std", "rms"):
            array = np.asarray(result, dtype=float)
            result = (
                float(np.sqrt(np.mean(array**2)))
                if key == "rms"
                else getattr(array, key)()
            )
        else:
            result = getattr(result, key)
    if not np.isscalar(result) or isinstance(result, (str, bool, np.bool_)):
        raise ValueError(f"{field} must resolve to one numeric observable.")
    return float(result)


def run_convergence(structure, potential, params=None):
    """Run isolated calculations in the supplied order without changing their input."""
    from canvas.controller import CalculateController
    from canvas.convergence.checks import AXES, profile, screen
    from canvas.core.progress import CalculationCancelled, report_progress
    from canvas.io.checkpoint import atomic_dump_json
    from canvas.io.json_config import task_specs
    from canvas.io.values import parse_bool as _parse_bool

    from .presets import inactive_axes, trial_method

    p = resolve_convergence_params(params)
    prefix = Path(p["output_prefix"]).resolve()
    if p["compare_precision"]:
        from .precision import paired_scan

        return paired_scan(structure, potential, params, p, prefix)
    task = p["scan_task"]
    key = p["scan_parameter"]
    specs = {s.name: s for s in task_specs(task)}
    fixed = dict(p["fixed_parameters"])
    for name, value in fixed.items():
        if specs[name].is_path and value:
            fixed[name] = str(
                (
                    Path((params or {}).get("__config_directory__", ".")) / value
                ).resolve()
            )
    root = prefix.with_name(prefix.name + "_trials")
    root.mkdir(exist_ok=True, parents=True)
    from canvas.convergence.plan import (
        code_digest,
        expanded,
        joint_window,
        midpoint,
        observe,
        settings_for,
    )

    digest = code_digest() if p["reuse_trials"] else None
    guarded = bool(set(AXES.get(task, ())) & {key, *p["scan_axes"]})
    if guarded and digest:
        # A scalar cache from a different scan can have identical trial options.
        digest += ":scientific-profile"
    profiles = []
    settings = []
    observations = []
    elapsed = []
    heat_reports = []
    uncertainties = []
    actual = []
    trials = []
    inactive = set()
    joint = bool(p["scan_axes"])
    total = len(p["scan_values"]) * prod(map(len, p["scan_axes"].values()))
    if min(total, p["scan_budget"] or total) > 100000:
        raise ValueError("Set scan_budget to at most 100000 combinations.")

    def trial(setting, i, position):
        start = time.monotonic()
        concrete = {k: expanded(k, v, structure.pbc) for k, v in setting.items()}
        trial_cell = structure
        if "cell_repeat" in concrete:
            from canvas.core.builder import StructureBuilder

            trial_cell = StructureBuilder.make_supercell(
                structure, concrete["cell_repeat"]
            )[0]
        measurements = []
        runs = []
        half_width = [0.0]
        heat = task == "md" and p["observable"] == "thermal_conductivity.plateau_w_m_k"
        pooled = []
        for j in range(p["scan_replicas"]):
            folder = root / f"{i + 1:03d}_{j + 1:03d}"
            folder.mkdir(exist_ok=True)
            options = {**fixed, **concrete}
            options.pop("cell_repeat", None)
            if task == "md" and p["scan_replicas"] > 1:
                options["random_seed"] = (
                    fixed.get("random_seed", 617) + i * p["scan_replicas"] + j
                )
            options.update(
                output_prefix=str(folder / "trial"),
                auto_plot=False,
                checkpoint_file=str(folder / "checkpoint.json"),
                resume_calc=False,
            )
            if task == "coexistence":
                options["output_directory"] = str(folder)
            if task in ("relax", "soec", "toec", "eos", "phonon", "qha"):
                options.update(
                    output_structure=str(folder / "relaxed.vasp"),
                    output_trajectory=str(folder / "trajectory.extxyz"),
                )

            reused = True

            def compute():
                nonlocal reused
                reused = False
                (folder / "settings.json").write_text(json.dumps(options, indent=2))
                result = CalculateController(trial_cell.copy(), potential, options).run(
                    task
                )
                if task == "coexistence" and p["observable"] == "melting_temperature_k":
                    if result.get("melting_status") == "bracketed":
                        if result.get("target_reached") is False:
                            raise RuntimeError(
                                "Melting bracket exceeds requested width."
                            )
                        center = result["melting_temperature_k"]
                        bounds = (
                            result["bracket_k"]
                            + result["melting_temperature_bootstrap_95_k"]
                        )
                        half_width[0] = max(abs(x - center) for x in bounds)
                if task == "soec" and hasattr(result, "sampling_statistics"):
                    sampling = result.sampling_statistics
                    if (
                        sampling["status"] != "candidate"
                        or not sampling["positive_definite"]
                    ):
                        raise RuntimeError(
                            "Thermal stiffness unresolved. Inspect *_sampling.json."
                        )
                    parts = p["observable"].split(".")
                    if (
                        len(parts) == 3
                        and parts[0] == "stiffness_matrix"
                        and all(x.isdecimal() for x in parts[1:])
                    ):
                        half_width[0] = sampling["half_width_95_gpa"][int(parts[1])][
                            int(parts[2])
                        ]
                if task == "anharmonic" and p["observable"].startswith("kappa_tensors"):
                    stats = result.symmetry_statistics
                    if (
                        not stats.get("tensor_consistent", False)
                        or stats["minimum_frequency_thz"] < -0.05
                        or stats["negative_linewidths"]
                    ):
                        raise RuntimeError(
                            "Invalid modal conductivity or unstable spectrum."
                        )
                if heat:
                    data = result.thermal_conductivity
                    if data is None:
                        raise ValueError("Enable calculate_thermal_conductivity.")
                    pooled.append(data)
                    if data["plateau_w_m_k"] is None:
                        return np.nan
                value = _scalar(result, p["observable"])
                data = profile(task, result, options) if guarded else {}
                data["executed_method"] = trial_method(task, result, options, potential)
                return value, data

            observation = observe(
                folder, task, trial_cell, potential, options, p["observable"],
                digest, compute,
            )
            # An unresolved thermal plateau can return NaN without metadata.
            if isinstance(observation, tuple):
                observation, data = observation
                method = data["executed_method"]
                inactive.update(inactive_axes(task, concrete, p["observable"], method))
                if guarded:
                    profiles.insert(position, data)
            else:
                method = None
            runs.append(dict(
                derivative_method=method,
                random_seed=options.get("random_seed"),
                reused=reused,
                settings_file=str(folder / "settings.json"),
            ))
            measurements.append(observation)
        if heat:
            from canvas.md.thermal import pool_heat

            summary = pool_heat(pooled)
            heat_reports.insert(position, summary)
            from canvas.io.checkpoint import atomic_dump_json

            atomic_dump_json(
                dict(setting=setting, **summary),
                folder.parent / f"{i + 1:03d}_heat.json",
            )
            if summary["plateau_w_m_k"] is None:
                raise RuntimeError(
                    "Unresolved heat plateau. Extend independent trajectories."
                )
        settings.insert(position, setting if joint else setting[key])
        actual.insert(position, concrete)
        trials.insert(position, dict(parameters=concrete, replicas=runs))
        uncertainties.insert(position, half_width[0])
        observations.insert(position, measurements)
        elapsed.insert(position, time.monotonic() - start)

    scan_file = Path(f"{prefix}_convergence.json")
    started = time.monotonic()
    stop_reason = "scan_complete"

    def expired():
        return p["max_walltime_s"] and time.monotonic() - started >= p["max_walltime_s"]

    def observation_report(offset=0):
        return assess_scan(
            settings[offset:], observations[offset:],
            absolute_tolerance=p["absolute_tolerance"],
            relative_tolerance=p["relative_tolerance"],
            stable_steps=p["stable_steps"],
        )

    def check_window(report):
        if not guarded:
            return
        axes = {key: p["scan_values"], **p["scan_axes"]} if joint else {key: settings}
        points = settings if joint else [{key: x} for x in settings]
        start = report["stable_start"] if report["status"] == "stable" else None
        report["scalar_status"] = report["status"]
        if task in ("anharmonic", "phonon"):
            report["unchecked_axes"] = [
                name for name in AXES[task] if name not in axes
                and (name != "triplet_cutoff" or fixed.get(name) is not None)
                and (
                    name != "smearing_width"
                    or fixed.get("integration_method", "gaussian") == "gaussian"
                )
            ]
        while True:
            checks = screen(task, points, profiles, axes, start, p["stable_steps"])
            report["convergence_checks"] = checks
            issues = [c for c in checks.values() if c["status"] != "within_tolerance"]
            if start is None:
                return
            if not issues:
                report.update(stable_start=start, recommended=settings[start])
                if not joint:
                    for row in report["rows"][:start + p["stable_steps"]]:
                        row["stable"] = False
                return
            if joint:
                break
            # A sensitive coarse comparison need not invalidate a finer plateau.
            start = issues[0]["rows"][0] + 1
            if len(settings) - start <= p["stable_steps"]:
                break
            suffix = observation_report(start)
            if suffix["status"] != "stable":
                break
            start += suffix["stable_start"]
        for row in report["rows"]:
            row["stable"] = False
        report.update(status="unresolved", recommended=None, stable_start=None)

    def save_partial():
        partial = observation_report()
        atomic_dump_json(dict(
            partial, status="cancelled", recommended=None, stable_start=None,
            task=task, parameter=key, observable=p["observable"],
            unit=p["observable_unit"], stop_reason="cancelled",
            elapsed_s=elapsed, evaluated_settings=len(settings), planned_settings=total,
            trials=trials,
        ), scan_file)
        return {"scan_state": str(scan_file)}

    def boundary():
        report_progress(
            "convergence_settings", completed_settings=len(settings),
            planned_settings=total, scan_state=str(scan_file), on_cancel=save_partial,
        )

    def run_trial(setting, number, position):
        try:
            trial(setting, number, position)
        except CalculationCancelled:
            save_partial()
            raise

    for i, setting in enumerate(settings_for(p, structure.pbc)):
        boundary()
        if expired():
            stop_reason = "walltime_budget"
            break
        run_trial(setting, i, i)
        if inactive:
            stop_reason = "inactive_parameter"
            break
        if p["stop_when_stable"]:
            current = observation_report()
            if current["status"] == "stable":
                check_window(current)
                if current["status"] == "stable":
                    stop_reason = "target_reached"
                    break

    for step in range(p["refine_steps"] + 1):
        report = observation_report()
        if any(uncertainties):
            for row, h in zip(report["rows"], uncertainties):
                row["half_width_95"] = h
            if not joint:
                status, index = joint_window(p, report["rows"], len(settings) >= total)
                report.update(
                    status=status,
                    stable_start=index,
                    recommended=None if index is None else settings[index],
                )
        if step == p["refine_steps"] or stop_reason != "scan_complete":
            break
        new = midpoint(p, report["rows"], specs[key].type is int)
        if not new:
            break
        if p["scan_budget"] and len(settings) >= p["scan_budget"]:
            stop_reason = "setting_budget"
            break
        boundary()
        if expired():
            stop_reason = "walltime_budget"
            break
        _, position, value = new
        run_trial({key: value}, len(settings), position)
    truncated = len(settings) < total
    if truncated and stop_reason == "scan_complete":
        stop_reason = "setting_budget"
    if joint:
        status, index = joint_window(p, report["rows"], not truncated)
        report.update(
            status=status,
            stable_start=index,
            recommended=None if index is None else settings[index],
        )
        for row in report["rows"]:
            row["absolute_change"] = row["relative_change"] = None
    report.update(
        task=task,
        parameter=key,
        trials=trials,
        fixed_parameters=fixed,
        planned_axes={key: p["scan_values"], **p["scan_axes"]},
        criterion=dict(
            absolute_tolerance=p["absolute_tolerance"],
            relative_tolerance=p["relative_tolerance"],
            stable_steps=p["stable_steps"],
        ),
        observable=p["observable"],
        unit=p["observable_unit"],
        truncated=truncated,
        elapsed_s=elapsed,
        stop_reason=stop_reason,
        planned_settings=total,
        evaluated_settings=len(settings),
        setting_budget=p["scan_budget"],
        walltime_budget_s=p["max_walltime_s"],
    )
    if heat_reports:
        report["heat_replicas"] = heat_reports
    if stop_reason in {"walltime_budget", "setting_budget"}:
        report.update(status="budget_exhausted", recommended=None, stable_start=None)
    if inactive:
        report.update(
            status="inactive_parameter", inactive_axes=sorted(inactive),
            recommended=None, stable_start=None,
        )
        for row in report["rows"]:
            row["stable"] = False
    else:
        check_window(report)
    from canvas.convergence.advice import joint_support, next_step

    if joint:
        report["joint_support"] = joint_support(
            settings, {key: p["scan_values"], **p["scan_axes"]}, report["rows"]
        )
    report["next_step"] = next_step(report)
    for axis, check in report.get("convergence_checks", {}).items():
        print(f"{axis}: {check['status']}. {check['message']}")
    if report.get("unchecked_axes"):
        print("Not checked in this scan: " + ", ".join(report["unchecked_axes"]))
    if p["export_settings"] and report["recommended"] is None:
        report["settings_file"] = None
    if report["recommended"] is not None:
        selected = {**fixed, **actual[report["stable_start"]]}
        report["recommended_parameters"] = selected
        if p["export_settings"]:
            target = Path(f"{prefix}_recommended.in")
            lines = [f"[{task}]"] + [
                f"{k} = {json.dumps(v)}" for k, v in selected.items()
            ]
            if target.exists() and not target.read_text().startswith(
                "# CANVAS recommended"
            ):
                raise FileExistsError(
                    f"Choose another output_prefix to preserve {target}"
                )
            lines.insert(0, "# CANVAS recommended task section")
            target.write_text("\n".join(lines) + "\n")
            report["settings_file"] = str(target)
    atomic_dump_json(report, scan_file)
    if _parse_bool((params or {}).get("auto_plot", True), "auto_plot"):
        import matplotlib.pyplot as plt
        from canvas.io.plot_runtime import save_plot

        fig, ax = plt.subplots(layout="constrained")
        rows = report["rows"]
        ax.errorbar(
            range(len(rows)),
            [r["mean"] for r in rows],
            yerr=[r["half_width_95"] or 0 for r in rows],
            marker="o",
        )
        ax.set_xticks(range(len(rows)), list(map(str, settings)), rotation=30)
        ax.set(
            xlabel=key,
            ylabel=f"{p['observable']} ({p['observable_unit']})",
            title=report["status"],
        )
        save_plot(fig, f"{prefix}_convergence.pdf")
        plt.close(fig)
    print(
        f"Convergence {report['status']}, recommended {key} = {report['recommended']}"
    )
    return report
