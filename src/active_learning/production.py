"""Bounded risk-triggered retraining with explicit changes of potential."""

from pathlib import Path

import numpy as np

from canvas.core.structure import read_extxyz
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.io.risk import SCREENED_SCANS
from canvas.validation.monitor import RiskPause, screened_state
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee
from .engine import _load_model

# External input/output paths and the potential are owned by the coordinator.
_ALLOWED = {
    "md": "ensemble_type total_steps temperature_k timestep_fs random_seed fix_com "
    "cell_mode target_pressure target_pressure_2d target_force_1d exact_initial_temperature "
    "taut_fs taup_fs friction_per_fs trajectory_interval checkpoint_interval",
    "relax": "optimizer_type relax_mode relax_steps force_tol stress_tol relax_axes "
    "target_pressure max_step traj_interval",
    "neb": "num_images n_images max_iters force_tol interp_method spring_constant "
    "climb_image optimizer_type max_step target_pressure",
}
_RISK = {
    "risk_reference",
    "risk_force_ev_a",
    "risk_energy_ev_atom",
    "risk_stress_ev_a3",
    "risk_cutoff_a",
    "risk_distance",
    "risk_min_distance_a",
    "risk_mahalanobis",
    "risk_features",
    "risk_site_labels",
    "risk_site_groups",
    "risk_coverage",
}


def _controls(spec, base):
    if not isinstance(spec, dict) or spec.get("task") not in (*_ALLOWED, "ssneb", *SCREENED_SCANS):
        raise ValueError("Choose MD, Relax, NEB, SSNEB or a monitored scan")
    task = spec["task"]
    band = task in ("neb", "ssneb")
    if set(spec) - {"calibration", "min_labels", "cost_budget", "package"} != (
        {"task", "initial", "params"} | ({"final"} if band else set())
    ):
        raise ValueError(
            "Supply production initial, params and a final endpoint for bands"
        )
    if type(spec.get("package",False)) is not bool:
        raise ValueError("production.package must be boolean")
    params = spec["params"]
    if task in SCREENED_SCANS:
        from canvas.io.json_config import task_specs

        allowed = _RISK | {
            s.name for s in task_specs(task) if not s.is_path
            and not s.name.startswith(("risk_", "output", "checkpoint", "resume"))
            and not s.name.endswith(("_file", "_path", "_dir"))
        }
    else:
        allowed = set(_ALLOWED["neb" if band else task].split()) | _RISK
        if task == "md":
            allowed.update(("risk_temperature_max_k", "risk_pressure_abs_gpa"))
    if not isinstance(params, dict) or params.keys() - allowed:
        raise ValueError("Unexpected production parameter or managed output path")
    if task == "md" and (
        type(params.get("total_steps")) is not int or params["total_steps"] < 1
    ):
        raise ValueError("Specify positive production total_steps")
    files = {}
    for key in ("initial", "final", "risk_reference", "risk_site_labels",
                "risk_site_groups"):
        value = params.get(key) if key.startswith("risk_") else spec.get(key)
        if value is None and key.startswith("risk_"):
            continue
        if value is None and key == "final" and not band:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected ExtXYZ path for {key}")
        path = (base / value).resolve(strict=True)
        if not key.startswith("risk_") and sum(1 for _ in read_frames(path)) != 1:
            raise ValueError("Use single-frame production endpoints")
        files[key] = path
    return task, dict(params, **{k: str(v) for k, v in files.items()
                                  if k.startswith("risk_")}), files


def _engine(task, params, files, member, committee, folder, prior):
    from canvas.md.engine import MDEngine
    from canvas.neb.engine import NEBEngine
    from canvas.relax.engine import RelaxEngine

    p = dict(
        params,
        output_prefix=str(folder / "out"),
        auto_plot=False,
        checkpoint_file=str(folder / "checkpoint.json"),
        risk_committee=str(committee),
        risk_action="pause",
        risk_interval=1,
    )
    if "risk_reference" in files:
        p["risk_reference"] = str(files["risk_reference"])
    cell = read_extxyz(files["initial"])
    if task in ("md", "relax") and prior:
        cell.lattice = np.array(prior["cell"])
        cell.cartesian_coords = np.array(prior["positions"])
        if task == "md":
            cell.velocities = np.array(prior["velocities"])
            p["total_steps"] -= prior["progress"]
            if p["total_steps"] < 1:
                raise ValueError("Invalid remaining production step budget")
    if task == "md":
        return MDEngine(cell, member, p)
    if task == "relax":
        p["output_structure"] = str(folder / "relaxed.vasp")
        p["output_trajectory"] = str(folder / "trajectory.extxyz")
        return RelaxEngine(cell, member, p)
    p.update(variable_cell=task == "ssneb", final_structure=read_extxyz(files["final"]))
    engine = NEBEngine(cell, member, p)
    if prior:
        band = np.array(prior["band"])
        if task == "ssneb":
            # Restore the strain chart, never reuse old stresses or enthalpies.
            engine.band_coordinates = band
        else:
            # New endpoints must be evaluated before the fixed-band loop.
            engine._initialize_path()
            for image, coords in zip(engine.all_structures, band, strict=True):
                image.cartesian_coords = coords.copy()
            engine._fixed_coordinates = [row.copy() for row in band]
    return engine


def run_segment(task, params, files, committee, folder, prior=None):
    """A fresh numerical engine recomputes all model-dependent quantities."""
    report = read_accepted_committee(committee)
    member = None if task in SCREENED_SCANS else _load_model(
        report["models"][0]["model_path"],
        dataset_type=report["dataset_type"],
        device="cpu",
        dtype="float64",
    )
    if params.keys() & {"risk_distance", "risk_mahalanobis", "risk_site_labels"} and "risk_reference" not in files:
        data = Path(report["dataset_manifest"])
        verify = read_json(data)["files"]["train"]
        path = data.with_name("train.extxyz")
        if digest_file(path) != verify:
            raise ValueError("Training environments changed")
        files = dict(files, risk_reference=path)
    scan = task in SCREENED_SCANS
    if scan:
        # Every committee change invalidates the whole scan. Never merge
        # old and new energies, stresses or forces in one curve or IFC.
        from .scan import run_scan
    else:
        engine = _engine(task, params, files, member, committee, folder, prior)
    saved = dict(prior or {})

    def capture(cell, step, context):
        if task in ("neb", "ssneb"):
            # A band becomes safe only after all its images were screened.
            if context["image_index"] != len(engine.all_structures) - 1:
                return
            coords = (
                engine.band_coordinates
                if task == "ssneb"
                else np.array([s.cartesian_coords for s in engine.all_structures])
            )
            saved.update(band=coords.tolist(), step=step)
        else:
            saved.update(
                cell=cell.lattice.tolist(),
                positions=cell.cartesian_coords.tolist(),
                step=step,
            )
            if task == "md":
                saved.update(
                    velocities=engine.integrator.velocities.tolist(),
                    progress=(prior or {}).get("progress", 0) + step,
                )

    token = screened_state.set(capture)
    try:
        if scan:
            result = run_scan(task, params, files, committee, folder)
        else:
            result = engine.run()
    except RiskPause:
        risks = list((folder / "out_risk").glob("*.json"))
        if len(risks) != 1:
            raise ValueError("Missing or ambiguous risk snapshot")
        risk = risks[0]
        status = "paused"
    else:
        risk = None
        converged = getattr(result, "is_converged", getattr(result, "converged", None))
        if scan:
            converged = result["status"] == "completed"
        if task != "md" and converged is None:
            raise ValueError("Missing convergence result")
        status = "completed" if task == "md" or converged else "not_converged"
    finally:
        screened_state.reset(token)
    return dict(
        status=status,
        committee=str(committee),
        committee_sha256=digest_file(committee),
        directory=str(folder),
        safe=saved or None,
        driver_sha256=report["models"][0]["sha256"],
        risk=str(risk) if risk else None,
        risk_sha256=digest_file(risk) if risk else None,
    )


def run_production(config, output, base, check, allow_training):
    """Persist the handoff boundary before starting any external labeling.

    By default a trigger supplies one structure. Additional immutable
    risk_files share the same acquisition, deduplication and budget.
    Re-evaluate the restart state after every promotion, even at the budget limit.
    """
    from .campaign import _campaign_lock, _run_campaign
    from .risk import risk_frame, risk_paths
    from .labeling import verify_dataset
    from .training import regression_limits

    task, params, files = _controls(config["production"], base)
    control = {k: v for k, v in config.items() if k != "production"}
    if not all(isinstance(control[k], dict) for k in ("selection", "training")):
        raise ValueError("Production requires selection and training objects")
    if (
        set(control)
        - {
            "initial_committee",
            "max_rounds",
            "label_budget",
            "selection",
            "training",
            "force_error_threshold",
            "archive",
            "vasp",
            "risk_files",
            "max_rejections",
            "convergence",
        }
        or "trajectories" in control["selection"]
        or "archive" in control
        and "vasp" in control
    ):
        raise ValueError(
            "Production manages selection sources and accepts one labeling backend"
        )
    if any(
        type(control[k]) is not int or control[k] < 1
        for k in ("max_rounds", "label_budget")
    ):
        raise ValueError("Positive integer production budgets required")
    if "convergence" in control:
        from .stopping import validate_goals

        target = control["convergence"]
        if not isinstance(target, dict) or not target.get("goals"):
            raise ValueError("Production convergence requires explicit validation goals")
        validate_goals(target["goals"])
        if "planning" in target:
            from .planning import validate
            validate(target, control["selection"], "vasp" in control)
        if (set(target) - {"planning"} != {"rounds", "min_random_audits", "max_hit_rate", "goals"}
                or any(type(target[key]) is not int or target[key] < 1
                       for key in ("rounds", "min_random_audits"))
                or type(target["max_hit_rate"]) not in (int, float)
                or not 0 <= target["max_hit_rate"] <= 1
                or not control["selection"].get("random_audit_fraction")
                or control["training"].get("property_gate", {}).get("stop_on_pass")):
            raise ValueError("Use explicit consecutive goals and random audits without stop_on_pass")
    batch = control["selection"].get("budget")
    minimum = config["production"].get("min_labels", 1)
    cost_budget = config["production"].get("cost_budget")
    if control["selection"].get("property_acquisition") and not isinstance(
        control["selection"]["property_acquisition"], dict
    ):
        raise ValueError("Expected a property acquisition mapping")
    if "cost_budget" in config["production"] and (
        type(cost_budget) not in (int, float) or not 0 < cost_budget < np.inf
        or not control["selection"].get("property_acquisition")
    ):
        raise ValueError("Use positive cost_budget with property selection")
    retries = control.pop("max_rejections", 1)
    extra = risk_paths(control, base)
    if (any(type(v) is not int or v < 1 for v in (batch, minimum, retries))
            or minimum > min(batch, control["label_budget"])
            or batch > len(extra) + 1):
        raise ValueError("Invalid production batch, min_labels or rejection limit")
    for path in extra:
        risk_frame(path)
    committee = (base / control["initial_committee"]).resolve(strict=True)
    info = read_accepted_committee(committee)
    dataset = Path(info["dataset_manifest"]).parent
    manifest = verify_dataset(dataset)
    calibration = config["production"].get("calibration")
    if calibration is not None:
        from .reliability import evaluate_calibration

        if (
            not isinstance(calibration, dict)
            or "calibration" not in manifest["files"]
            or "sources" in calibration
            or calibration.get("evaluate_test")
            or "domain" in calibration
        ):
            raise ValueError(
                "Use managed calibration limits and coverage without test data or fixed queries"
            )
        calibration = dict(calibration)
        if calibration.setdefault("target", "driver") != "driver":
            raise ValueError("Production requires calibration of the driving member")
        evaluate_calibration(
            committee, dataset / "calibration.extxyz", calibration, None, check=True
        )
    if info.get("dataset_sha256", digest_file(dataset / "dataset.json")) != digest_file(
        dataset / "dataset.json"
    ):
        raise ValueError("Initial production dataset identity changed")
    training = dict(control["training"])
    regression_limits(
        training.get("max_regression_fraction"), stress=manifest["require_stress"]
    )
    for field in ("verify_deployment", "report_test_metrics"):
        if training.setdefault(field, True) is not True:
            raise ValueError(f"Production requires {field}")
    control.update(training=training, max_rounds=1, label_budget=1)
    fingerprints = {k: digest_file(f) for k, f in files.items()}
    fingerprints["committee"] = digest_file(committee)
    if extra:
        fingerprints["risk_files"] = {str(p): digest_file(p) for p in extra}
    if "archive" in control and set(control["archive"]) != {"labels", "provenance"}:
        raise ValueError("Supply archive labels and provenance")
    for k, v in control.get("archive", {}).items():
        fingerprints[k] = digest_file(base / v)
    if "vasp" in control:
        from .vasp import label_settings

        _, hashes, _, stress, species = label_settings(control["vasp"], base)
        if stress != manifest["require_stress"] or manifest["reference_method"] != {
            "code": "VASP",
            "input_sha256": hashes,
            "energy_field": "e_fr_energy",
        }:
            raise ValueError("Production VASP protocol differs from the dataset")
        cell = read_extxyz(files["initial"])
        if not all(cell.pbc) or list(cell.species) != species:
            raise ValueError("VASP requires matching POTCAR and periodicity")
        fingerprints["vasp"] = hashes
    identity = digest([config, fingerprints])
    from .schema import _resolve_selection
    from .feedback import _check_thresholds
    from .training import train_committee

    _check_thresholds(
        control["selection"]["lower_threshold"], control["force_error_threshold"]
    )
    _resolve_selection(
        dict(
            control["selection"],
            accepted_committee=str(committee),
            training_reference=str(dataset / "train.extxyz"),
        ),
        base_dir=base,
        offline=False,
    )
    preview = dict(training)
    mode = preview.pop("mode", "scratch")
    if (
        mode not in ("scratch", "finetune")
        or {"parent_committee", "baseline_selection"} & preview.keys()
    ):
        raise ValueError("The production campaign controls training lineage")
    if mode == "finetune":
        if sorted(preview["seeds"]) != sorted(m["seed"] for m in info["models"]) or any(
            "trainable_model_path" not in m for m in info["models"]
        ):
            raise ValueError("Match parent seeds and trainable weights for fine-tuning")
        # Dataset growth can only be verified after labeling. Check the common
        # trainer schema now without creating a fictitious new dataset.
        preview["training"] = dict(preview.get("training", {}))
        preview["training"].setdefault("reference_energies", "average")
    if "property_gate" in preview:
        from .properties import PropertyGate

        PropertyGate(preview.pop("property_gate"), dataset, manifest)
    preview.pop("max_regression_fraction")
    preview.setdefault("dataset_type", info["dataset_type"])
    train_committee(dataset, output, preview, validate_only=True)
    _validate_controls(task, params, files, committee, dataset)
    if check:
        return
    output.mkdir(parents=True, exist_ok=True)
    file = output / "campaign.json"
    with _campaign_lock(output):
        limit = min(config["max_rounds"], config["label_budget"])
        state = dict(
            identity=identity,
            schema_version=1,
            committee=str(committee),
            task=task,
            rounds=[],
            segments=[],
            status="running",
            labels_used=0,
            labels_reserved=0,
        )

        def save(**changes):
            state.update(changes)
            used = state["labels_used"]
            reserved = state["labels_reserved"]
            budget = config["label_budget"]
            if cost_budget is not None:
                committed_cost = sum(r["label_cost"] for r in state["rounds"])
                hold = state.get("cost_reserved", 0.)
                available = cost_budget - committed_cost - hold
                if available < -1.e-12 * cost_budget:
                    raise ValueError("Production cost budget exceeded")
                state["cost_ledger"] = dict(limit=cost_budget, committed=committed_cost,
                                            reserved=hold, available=available)
            if used + reserved > budget:
                raise ValueError("Production label budget exceeded")
            state.update(
                label_ledger=dict(
                    limit=budget,
                    committed=used,
                    reserved=reserved,
                    available=budget - used - reserved,
                )
            )
            state.pop("checksum", None)
            state["checksum"] = digest(state)
            atomic_dump_json(state, file)
            return state

        if file.exists():
            state = read_json(file)
            checksum = state.pop("checksum", None)
            if state["identity"] != identity or digest(state) != checksum:
                raise ValueError("Production inputs or state changed")
            state["checksum"] = checksum
            for seg in state["segments"]:
                if (
                    "calibration" in seg
                    and digest_file(seg["calibration"]) != seg["calibration_sha256"]
                ):
                    raise ValueError("Calibration evidence changed")
                if seg["risk"] and digest_file(seg["risk"]) != seg["risk_sha256"]:
                    raise ValueError("Risk snapshot changed")
                if digest_file(seg["committee"]) != seg["committee_sha256"]:
                    raise ValueError("Production committee changed")
            for row in state["rounds"]:
                if digest_file(row["child"]) != row["child_sha256"]:
                    raise ValueError("Child campaign changed")
                receipt = read_json(row["child"])
                for relative, expected in receipt["artifacts"].items():
                    path = Path(row["child"]).parent / relative
                    if digest_file(path) != expected:
                        raise ValueError("Changed child artifact")
                verify_dataset(receipt["dataset"])
            for item in state["rounds"]:
                if "package" in item:
                    package = Path(item["package"]["path"])
                    if digest_file(package) != item["package"]["sha256"]:
                        raise ValueError("Production inference package changed")
                    read_accepted_committee(package, resolve=lambda p: package.parent / p)
            read_accepted_committee(state["committee"])
            if state["status"] not in (
                "running",
                "waiting_for_training",
                "waiting_for_labels",
            ):
                return state
        elif any(p.name != ".campaign.lock" for p in output.iterdir()):
            raise ValueError("Use an empty production output directory")
        else:
            save()
        while True:
            index = len(state["rounds"])
            committee = Path(state["committee"])
            # Rejection retains the same paused geometry. Only promotion
            # starts a new solver, even on resume during a retry.
            promotions = sum(r["accepted"] for r in state["rounds"])
            if len(state["segments"]) == promotions:
                folder = output / f"stage_{index:03d}"
                folder.mkdir(exist_ok=True)
                attempt = 0
                while (folder / f"run_{attempt:03d}").exists():
                    attempt += 1
                work = folder / f"run_{attempt:03d}"
                work.mkdir()
                prior = state["segments"][-1]["safe"] if index else None
                controls = dict(params)
                if calibration is not None:
                    root = Path(
                        read_accepted_committee(committee)["dataset_manifest"]
                    ).parent
                    path = work / "calibration.json"
                    result = evaluate_calibration(
                        committee, root / "calibration.extxyz", calibration, path
                    )
                    if result["status"] != "calibrated":
                        return save(
                            status="calibration_" + result["status"],
                            calibration_report=str(path),
                        )
                    controls["risk_calibration"] = str(path)
                segment = run_segment(task, controls, files, committee, work, prior)
                if calibration is not None:
                    segment.update(
                        calibration=str(path), calibration_sha256=digest_file(path)
                    )
                save(segments=[*state["segments"], segment])
            segment = state["segments"][-1]
            if segment["status"] != "paused":
                if state.get("acquisition_stop") == "convergence_blocked_by_risk":
                    state["convergence_confirmed"] = segment["status"] == "completed"
                return save(status=segment["status"])
            if state.get("acquisition_stop"):
                return save(status=state["acquisition_stop"])
            remaining = config["label_budget"] - state["labels_used"]
            if index >= limit or remaining < minimum:
                return save(status="risk_budget_exhausted")
            child = output / f"stage_{index:03d}" / "learning"
            request = dict(
                control, initial_committee=str(committee),
                risk_files=[segment["risk"], *map(str, extra)],
                label_budget=min(batch, remaining),
            )
            # A novel environment or a shared E/stress error can trigger
            # with little force spread. Use the existing low-spread audit
            # path unless the caller explicitly disabled it. Duplicates and
            # high-force outliers remain excluded.
            request["selection"] = dict(control["selection"])
            policy = request["selection"].get("property_acquisition") or {}
            if cost_budget is not None:
                left = cost_budget - state["cost_ledger"]["committed"]
                if left <= 0:
                    return save(status="cost_budget_exhausted")
                request["selection"]["property_acquisition"] = policy = dict(
                    policy, cost_limit=min(left, policy.get("cost_limit", left))
                )
            costed = policy.get("costs") or "cost_limit" in policy
            request["selection"].setdefault("audit_fraction", 0.0 if costed else 1.0)
            updated = _run_campaign(
                request, child, base_dir=base, allow_training=allow_training,
                history=state["rounds"] if (
                    retries > 1 or policy.get("adaptive") or extra or control.get("convergence")
                ) else (), minimum=minimum,
            )
            cost = {}
            if cost_budget is not None:
                report = read_json(child / "round_001/selection/selection.json")
                cost["label_cost"] = report["property_acquisition"]["spent"]
                state["cost_reserved"] = (
                    cost["label_cost"] if updated["labels_reserved"] else 0.
                )
            if updated["status"].startswith("waiting"):
                return save(
                    **{
                        k: updated.get(k)
                        for k in (
                            "status",
                            "labels_reserved",
                            "pending_labels",
                            "pending_dataset",
                        )
                    }
                )
            if not updated["rounds"]:
                return save(status=updated["status"], labels_reserved=0,
                            pending_labels=None, pending_dataset=None)
            decision = updated["rounds"][0]
            receipt = child / "campaign.json"
            rejected = 0 if decision["accepted"] else state.get("rejections", 0) + 1
            status = "running"
            if rejected >= retries:
                status = "rejected"
            if control.get("convergence"):
                # One child per risk event. Keep the consecutive count in
                # the parent and require a fresh, safe production replay.
                streak = state.get("qualifying_rounds", 0)
                state["qualifying_rounds"] = (
                    streak + 1 if decision["accepted"] and updated["qualifying_rounds"] else 0
                )
                if state["qualifying_rounds"] >= control["convergence"]["rounds"]:
                    state["acquisition_stop"] = "convergence_blocked_by_risk"
            if decision["accepted"] and config["production"].get("package"):
                from .committee import package_committee

                cost["package"] = package_committee(updated["committee"], child)
            if updated["status"] == "gain_stagnation":
                if decision["accepted"]:
                    state["acquisition_stop"] = updated["status"]
                else:
                    status = updated["status"]
            save(
                rounds=[
                    *state["rounds"],
                    dict(
                        decision, **cost, child=str(receipt),
                        child_sha256=digest_file(receipt)
                    ),
                ],
                status=status,
                rejections=rejected,
                committee=updated["committee"],
                labels_reserved=0,
                pending_labels=None,
                pending_dataset=None,
                labels_used=state["labels_used"] + updated["labels_used"],
            )
            if status != "running":
                return state


def _validate_controls(task, params, files, committee, dataset):
    """Use native parameter validation without loading any neural weights."""
    p = dict(params, risk_committee=str(committee), risk_action="pause")
    if "risk_reference" in files:
        p["risk_reference"] = str(files["risk_reference"])
    elif p.keys() & {"risk_distance", "risk_mahalanobis", "risk_site_labels"}:
        p["risk_reference"] = str(dataset / "train.extxyz")
    if task in SCREENED_SCANS:
        from canvas.io.json_config import validate_task_parameters

        validate_task_parameters(task, p)
    elif task == "md":
        from canvas.md.schema import sanitize_md_params

        sanitize_md_params(p)
    elif task == "relax":
        from canvas.relax.schema import resolve_relax_params

        resolve_relax_params(p)
    else:
        from canvas.neb.schema import resolve_neb_params

        resolve_neb_params(
            dict(
                p,
                variable_cell=task == "ssneb",
                final_structure=read_extxyz(files["final"]),
            )
        )
