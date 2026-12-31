"""Resume a bounded active-learning campaign through verified round artifacts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from canvas.io.checkpoint import atomic_dump_json
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee
from .engine import ActiveLearningEngine
from .feedback import _check_thresholds, measure_feedback, refresh_feedback
from .labeling import (ReferenceFrame, _geometry_key, _same_geometry, _write_reference, import_labels,
                       read_reference, structure_from_frame, verify_dataset)
from .risk import pool_frames, risk_paths
from .training import deployment_evidence, regression_limits, train_committee


@contextmanager
def _campaign_lock(directory):
    """Release the advisory lock when the process exits, including interruptions."""
    with (directory / ".campaign.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("The campaign already has an active writer") from error
        yield


def _replay_labels(selection, archive, evidence, manifest, output):
    """Materialize only the selected labels from an existing reference archive."""
    candidates = list(pool_frames(selection / "candidates.extxyz"))
    rows, calculations = [], {}
    for frame in candidates:
        key = frame["info"]["candidate_id"]
        structure = structure_from_frame(frame)
        geometry = _geometry_key(structure)
        ref = archive.get(geometry)
        if ref is None or not _same_geometry(ref.structure, structure):
            raise ValueError(f"No matching archived label for {key}")
        snapshot = structure.copy()
        snapshot.info["candidate_id"] = key
        rows.append(ReferenceFrame(snapshot, ref.energy, ref.forces, ref.stress))
        calculations[key] = dict(evidence[geometry])
    output.mkdir()
    labels = output / "labels.extxyz"
    _write_reference(labels, rows)
    provenance = dict(reference_method=manifest["reference_method"],
                      units=manifest["units"], require_stress=manifest["require_stress"],
                      labels_sha256=digest_file(labels), calculations=calculations)
    if "stress" in manifest["units"]:
        provenance["stress_convention"] = "tensile_positive_cauchy"
    atomic_dump_json(provenance, output / "provenance.json")


def _read_archive(label_path, provenance_path, manifest, geometries):
    provenance = read_json(provenance_path)
    if (provenance["labels_sha256"] != digest_file(label_path)
            or provenance["reference_method"] != manifest["reference_method"]
            or provenance["units"] != manifest["units"]):
        raise ValueError("Replay archive checksum or reference method does not match")
    if "stress" in manifest["units"] and (
        provenance.get("stress_convention") != "tensile_positive_cauchy"
    ):
        raise ValueError("Replay archive must use tensile-positive Cauchy stress")
    rows = read_reference(label_path, require_stress=manifest["require_stress"])
    archive = {_geometry_key(row.structure): row for row in rows}
    if len(archive) != len(rows) or not geometries <= archive.keys():
        raise ValueError("Replay archive must contain distinct labels covering the candidate pool")
    calculations = provenance["calculations"]
    if set(calculations) != set(archive) or any(
        entry.get("electronic_converged") is not True
        or not isinstance(entry.get("evidence"), str) or not entry["evidence"].strip()
        for entry in calculations.values()
    ):
        raise ValueError("Replay archive requires convergence evidence for each geometry")
    return archive, calculations


def _select_round(settings, accepted, dataset, output, *, random):
    engine = ActiveLearningEngine(dict(settings, accepted_committee=str(accepted),
                                       training_reference=str(dataset / "train.extxyz"),
                                       output_dir=str(output)))
    with TemporaryDirectory(prefix=".select-", dir=output.parent) as staged:
        temporary = Path(staged) / "materialized"
        engine.run(random=random).save(temporary)
        temporary.rename(output)


def run_campaign(configuration, output_dir, *, base_dir=None, validate_only=False,
                 allow_training=True):
    """Run or resume a bounded campaign, pausing after label import if required."""
    return _run_campaign(
        configuration, output_dir, base_dir=base_dir, validate_only=validate_only,
        allow_training=allow_training,
    )


def _run_campaign(configuration, output_dir, *, base_dir=None, validate_only=False,
                  allow_training=True, history=(), minimum=1):
    """Carry verified production decisions across isolated solver attempts."""
    if isinstance(configuration, dict):
        config_path = None
        config = configuration
        base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    else:
        config_path = Path(configuration).resolve()
        config = read_json(config_path)
        base = config_path.parent
    output = Path(output_dir).resolve()
    required = {"initial_committee", "selection", "training", "max_rounds", "label_budget",
                "force_error_threshold"}
    if isinstance(config, dict) and "production" in config:
        from .production import run_production

        if not required <= config.keys():
            raise ValueError("Missing production campaign settings")
        return run_production(config, output, base, validate_only, allow_training)
    optional = {"prefetch_labels", "risk_files", "sampling", "vasp", "archive", "strategy", "use_feedback", "max_rejections", "convergence"}
    if not isinstance(config, dict) or not required <= config.keys() or config.keys() - required - optional:
        raise ValueError("Invalid campaign configuration fields")
    if not all(isinstance(config[key], dict) for key in ("selection", "training")):
        raise ValueError("Campaign selection and training must be JSON objects")
    selection = dict(config["selection"])
    training = dict(config["training"])
    if selection.keys() & {"model_paths", "accepted_committee", "training_reference",
                           "output_dir", "error_feedback"}:
        raise ValueError("The campaign manages model, training-reference and feedback paths")
    if training.keys() & {"baseline_selection", "parent_committee"}:
        raise ValueError("The campaign manages baseline and parent committee paths")
    regression = training.get("max_regression_fraction")
    if type(training.get("report_test_metrics", False)) is not bool:
        raise ValueError("report_test_metrics must be a boolean")
    method = training.pop("mode", "scratch")
    strategy = config.get("strategy", "active")
    use_feedback = config.get("use_feedback", False)
    if method not in ("scratch", "finetune") or strategy not in ("active", "random"):
        raise ValueError("Invalid campaign training mode or selection strategy")
    if type(use_feedback) is not bool or (use_feedback and strategy == "random"):
        raise ValueError("Feedback requires active selection")
    radius = selection.pop("feedback_radius", None)
    if use_feedback and (
        type(radius) not in (int, float) or not math.isfinite(radius) or radius <= 0
        or not selection.get("audit_fraction", 0)
    ):
        raise ValueError("Campaign feedback requires a positive radius and audit fraction")
    if not use_feedback and radius is not None:
        raise ValueError("feedback_radius requires use_feedback")
    max_rounds, budget = config["max_rounds"], config["label_budget"]
    max_rejections = config.get("max_rejections", 2)
    for value in (max_rounds, budget, max_rejections, selection["budget"]):
        if type(value) is not int or value < 1:
            raise ValueError("Campaign budgets and limits must be positive integers")
    threshold = config["force_error_threshold"]
    _check_thresholds(selection["lower_threshold"], threshold)
    convergence = config.get("convergence")
    if convergence is not None and (
        not isinstance(convergence, dict) or set(convergence) - {"goals","planning"} != {"rounds", "min_random_audits", "max_hit_rate"}
        or any(type(convergence[key]) is not int or convergence[key] < 1
               for key in ("rounds", "min_random_audits"))
        or type(convergence["max_hit_rate"]) not in (int, float)
        or not 0 <= convergence["max_hit_rate"] <= 1
        or strategy != "active" or not selection.get("random_audit_fraction", 0)
    ):
        raise ValueError("Convergence requires consecutive rounds and a random-audit criterion")

    goals = convergence.get("goals") if convergence else None
    adaptive_training = None
    if convergence and "planning" in convergence:
        from . import planning
        if not goals:
            raise ValueError("Planning requires validation goals")
        planning.validate(convergence, selection, "vasp" in config)
        if "adapt" in convergence["planning"]:
            adaptive_training = planning.controls(
                convergence["planning"], training.get("training", {})
            )
    if convergence and "goals" in convergence:
        from .stopping import validate_goals

        validate_goals(goals)
        if not selection.get("audit_fraction") or not round(
            selection["budget"] * selection["audit_fraction"]
        ):
            raise ValueError("Reserve at least one random audit slot for convergence")
        if training.get("property_gate", {}).get("stop_on_pass"):
            raise ValueError("Disable stop_on_pass when using convergence goals")
        if "max_gain_per_cost" in goals and not selection.get(
            "property_acquisition", {}
        ).get("adaptive"):
            raise ValueError("Gain per cost needs adaptive property acquisition")

    def path(value):
        return (base / Path(value).expanduser()).resolve()

    initial = path(config["initial_committee"])
    initial_committee = read_accepted_committee(initial)
    training.setdefault("dataset_type", initial_committee["dataset_type"])
    if method == "finetune":
        seeds = training.get("seeds")
        if not isinstance(seeds, list) or sorted(seeds) != sorted(row["seed"] for row in initial_committee["models"]):
            raise ValueError("Fine-tuning seeds must match the initial committee")
        if any("trainable_model_path" not in row for row in initial_committee["models"]):
            raise ValueError("Initial committee needs trainable checkpoints for fine-tuning")
    data_path = Path(initial_committee["dataset_manifest"]).resolve()
    if data_path.name != "dataset.json":
        raise ValueError("Initial committee must reference a dataset.json manifest")
    if history:
        # A rejected model is rolled back, but its verified labels survive.
        if digest_file(history[-1]["child"]) != history[-1]["child_sha256"]:
            raise ValueError("Changed production receipt")
        previous = read_json(history[-1]["child"])
        if previous["committee"] != str(initial):
            raise ValueError("Production lineage differs from retained committee")
        data_path = Path(previous["dataset"]) / "dataset.json"
    initial_data = data_path.parent
    manifest = verify_dataset(initial_data)
    require_stress = manifest["require_stress"]
    regression_limits(regression, stress=require_stress)
    if require_stress and "stress_rmse" not in training.get("limits", {}):
        raise ValueError("A stress campaign requires limits.stress_rmse in eV/Angstrom^3")
    if "dataset_sha256" in initial_committee and (
        initial_committee["dataset_sha256"]
        != digest_file(initial_committee["dataset_manifest"])
    ):
        raise ValueError("Initial committee dataset checksum mismatch")
    risks = risk_paths(config, base)
    sampling = None
    if "sampling" in config:
        from .sampling import sample_round, sampling_settings

        sampling = sampling_settings(
            config, base,
            dict(selection, accepted_committee=str(initial),
                 training_reference=str(initial_data / "train.extxyz")),
            training,
        )
        pool_files = [row["initial"] for row in sampling] + risks
        if method == "scratch":
            # The actual baseline selection exists only after acquisition.
            preview = dict(training)
            preview.pop("max_regression_fraction")
            preview.pop("property_gate", None)  # Checked below against real sources.
            train_committee(initial_data, output, preview, validate_only=True)
    else:
        trajectories = selection.get("trajectories", [])
        if (not isinstance(trajectories, list) or not (trajectories or risks)
                or any(not isinstance(entry, str) or not entry.strip()
                       for entry in trajectories)):
            raise ValueError("Campaign trajectories must be a nonempty list of paths")
        pool_files = [path(entry) for entry in trajectories] + risks
        selection["trajectories"] = list(map(str, pool_files))
        ActiveLearningEngine(dict(selection, accepted_committee=str(initial),
                                  training_reference=str(initial_data / "train.extxyz")))
    acquisition = selection.get("property_acquisition")
    if acquisition and strategy != "active":
        raise ValueError("Property acquisition requires active selection")
    stop_on_pass = False
    gate_keys = set()
    if "property_gate" in training:
        from canvas.validation.domain import _key

        from .properties import PropertyAcquisition, PropertyGate

        excluded = {_key(structure_from_frame(row)) for f in pool_files
                    for row in pool_frames(f)}
        if acquisition:
            for probe in PropertyAcquisition(acquisition).probes:
                excluded.update(probe.keys())
        gate = PropertyGate(training["property_gate"], initial_data, manifest,
                            excluded=excluded)
        for probe in gate.probes:
            gate_keys.update(probe.keys())
        stop_on_pass = training["property_gate"].get("stop_on_pass", False)
    sources = [initial, data_path, *pool_files]
    if config_path is not None:
        sources.append(config_path)
    # Held-out structures must never enter a replay or an external labeling request.
    held_out = {_geometry_key(ref.structure) for name in ("validation", "test", "calibration")
                if name in manifest["files"]
                for ref in read_reference(initial_data / f"{name}.extxyz")}
    pool = {_geometry_key(structure_from_frame(frame)) for trajectory in pool_files
            for frame in pool_frames(trajectory)}
    if held_out & pool:
        raise ValueError("Candidate trajectories overlap held-out data")
    if sampling is not None:
        train = read_reference(initial_data / "train.extxyz")
        if any(_geometry_key(ref.structure) in held_out for ref in train):
            raise ValueError("Training structures overlap held-out data")
    archive = evidence = None
    live = config.get("vasp")
    if "vasp" in config:
        from .vasp import label_selected, label_settings

        if "archive" in config or not isinstance(live, dict):
            raise ValueError("Choose either live VASP settings or archive")
        inputs, hashes, _, stress, species = label_settings(live, base)
        method_info = {"code": "VASP", "input_sha256": hashes,
                       "energy_field": "e_fr_energy"}
        if stress != require_stress or manifest["reference_method"] != method_info:
            raise ValueError("Live VASP must match the training energy/force/stress protocol")
        for trajectory in pool_files:
            for frame in pool_frames(trajectory):
                cell = structure_from_frame(frame)
                if not all(cell.pbc) or list(cell.species) != species:
                    raise ValueError("Candidate pool must match VASP POTCAR and PBC")
        sources.extend(inputs.values())
    if "archive" in config:
        replay = config["archive"]
        if not isinstance(replay, dict) or set(replay) != {"labels", "provenance"}:
            raise ValueError("Campaign archive requires labels and provenance paths")
        labels, provenance = path(replay["labels"]), path(replay["provenance"])
        sources.extend((labels, provenance))
        # Online candidate geometries are checked as each round is acquired.
        archive, evidence = _read_archive(
            labels, provenance, manifest, pool if sampling is None else set()
        )

    prefetch = config.get("prefetch_labels", False)
    if acquisition and prefetch:
        raise ValueError("Recompute property acquisition after each update without prefetch")
    if (acquisition and "stress" in acquisition["noise"] and not require_stress):
        raise ValueError("Stress acquisition requires stress labels")
    if type(prefetch) is not bool or prefetch and (
        sampling is not None or use_feedback or convergence is not None or stop_on_pass
        or (live is None and archive is None) or risks
    ):
        raise ValueError("Prefetch requires a fixed offline pool with a label backend, "
                         "without adaptive feedback or early convergence")
    if validate_only:
        return None
    fingerprints = {str(source): digest_file(source) for source in sources}
    if config_path is None:
        fingerprints["inline_configuration"] = digest(config)
    if history or minimum != 1:
        fingerprints["production_history"] = digest([history, minimum])
    identity = digest(fingerprints)
    output.mkdir(parents=True, exist_ok=True)
    state_file = output / "campaign.json"
    # One batch ahead at most. Finish every writer before releasing the
    # lock, including when training or a label verification raises.
    with _campaign_lock(output), ThreadPoolExecutor(max_workers=1) as writer:
        if state_file.exists():
            state = read_json(state_file)
            if state["identity"] != identity:
                raise ValueError("Campaign inputs changed since initialization")
            for artifact, checksum in state["artifacts"].items():
                if digest_file(output / artifact) != checksum:
                    raise ValueError(f"Campaign artifact checksum mismatch: {artifact}")
            read_accepted_committee(state["committee"])
            verify_dataset(state["dataset"])
            retained = initial
            for row in state["rounds"]:
                if sampling is not None and (
                    row["sampling"]["committee_sha256"] != digest_file(retained)
                ):
                    raise ValueError("Sampling parent differs from retained committee")
                if row["accepted"]:
                    retained = (output / row["validation"]).with_name("accepted_models.json")
                    read_accepted_committee(retained)
            if sampling is not None and str(retained) != state["committee"]:
                raise ValueError("Campaign retained committee mismatch")
            if state["status"] not in ("running", "waiting_for_labels",
                                       "waiting_for_training"):
                return state
        else:
            if any(entry.name != ".campaign.lock" for entry in output.iterdir()):
                raise ValueError("A new campaign output directory must be empty")
            state = {"schema_version": 1, "identity": identity, "status": "running",
                     "labels_used": 0, "committee": str(initial), "dataset": str(initial_data),
                     "rounds": [], "artifacts": {}, "rejections": 0, "qualifying_rounds": 0}
            atomic_dump_json(state, state_file)

        def commit(artifacts, **updates):
            for artifact in artifacts:
                state["artifacts"][str(artifact.relative_to(output))] = digest_file(artifact)
            state.update(updates)
            reserved = state.get("labels_reserved", 0)
            remaining = budget - state["labels_used"] - reserved
            if remaining < 0:
                raise ValueError("Committed and reserved labels exceed campaign budget")
            state["label_ledger"] = {
                "limit": budget, "committed": state["labels_used"],
                "reserved": reserved, "available": remaining,
            }
            atomic_dump_json(state, state_file)

        def obtain(directory, target):
            if live is not None:
                label_selected(directory, live, target, base_dir=base,
                               resume=target.exists())
            if archive is not None and not target.exists():
                with TemporaryDirectory(prefix=".archive-", dir=target.parent) as temp:
                    staged = Path(temp) / "labels"
                    _replay_labels(directory, archive, evidence, manifest, staged)
                    staged.rename(target)

        def finish(status):
            commit((), status=status, pending_labels=None, pending_dataset=None,
                   labels_reserved=0, pending_label_origin=None)
            return state

        while len(state["rounds"]) < max_rounds and state["labels_used"] < budget:
            round_index = len(state["rounds"])
            work = output / f"round_{round_index + 1:03d}"
            work.mkdir(exist_ok=True)
            current = Path(state["committee"])
            dataset = Path(state["dataset"])
            selection_dir = work / "selection"
            selection_file = selection_dir / "selection.json"
            settings = dict(selection, seed=selection.get("seed", 42) + round_index,
                            budget=min(selection["budget"], budget - state["labels_used"]))
            decisions = [*history, *state["rounds"]]
            if acquisition and acquisition.get("adaptive") and decisions:
                previous = decisions[-1]["property_benefit"]
                weights = previous["next_weights"]
                settings["property_acquisition"] = dict(acquisition, weights=weights)
                if "next_priority" in previous:
                    settings["property_acquisition"]["priority"] = previous["next_priority"]
            allocation = None
            if convergence and "planning" in convergence:
                allocation = planning.capacity(
                    convergence["planning"], decisions, settings["budget"]
                )
                settings["budget"] = allocation["labels"]
                if (settings["budget"] < minimum or
                        round(settings["budget"] * settings["audit_fraction"]) < 1):
                    state["allocation"] = allocation
                    return finish(allocation.get("reason", "insufficient_audit_budget"))
                if decisions:
                    plan = decisions[-1]["plan"]
                    settings["property_acquisition"].update(
                        weights=plan["weights"], priority=plan["priority"]
                    )
            histories = [output / row["feedback"] for row in state["rounds"]]
            if (use_feedback and histories
                    and round(settings["budget"] * settings["audit_fraction"]) > 0):
                refreshed = work / "refreshed"
                if not refreshed.exists():
                    refresh_feedback(histories, dataset, current, refreshed,
                                     lower_threshold=settings["lower_threshold"],
                                     force_error_threshold=threshold,
                                     device=settings.get("device", "cpu"),
                                     dtype=settings.get("dtype", "float64"))
                commit((refreshed / "feedback.json", refreshed / "candidates.extxyz"))
                settings.update(error_feedback=str(refreshed / "feedback.json"), feedback_radius=radius)
            sample_files = ()
            if sampling is not None:
                sample_files, state["last_sampling"] = sample_round(
                    sampling, round_index, settings, current, dataset, selection_dir,
                    base, held_out, risks,
                    config["sampling"].get("continue_from_last", False),
                )
            elif not selection_dir.exists():
                _select_round(settings, current, dataset, selection_dir, random=strategy == "random")
            report = read_json(selection_file)
            candidates = selection_dir / "candidates.extxyz"
            if digest_file(candidates) != report["candidates_sha256"]:
                raise ValueError("Campaign candidate checksum mismatch")
            if gate_keys and any(_key(structure_from_frame(f)) in gate_keys
                                 for f in pool_frames(candidates)):
                raise ValueError("Selected geometry overlaps property validation data")
            count = len(report["selected"])
            if count > settings["budget"]:
                raise ValueError("Campaign selection exceeds its remaining label budget")
            if count < minimum:
                commit((selection_file, candidates, *sample_files))
                return finish("insufficient_candidates" if count else "no_progress")
            commit((selection_file, candidates, *sample_files), status="running", pending_labels=None,
                   labels_reserved=count + state.get("prefetch_reserved", 0))

            batch = work / "labels"
            # Preserve the recorded origin across reconnects. An old batch
            # without a marker cannot be inferred from the current settings.
            label_origin = state.get("pending_label_origin")
            if label_origin is None:
                label_origin = ("configured_archive" if archive is not None
                                and not batch.exists() else "submitted_files")
                if live is not None:
                    label_origin = "live_vasp"
                commit((), pending_label_origin=label_origin)
            obtain(selection_dir, batch)
            labels, provenance = batch / "labels.extxyz", batch / "provenance.json"
            if not labels.is_file() or not provenance.is_file():
                commit((), status="waiting_for_labels", pending_labels=str(batch))
                return state
            next_data = work / "dataset"
            data_result = import_labels(selection_dir, labels, provenance, dataset / "train.extxyz",
                                        dataset / "validation.extxyz", dataset / "test.extxyz", next_data)
            snapshots = verify_dataset(next_data)
            if snapshots["require_stress"] != require_stress:
                raise ValueError("Campaign stress protocol changed during label import")
            if any(snapshots["files"][name] != manifest["files"][name]
                   for name in ("validation", "test", "calibration")
                   if name in manifest["files"]):
                raise ValueError("Frozen validation or test split changed during campaign")
            # import_labels checks the saved inputs when reusing an existing snapshot.
            feedback_file = work / "feedback.json"
            if not feedback_file.exists():
                measure_feedback(selection_dir, next_data, feedback_file, force_error_threshold=threshold)
            feedback = read_json(feedback_file)
            if (feedback["selection_sha256"] != digest_file(selection_file)
                    or feedback["source_train_sha256"] != verify_dataset(next_data)["files"]["train"]
                    or feedback["force_error_threshold_ev_per_angstrom"] != threshold):
                raise ValueError("Campaign feedback does not match its inputs")
            commit((labels, provenance, data_result, feedback_file,
                    *(next_data / f"{name}.extxyz" for name in ("train", "validation", "test"))))
            if not allow_training:
                commit((), status="waiting_for_training", pending_dataset=str(next_data))
                return state
            # Acquire with the last accepted model, excluding every newly
            # labeled geometry. This one-round lag is opt-in. Feedback always
            # uses the acquisition models, promotion the actual retained ones.
            pending = None
            ahead = 0
            left = budget - state["labels_used"] - count
            if (prefetch and left and round_index + 1 < max_rounds
                    and state["rejections"] + 1 < max_rejections):
                following = output / f"round_{round_index + 2:03d}"
                following.mkdir(exist_ok=True)
                pool_dir = following / "selection"
                if not pool_dir.exists():
                    future_settings = dict(settings, seed=settings["seed"] + 1,
                                           budget=min(selection["budget"], left))
                    _select_round(future_settings, current, next_data, pool_dir,
                                  random=strategy == "random")
                receipt = pool_dir / "selection.json"
                pool_report = read_json(receipt)
                ahead = len(pool_report["selected"])
                if ahead > min(left, selection["budget"]):
                    raise ValueError("Prefetch exceeds available label budget")
                if not ahead:
                    # Do not reuse an empty speculative selection after
                    # promotion. Re-screen the pool with the updated models.
                    with TemporaryDirectory(dir=following) as tmp:
                        pool_dir.rename(Path(tmp) / "empty_before_training")
                if ahead:
                    commit((receipt, pool_dir / "candidates.extxyz"),
                           labels_reserved=count + ahead, prefetch_reserved=ahead)
                    pending = writer.submit(obtain, pool_dir, following / "labels")
            next_committee = work / "committee"
            config_key = "parent_committee" if method == "finetune" else "baseline_selection"
            baseline = selection_file
            if prefetch and method == "scratch":
                baseline = work / "validation_baseline.json"
                retained = read_accepted_committee(current)
                atomic_dump_json(dict(
                    parameters={"dataset_type": retained["dataset_type"]},
                    model_sha256={m["model_path"]: m["sha256"] for m in retained["models"]},
                ), baseline)
                commit((baseline,))
            trial = training
            if adaptive_training is not None:
                knobs = (decisions[-1]["plan"].get("next_training", adaptive_training)
                         if decisions else adaptive_training)
                trial = dict(training, training=dict(training.get("training", {}), **knobs))
            validation = train_committee(next_data, next_committee, dict(
                trial, **{config_key: str(current if method == "finetune" else baseline)},
            ))
            if pending is not None:
                pending.result()
                commit((following / "labels/labels.extxyz",
                        following / "labels/provenance.json"))
            accepted = validation["accepted"]
            artifacts = [next_committee / "validation.json"]
            if sampling is not None or training.get("verify_deployment"):
                artifacts.append(next_committee / "training_state.json")
                if accepted or "deployment" in validation:
                    artifacts.extend(deployment_evidence(next_committee, validation))
            if accepted:
                published = next_committee / "accepted_models.json"
                read_accepted_committee(published)
                artifacts.append(published)
                state["committee"] = str(published)
            benefit = None
            if acquisition and acquisition.get("adaptive"):
                from .benefit import evaluate_benefit, gain_decision

                benefit = evaluate_benefit(report, validation, state["committee"])
                if acquisition.get("gain_policy"):
                    rollback = gain_decision(benefit, decisions, settings)
                    if rollback:
                        # Preserve the accepted validation receipt. Campaign
                        # promotion is stricter than the independent gate.
                        accepted = False
                        state["committee"] = str(current)
            audits = feedback["audit_by_strategy"].get("random", {"count": 0, "hits": 0})
            # Evaluate the incoming committee from these pre-training observations.
            # A rejected proposal cannot be called converged.
            quarantined = sum(row["classification"] in ("invalid_geometry", "high_uncertainty")
                              for row in report["frames"])
            remaining_candidates = sum(
                row["classification"] == "candidate" and row["selection_status"] == "not_selected"
                for row in report["frames"]
            )
            assessment = None
            if goals:
                from .stopping import decision, evidence as validation_evidence

                sample = dict(
                    accepted=accepted, quarantined=quarantined,
                    remaining_candidates=remaining_candidates,
                    audits=audits["count"], hits=audits["hits"],
                    metrics=validation_evidence(validation, report, benefit, goals),
                )
                previous = decisions[-1] if decisions else {}
                prior = previous.get("assessment", {}).get("metrics") if previous.get("accepted") else None
                assessment = decision(convergence, sample, prior)
                state["qualifying_rounds"] = (
                    state["qualifying_rounds"] + 1 if assessment["qualified"] else 0
                )
            elif (convergence and accepted and not quarantined and not remaining_candidates
                    and audits["count"] >= convergence["min_random_audits"]
                    and audits["hits"] / audits["count"] <= convergence["max_hit_rate"]):
                state["qualifying_rounds"] += 1
            else:
                state["qualifying_rounds"] = 0
            state["rejections"] = 0 if accepted else state["rejections"] + 1
            state["rounds"].append({"count": count, "accepted": accepted,
                                    "cost_counts": {
                                        "assessed_frames": len(report["frames"]),
                                        "labels": count,
                                        "trained_members": len(validation.get("models", [])),
                                        "live_vasp_labels": count if live is not None else 0,
                                    },
                                    "retained_committee": state["committee"],
                                    "test_sha256": snapshots["files"]["test"],
                                    "violations": validation.get("violations", []),
                                    "feedback": str(feedback_file.relative_to(output)),
                                    "validation": str(artifacts[0].relative_to(output)),
                                    "label_origin": label_origin,
                                    "label_sha256": digest_file(labels),
                                    "quarantined": quarantined,
                                    "remaining_candidates": remaining_candidates,
                                    "audit_by_strategy": feedback["audit_by_strategy"]})
            if label_origin == "live_vasp":
                costs = read_json(batch / "labeling_state.json").get("measured_cost")
                if costs:
                    state["rounds"][-1]["measured_cost"] = costs
                    if benefit and costs["job_seconds"] > 0:
                        benefit["realized_per_job_second"] = (
                            benefit["realized"] / costs["job_seconds"]
                        )
            if assessment:
                state["rounds"][-1]["assessment"] = assessment
                state["rounds"][-1]["convergence_input"] = sample
            if prefetch:
                state.pop("prefetch_reserved", None)
                state["rounds"][-1]["prefetched"] = ahead
                state["rounds"][-1]["acquisition_models"] = report["model_sha256"]
            if risks:
                state["rounds"][-1]["risk_sha256"] = {
                    str(p): fingerprints[str(p)] for p in risks
                }
            if sampling is not None:
                state["rounds"][-1]["sampling"] = state["last_sampling"]
            terminal = "running"
            if benefit is not None:
                state["rounds"][-1]["property_benefit"] = benefit
            if "property_gate" in validation:
                state["rounds"][-1]["property_accepted"] = validation["property_gate"]["accepted"]
            if allocation is not None:
                proposal = planning.propose(convergence, assessment, benefit, decisions)
                if adaptive_training is not None:
                    planning.adapt(
                        convergence, proposal, assessment, benefit, knobs, accepted
                    )
                state["rounds"][-1].update(
                    allocation=allocation, plan=proposal,
                    applied_priority=settings["property_acquisition"].get("priority", "gain"),
                    applied_weights=settings["property_acquisition"].get("weights", {}),
                )
                # Count actual acquisitions, not the projected next batch.
                state["learning_curve"] = [
                    dict(labels=sum(v["count"] for v in state["rounds"][:j+1]),
                         accepted=r["accepted"], validation=r["assessment"]["metrics"],
                         gain=r["property_benefit"]["realized"],
                         spent=r["property_benefit"]["cost"])
                    for j,r in enumerate(state["rounds"])
                ]
                if proposal["stop"]:
                    terminal = "gain_stagnation"
            if stop_on_pass and accepted and not quarantined:
                terminal = "property_targets_met"
            elif benefit and benefit.get("stop"):
                terminal = "gain_stagnation"
            elif convergence and state["qualifying_rounds"] >= convergence["rounds"]:
                terminal = "converged_within_scope"
            elif state["rejections"] >= max_rejections:
                terminal = "no_progress"
            commit(artifacts, labels_used=state["labels_used"] + count, dataset=str(next_data),
                   status=terminal, labels_reserved=ahead, pending_dataset=None,
                   pending_label_origin=None)
            if terminal != "running":
                return state
        return finish("budget_exhausted" if state["labels_used"] == budget else "max_rounds_reached")
