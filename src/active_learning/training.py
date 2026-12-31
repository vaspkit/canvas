"""Train and validate a committee against a fixed dataset version."""

from itertools import islice
import math
from pathlib import Path

import numpy as np

from canvas.io.checkpoint import atomic_dump_json
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee, verify_model_records
from .engine import _load_model
from .labeling import _geometry_key, read_reference, verify_dataset


def _evaluate(models, references, *, batch_size=1, stress=False, residuals=None):
    """Compare references in order using bounded native inference batches."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    metrics = []
    for model in models:
        if residuals is not None:
            residuals.append([])
        energy_squared, force_squared, stress_squared = [], [], []
        iterator = iter(references)
        while batch := list(islice(iterator, batch_size)):
            cells = [reference.structure.copy() for reference in batch]
            options = dict(compute_forces=True, compute_stress=stress)
            if len(cells) > 1 and getattr(model, "native_batch", False):
                predictions = model.compute_batch(cells, **options)
            else:
                predictions = [model.compute(cell, **options) for cell in cells]
            if len(predictions) != len(batch):
                raise ValueError("Incomplete committee validation batch")
            for reference, (energy, forces, sigma) in zip(batch, predictions):
                if not math.isfinite(energy):
                    raise ValueError("Validation model returned nonfinite energy")
                forces = np.asarray(forces, float)
                if forces.shape != reference.forces.shape or not np.isfinite(forces).all():
                    raise ValueError("Validation model returned invalid forces")
                error = (energy - reference.energy) / reference.structure.num_atoms
                energy_squared.append(error ** 2)
                force_squared.append(np.square(forces - reference.forces).ravel())
                if stress:
                    # Tensile Cauchy stress in eV/A^3. Match the native loss:
                    # RMSE = sqrt(sum_i ||sigma_i - ref_i||_F^2 / (9 N)).
                    tensor = np.asarray(sigma, float)
                    if (tensor.shape != (3, 3) or not np.isfinite(tensor).all()
                            or not np.allclose(tensor, tensor.T, atol=1e-8, rtol=0)):
                        raise ValueError("Invalid validation stress tensor")
                    stress_squared.append(np.square(tensor - reference.stress))
                if residuals is not None:
                    delta = dict(energy=np.array([error]), force=(forces-reference.forces).ravel())
                    if stress:
                        delta["stress"] = (tensor-reference.stress).ravel()
                    residuals[-1].append(delta)
        row = {"energy_rmse": float(np.sqrt(np.mean(energy_squared))),
               "force_rmse": float(np.sqrt(np.mean(np.concatenate(force_squared))))}
        if stress:
            row["stress_rmse"] = float(np.sqrt(np.mean(stress_squared)))
        if any(not math.isfinite(value) for value in row.values()):
            raise ValueError("Nonfinite validation metric")
        metrics.append(row)
    return metrics


def _finetune_parent(path, manifest, dataset, seeds, head):
    """Verify lineage and match each seed to its accepted trainable checkpoint."""
    parent = read_accepted_committee(path)
    if parent["dataset_type"] != head and not (
        parent["dataset_type"].lower() == head.lower() == "default"
    ):
        raise ValueError("Parent committee head must match dataset_type")
    parent_path = Path(parent["dataset_manifest"]).resolve()
    if parent_path.name != "dataset.json":
        raise ValueError("Parent committee must reference a dataset.json manifest")
    parent_dataset = verify_dataset(parent_path.parent)
    if "dataset_sha256" in parent and parent["dataset_sha256"] != digest_file(parent_path):
        raise ValueError("Parent dataset manifest checksum mismatch")
    if (parent_dataset["reference_method"] != manifest["reference_method"]
            or parent_dataset["require_stress"] != manifest["require_stress"]
            or parent_dataset["files"].get("calibration") != manifest["files"].get("calibration")
            or any(parent_dataset["files"][name] != manifest["files"][name]
                   for name in ("validation", "test"))):
        raise ValueError("Fine-tuning requires the same reference method and held-out splits")
    models = {row["seed"]: row for row in parent["models"]}
    if set(models) != set(seeds):
        raise ValueError("Fine-tuning seeds must match the accepted parent committee")
    if any("trainable_model_path" not in row for row in models.values()):
        raise ValueError("Parent committee has no trainable checkpoint for every member")
    if len({row["trainable_sha256"] for row in models.values()}) != len(models):
        raise ValueError("Parent members require distinct trainable checkpoints")

    old = read_reference(parent_path.parent / "train.extxyz")
    new = read_reference(dataset / "train.extxyz")
    added = {_geometry_key(row.structure): row for row in new}
    if len(added) != len(new) or len(new) <= len(old):
        raise ValueError("Fine-tuning requires a larger, unique cumulative training set")
    for row in old:
        match = added.get(_geometry_key(row.structure))
        if (match is None or match.energy != row.energy or
                not np.array_equal(match.forces, row.forces) or
                (manifest["require_stress"] and
                 not np.array_equal(match.stress, row.stress))):
            raise ValueError("Cumulative dataset is missing or has changed a parent training label")
    return parent, models


def regression_limits(value, *, stress=False):
    """Resolve per-property fractional degradation limits without changing old inputs."""
    metrics = {"energy_rmse", "force_rmse"}
    if stress:
        metrics.add("stress_rmse")
    limits = value if isinstance(value, dict) else dict.fromkeys(metrics, value)
    if set(limits) != metrics or any(type(v) not in (int, float) or not math.isfinite(v)
                                     or v < 0 for v in limits.values()):
        raise ValueError("max_regression_fraction requires nonnegative finite "
                         f"limits for {sorted(metrics)} or one shared value")
    return limits


def train_committee(dataset_dir, output_dir, config, *, validate_only=False):
    """Train independent MACE members and commit validation-based acceptance.

    A completed member can be reused with matching inputs and a verified
    model file. An interrupted member restarts in a fresh attempt directory.
    Validation gates apply to every member. The final test split stays locked.
    """
    from canvas.train.schema import TRAIN_ALIASES, TRAIN_SPECS

    dataset, output = Path(dataset_dir).resolve(), Path(output_dir).resolve()
    manifest = verify_dataset(dataset)
    if manifest.get("training_requires_energy_labels"):
        raise ValueError("Energy/force training requires energy labels for every frame")
    stress = manifest["require_stress"]
    if stress:
        if manifest["units"].get("stress") != "eV/Angstrom^3":
            raise ValueError("Committee stress labels require eV/Angstrom^3")
        for split in ("train", "validation", "test"):
            refs = read_reference(dataset / f"{split}.extxyz", require_stress=True)
            if any(not any(r.structure.pbc) for r in refs):
                raise ValueError("Stress training requires periodic structures")
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be an object")
    allowed = {"seeds", "training", "limits", "dataset_type", "baseline_selection",
               "max_regression_fraction", "calibrate_energy", "parent_committee",
               "report_test_metrics", "verify_deployment", "reliability", "property_gate"}
    if config.keys() - allowed:
        raise ValueError(f"Unknown training options: {sorted(config.keys() - allowed)}")
    verify_export = config.get("verify_deployment", False)
    if type(verify_export) is not bool:
        raise ValueError("verify_deployment must be a boolean")
    report_test = config.get("report_test_metrics", False)
    if type(report_test) is not bool:
        raise ValueError("report_test_metrics must be a boolean")
    calibrate = config.get("calibrate_energy", False)
    if type(calibrate) is not bool:
        raise ValueError("calibrate_energy must be a boolean")
    seeds = config.get("seeds")
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Supply at least two distinct nonnegative integer seeds")
    head = config.get("dataset_type", "default")
    if not isinstance(head, str) or not head.strip():
        raise ValueError("dataset_type must name a common MACE head")
    limits = config.get("limits")
    metric_names = {"energy_rmse", "force_rmse"}
    if stress:
        metric_names.add("stress_rmse")
    if (not isinstance(limits, dict) or limits.keys() != metric_names
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   for v in limits.values())):
        raise ValueError(f"Supply finite nonnegative acceptance limits for {sorted(metric_names)}")
    regression = config.get("max_regression_fraction")
    baseline_path = config.get("baseline_selection")
    parent_path = config.get("parent_committee")
    if parent_path is not None and (
        not isinstance(parent_path, str) or not parent_path.strip() or baseline_path is not None
    ):
        raise ValueError("parent_committee requires a manifest path and excludes baseline_selection")
    has_baseline = baseline_path is not None or parent_path is not None
    if (regression is not None) != has_baseline:
        raise ValueError("Provide max_regression_fraction with baseline_selection or parent_committee")
    if regression is not None:
        regression = regression_limits(regression, stress=stress)
    raw_training = config.get("training", {})
    if not isinstance(raw_training, dict):
        raise ValueError("training must be an object of TrainEngine parameters")
    training = {}
    available = {spec.name for spec in TRAIN_SPECS} | {"compute_device", "tensor_dtype"}
    controlled = {"train_file", "input_structure", "valid_file", "auto_split", "output_dir",
                  "output_prefix", "random_seed", "resume_calc", "potential_path",
                  "potential_type", "energy_key", "forces_key", "compute_stress"}
    for key, value in raw_training.items():
        canonical = TRAIN_ALIASES.get(key.lower(), key)
        if canonical not in available or canonical in controlled or canonical in training:
            raise ValueError(f"Unsupported or campaign-controlled training option: {key}")
        training[canonical] = value
    if "curation_sha256" in manifest:
        weights = read_json(dataset / "weights.json")["config_weights"]
        if (digest_file(dataset / "weights.json") != manifest["source_sha256"]["weights.json"]
                or weights != manifest["config_weights"]
                or training.setdefault("config_weights", weights) != weights):
            raise ValueError("Training weights differ from the reviewed snapshot")
    if stress and not 0 < float(training.get("stress_weight", 10)) < math.inf:
        raise ValueError("A stress campaign requires a positive stress_weight")
    if parent_path is None and training.get("reference_energies") is None:
        raise ValueError("Supply training.reference_energies for independent scratch training")
    baseline, initial_models = [], {}
    parent_info = {}
    if parent_path is not None:
        if training.get("foundation_head") is not None:
            raise ValueError("Parent committee determines the source head")
        parent, initial_models = _finetune_parent(parent_path, manifest, dataset, seeds, head)
        baseline = parent["models"]
        parent_info = {"parent_committee": str(Path(parent_path).resolve()),
                       "parent_committee_sha256": digest_file(parent_path)}
    elif baseline_path is not None:
        selection = read_json(baseline_path)
        params = selection["parameters"]
        if params["dataset_type"] != head and not (
            params["dataset_type"].lower() == head.lower() == "default"
        ):
            raise ValueError("Baseline head must match the candidate committee head")
        baseline = [{"model_path": path, "sha256": value} for path, value in
                    selection["model_sha256"].items()]
        if len({row["sha256"] for row in baseline}) < 2:
            raise ValueError("Baseline requires at least two models")
        verify_model_records(baseline)
    if training.get("property_targets_file"):
        parent_info["property_targets_sha256"] = digest_file(
            training["property_targets_file"]
        )
    gate = None
    if "property_gate" in config:
        from .properties import PropertyGate

        gate = PropertyGate(config["property_gate"], dataset, manifest)
        if not has_baseline and any(
            p.role == "guard" or {"max_increase", "max_regression_fraction"} & p.row.keys()
            for p in gate.probes
        ):
            raise ValueError("Regression checks require a baseline committee")
    quality = config.get("reliability")
    if quality is not None:
        from .reliability import quality_limits

        quality_limits(quality, read_reference(dataset / "validation.extxyz"), stress)
    identity = digest({"dataset": digest_file(dataset / "dataset.json"), "config": config,
                       "baseline": baseline, "version": 1, **parent_info})
    if validate_only:
        return None
    from canvas.train.engine import TrainEngine

    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "training_state.json"
    if state_path.exists():
        state = read_json(state_path)
        if state["identity"] != identity:
            raise ValueError("Training output belongs to a different dataset or configuration")
    else:
        if any(output.iterdir()):
            raise ValueError("A new training directory must be empty")
        state = {"identity": identity, "members": []}
        atomic_dump_json(state, state_path)
    records = state["members"]
    # A saved member occupies one requested seed in order. File checksums alone
    # cannot authenticate a missing/swapped seed or an extra completed member.
    if (not isinstance(records, list) or len(records) > len(seeds)
            or any(not isinstance(row, dict) or type(row.get("seed")) is not int
                   or row["seed"] != seeds[index]
                   for index, row in enumerate(records))):
        raise ValueError(
            "Training state members do not match the requested seed prefix"
        )
    verify_model_records(records)
    completed = output / "validation.json"
    if completed.exists():
        if len(records) != len(seeds):
            raise ValueError(
                "Completed validation requires every requested committee member"
            )
        report = read_json(completed)
        if report["identity"] != identity or report["models"] != records:
            raise ValueError("Validation report and training state do not match")
        if gate:
            audit = report.get("property_gate", {})
            if (not audit or audit.get("accepted") != (not audit.get("violations"))
                    or report["accepted"] != (not report["violations"])
                    or (report["accepted"] and not audit["accepted"])):
                raise ValueError("Inconsistent property gate in saved validation")
        if verify_export and report["accepted"]:
            deployment_evidence(output, report)
            if any(c["status"] != "passed" for c in report["deployment"]):
                raise ValueError("Cannot resume promotion after failed deployment")
        _commit_acceptance(output, report)
        return report
    references = read_reference(dataset / "validation.extxyz")
    options = {"dataset_type": head, "device": training.get("compute_device", "cpu"),
               "dtype": training.get("tensor_dtype", "float32")}
    if calibrate:
        from .energy_calibration import calibrate_member, calibration_element

        train_references = read_reference(dataset / "train.extxyz")
        element = calibration_element(train_references, references)
    for index, seed in enumerate(seeds[len(records):], start=len(records)):
        member = output / f"member_{index:02d}"
        member.mkdir(exist_ok=True)
        attempt_index = 0
        while (member / f"attempt_{attempt_index:02d}").exists():
            attempt_index += 1
        attempt = member / f"attempt_{attempt_index:02d}"
        params = dict(training, potential_type="mace", train_file=dataset / "train.extxyz",
                      valid_file=dataset / "validation.extxyz", auto_split=False,
                      output_dir=attempt, output_prefix="member", random_seed=seed,
                      resume_calc=False, compute_stress=stress,
                      energy_key="REF_energy", forces_key="REF_forces")
        source = initial_models.get(seed)
        if source is not None:
            verify_model_records([source])
            params["potential_path"] = Path(source["trainable_model_path"])
        result = TrainEngine(params=params).run()
        model_path = Path(result.deployed_model_path).resolve()
        if attempt.resolve() not in model_path.parents:
            raise ValueError("TrainEngine returned a model outside its attempt directory")
        record = {"seed": seed, "model_path": str(model_path), "sha256": digest_file(model_path)}
        trainable = getattr(result, "metadata", {}).get("trainable_model_path")
        if trainable is not None:
            trainable = Path(trainable).resolve()
            if attempt.resolve() not in trainable.parents:
                raise ValueError("TrainEngine returned a trainable model outside its attempt directory")
            record.update(trainable_model_path=str(trainable), trainable_sha256=digest_file(trainable))
        elif source is not None:
            raise ValueError("Fine-tuning did not publish a trainable model")
        if source is not None:
            record["initialized_from"] = {"path": source["trainable_model_path"],
                                          "sha256": source["trainable_sha256"]}
        if any(record["sha256"] == previous.get("energy_calibration", {}).get(
                "source_sha256", previous["sha256"]) for previous in records):
            raise ValueError("Training produced duplicate committee model contents")
        if calibrate:
            record = calibrate_member(record, train_references, references, element, options)
            record["energy_calibration"]["train_sha256"] = manifest["files"]["train"]
            if any(record["sha256"] == previous["sha256"] for previous in records):
                raise ValueError("Calibration produced duplicate committee model contents")
        records.append(record)
        atomic_dump_json(state, state_path)

    def load(rows):
        return [_load_model(r["model_path"], **options) for r in rows]

    # Keep the loaded committees only for the optional physical checks.
    candidate_models = load(records) if gate else None
    baseline_models = load(baseline) if gate else None

    def evaluate(rows, frames, capture=None):
        if gate:
            members = candidate_models if rows is records else baseline_models
        else:
            members = load(rows)
        return _evaluate(members, frames, stress=stress, residuals=capture)

    residuals = [] if quality else None
    candidate_metrics = evaluate(records, references, residuals)
    baseline_metrics = evaluate(baseline, references)
    gates = dict(limits)
    if baseline_metrics:
        for key in gates:
            baseline_worst = max(row[key] for row in baseline_metrics)
            gates[key] = min(gates[key], baseline_worst * (1 + regression[key]))
    violations = [{"member": i, "metric": name, "value": row[name], "limit": gates[name]}
                  for i, row in enumerate(candidate_metrics) for name in sorted(gates)
                  if row[name] > gates[name]]
    if quality:
        checks = quality_limits(quality, references, stress, residuals)
        violations.extend(c for c in checks if not c["passed"])
    report = {"schema_version": 1, "identity": identity, "accepted": not violations,
              "dataset_manifest": str(dataset / "dataset.json"), "dataset_type": head,
              "models": records, "metrics": candidate_metrics, "baseline_metrics": baseline_metrics,
              "limits": gates, "violations": violations,
              "units": {"energy_rmse": "eV/atom", "force_rmse": "eV/Angstrom"}}
    if stress:
        report["units"]["stress_rmse"] = "eV/Angstrom^3"
    if gate:
        audit = gate.compare(candidate_models, baseline_models)
        violations.extend(audit["violations"])
        report.update(property_gate=audit, accepted=not violations)
    if quality:
        report["reliability"] = checks
    if verify_export and report["accepted"]:
        from canvas.validation.deployment import verify_member

        checks = []
        for i, row in enumerate(records):
            check = verify_member(
                row, references[0].structure, options, output / f"deployment_{i:02d}"
            )
            checks.append(check)
            if check["status"] != "passed":
                violations.append({"member": i, "metric": "deployment_parity"})
        report.update(deployment=checks, accepted=not violations)
    if report_test:
        frozen = read_reference(dataset / "test.extxyz")
        if digest_file(dataset / "test.extxyz") != manifest["files"]["test"]:
            raise ValueError("Frozen test split changed during evaluation")
        report["test_monitor"] = {
            "sha256": manifest["files"]["test"], "frames": len(frozen),
            "metrics": evaluate(records, frozen),
            "baseline_metrics": evaluate(baseline, frozen),
            "used_for_acceptance": False,
        }
    report["dataset_sha256"] = digest_file(dataset / "dataset.json")
    if parent_info:
        report.update(parent_info)
    atomic_dump_json(report, completed)
    _commit_acceptance(output, report)
    return report


def deployment_evidence(output, report):
    """Bind fresh-process checks to the exact member order before promotion."""
    checks = report.get("deployment", [])
    if len(checks) != len(report["models"]):
        raise ValueError("Missing committee deployment checks")
    files = []
    for i, (check, model) in enumerate(zip(checks, report["models"])):
        folder = output / f"deployment_{i:02d}"
        if (check != read_json(folder / "checks.json")
                or check["sha256"] != model["sha256"]):
            raise ValueError("Deployment evidence differs from candidate model")
        files.extend(folder / name for name in (
            "checks.json", "source.json", "probe.json", "worker.json",
            "reference.npz", "worker.npz",
        ))
    return files


def _commit_acceptance(output, report):
    if report["accepted"]:
        fields = ("schema_version", "identity", "accepted", "models", "dataset_type",
                  "dataset_manifest", "dataset_sha256")
        atomic_dump_json({key: report[key] for key in fields if key in report},
                         output / "accepted_models.json")


def review_updates(initial, updates, limits, holdout_id):
    """Audit promotion on validation errors without leaking external test data.

    Each limits entry is the maximum fractional regression for one validation
    observable. The test set is immutable and never selects the winner.
    Costs count attempted labels and model evaluations, even on rejection.
    """
    if (not holdout_id or not limits or any(
            not math.isfinite(v) or v < 0 for v in limits.values())):
        raise ValueError("Supply an independent test ID and finite regression limits")
    seen, history, labels = set(), [], set()
    accepted = None
    for row in [initial, *updates]:
        model = row["model"]
        if not model or model in seen or row["holdout_id"] != holdout_id:
            raise ValueError("Repeated model or changed external evaluation set")
        seen.add(model)
        for field in ("validation", "test"):
            scores = row[field]
            required = limits.keys() if field == "validation" else initial["test"].keys()
            if not scores or scores.keys() != required or any(
                    not math.isfinite(v) or v < 0 for v in scores.values()):
                raise ValueError("Missing or invalid property errors")
        costs = row["costs"]
        if any(type(v) is not int or v < 0 for v in costs.values()):
            raise ValueError("Costs must be nonnegative integers")
        additions = set(row["label_ids"])
        if labels & additions or len(additions) != len(row["label_ids"]):
            raise ValueError("Repeated label on continuation")
        labels.update(additions)
        failures = [] if accepted is None else [
            name for name, tol in limits.items()
            if row["validation"][name] > accepted["validation"][name]*(1+tol)]
        if not failures:
            accepted = row
        history.append(dict(candidate=model, deployed=accepted["model"],
                            rejected_properties=failures, test=row["test"],
                            cost=costs, labels_total=len(labels)))
    return dict(holdout_id=holdout_id, deployed=accepted["model"], history=history)
