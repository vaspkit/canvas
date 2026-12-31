"""Read-only verification of recorded campaign decisions using frozen labels."""

from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee, verify_model_records
from .engine import _load_model
from .labeling import _geometry_key, read_reference, verify_dataset
from .training import _evaluate, deployment_evidence, regression_limits

ATOL = 1e-10
RTOL = 1e-8
METRICS = ("energy_rmse", "force_rmse")


def _match(a, b, label):
    if len(a) != len(b) or any(
        not np.isclose(x[key], y[key], atol=ATOL, rtol=RTOL)
        for x, y in zip(a, b) for key in x
    ):
        raise ValueError(f"{label} differs from the archived numerical evidence")


def audit_campaign(request_file, state_file, *, batch_size=8, timings=False,
                   original_root=None):
    """Recompute validation gates and test errors without activating a committee."""
    request_file, state_file = Path(request_file), Path(state_file)
    request = read_json(request_file)
    if request.get("command") != "campaign":
        raise ValueError("Supply the original campaign request")
    settings = request["parameters"]["settings"]
    archive_root = Path(original_root) if original_root is not None else None
    if archive_root is not None and not archive_root.is_absolute():
        raise ValueError("original_root must be the original absolute campaign archive root")

    def relocated(value):
        path = Path(value)
        if archive_root is not None and path.is_relative_to(archive_root):
            path = request_file.parent / path.relative_to(archive_root)
        return path.resolve()

    training = settings["training"]
    state = read_json(state_file)
    if not 1 <= len(state["rounds"]) <= min(settings["max_rounds"], 32):
        raise ValueError("Supply one to 32 recorded campaign rounds")
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("Use a batch_size between 1 and 64")
    folder = state_file.parent.resolve()
    if "production" in settings:
        from canvas.workflow.artifacts import digest

        if state.pop("checksum", None) != digest(state):
            raise ValueError("Production state checksum mismatch")
        training = dict(training, report_test_metrics=True)
        state["artifacts"] = {}
        for seg in state["segments"]:
            for key in ("committee", "risk", "calibration"):
                if seg.get(key) and digest_file(relocated(seg[key])) != seg[key + "_sha256"]:
                    raise ValueError("Production artifact mismatch")
        for i, row in enumerate(state["rounds"]):
            child = relocated(row["child"])
            if (child != folder.resolve() / f"stage_{i:03d}/learning/campaign.json"
                    or digest_file(child) != row["child_sha256"]):
                raise ValueError("Production child mismatch")
            receipt = read_json(child)
            if receipt["rounds"] != [{k: v for k, v in row.items()
                                      if k not in ("child", "child_sha256")}]:
                raise ValueError("Production training decision mismatch")
            prefix = child.parent.relative_to(folder.resolve())
            row["validation"] = str(prefix / row["validation"])
            state["artifacts"].update(
                {str(prefix / k): v for k, v in receipt["artifacts"].items()}
            )
            state["dataset"] = receipt["dataset"]
    for name, checksum in state["artifacts"].items():
        path = (folder / name).resolve()
        if folder.resolve() not in path.parents or digest_file(path) != checksum:
            raise ValueError(f"Campaign artifact checksum mismatch: {name}")
    parent_path = (request_file.parent / settings["initial_committee"]).resolve()
    parent = read_accepted_committee(parent_path, resolve=relocated)
    previous_dataset = relocated(parent["dataset_manifest"]).parent
    initial = verify_dataset(previous_dataset)
    stress = initial["require_stress"]
    names = METRICS + (("stress_rmse",) if stress else ())
    splits = {name: initial["files"][name] for name in ("validation", "test", "calibration")
              if name in initial["files"]}
    archive = None
    if settings.get("archive"):
        from .campaign import _read_archive

        spec = settings["archive"]
        archive, _ = _read_archive(
            relocated(request_file.parent / spec["labels"]),
            relocated(request_file.parent / spec["provenance"]),
            initial, set(),
        )
    load_times = []
    loaded = {}
    rows = []
    labels = Counter()

    def load(records, options):
        models = []
        for item in records:
            key = (item["sha256"], *options.values())
            if key not in loaded:
                start = perf_counter()
                loaded[key] = _load_model(relocated(item["model_path"]), **options)
                load_times.append(perf_counter() - start)
            models.append(loaded[key])
        return models

    def evaluate(models, references):
        return _evaluate(models, references, batch_size=batch_size, stress=stress)

    for number, row in enumerate(state["rounds"], 1):
        path = folder / row["validation"]
        report = read_json(path)
        if "sampling" in settings:
            sample = row["sampling"]
            trajectory = path.parent.parent / "selection/exploration.extxyz"
            if (sample["committee_sha256"] != digest_file(parent_path)
                    or sample["driver_sha256"] != parent["models"][0]["sha256"]
                    or sample["trajectory_sha256"] != digest_file(trajectory)):
                raise ValueError("Round sampling lineage differs")
        data_path = relocated(report["dataset_manifest"])
        manifest = verify_dataset(data_path.parent)
        if (report["dataset_sha256"] != digest_file(data_path)
                or any(manifest["files"][name] != value for name, value in splits.items())
                or manifest["reference_method"] != initial["reference_method"]
                or manifest["units"] != initial["units"]):
            raise ValueError("Campaign dataset or held-out controls changed")
        archived_labels = path.parent.parent / "labels/labels.extxyz"
        label_digest = digest_file(archived_labels)
        if (label_digest != manifest["source_sha256"]["labels"]
                or label_digest != row.get("label_sha256", label_digest)):
            raise ValueError("Round label fingerprint differs")
        origin = row.get("label_origin")
        if archive is not None:
            from .labeling import _same_geometry

            selected = read_reference(archived_labels)
            for ref in selected:
                old = archive.get(_geometry_key(ref.structure))
                if (old is None or not _same_geometry(old.structure, ref.structure)
                        or old.energy != ref.energy or not np.array_equal(old.forces, ref.forces)
                        or not np.array_equal(old.stress, ref.stress)):
                    raise ValueError("Round labels differ from the configured archive")
            if len(selected) != row["count"]:
                raise ValueError("Round label frame count differs")
            origin = origin or "configured_archive_verified"
        if report.get("parent_committee") and (
            relocated(report["parent_committee"]) != parent_path
            or report.get("parent_committee_sha256") != digest_file(parent_path)
        ):
            raise ValueError("Round does not come from the retained parent committee")
        if digest_file(previous_dataset / "train.extxyz") != manifest["source_sha256"]["train"]:
            raise ValueError("Round does not extend the preceding dataset")
        train = read_reference(data_path.parent / "train.extxyz")
        validation = read_reference(data_path.parent / "validation.extxyz")
        test = read_reference(data_path.parent / "test.extxyz")
        def keys(references):
            return {_geometry_key(ref.structure) for ref in references}
        old_count = len(read_reference(previous_dataset / "train.extxyz"))
        if (keys(train) & (keys(validation) | keys(test)) or keys(validation) & keys(test)
                or len(train) != old_count + row["count"]):
            raise ValueError("Held-out overlap or inconsistent training increment")
        if (report["dataset_type"].casefold() != parent["dataset_type"].casefold()
                or [m["seed"] for m in report["models"]] != training["seeds"]):
            raise ValueError("Round model seeds or prediction head differ")
        verify_model_records(report["models"], resolve=relocated)
        options = dict(dataset_type=report["dataset_type"], device="cpu",
                       dtype=training["training"].get("tensor_dtype", "float32"))
        baseline = load(parent["models"], options)
        models = load(report["models"], options)
        parent_metrics = evaluate(baseline, validation)
        residuals = [] if training.get("reliability") else None
        metrics = _evaluate(models, validation, batch_size=batch_size,
                            stress=stress, residuals=residuals)
        _match(parent_metrics, report["baseline_metrics"], "Parent validation")
        _match(metrics, report["metrics"], "Candidate validation")
        gates = {
            name: min(training["limits"][name],
                      max(m[name] for m in report["baseline_metrics"])
                      * (1 + regression_limits(training["max_regression_fraction"], stress=stress)[name]))
            for name in names
        }
        _match([gates], [report["limits"]], "Validation gate")
        decision = all(m[key] <= gates[key] for m in metrics for key in names)
        if residuals is not None:
            from .reliability import quality_limits

            checks = quality_limits(training["reliability"], validation, stress, residuals)
            for c, saved in zip(checks, report["reliability"], strict=True):
                if (c["metric"] != saved["metric"] or c["limit"] != saved["limit"]
                        or c["passed"] != saved["passed"]
                        or not np.allclose(c["values"],saved["values"],rtol=RTOL,atol=ATOL)):
                    raise ValueError("Reliability checks differ from validation")
            decision = decision and all(c["passed"] for c in checks)
        if decision and ("sampling" in settings or training.get("verify_deployment")):
            deployment_evidence(path.parent, report)
            decision = all(c["status"] == "passed" for c in report["deployment"])
        if decision is not report["accepted"] or decision is not row["accepted"]:
            raise ValueError("Recorded committee decision does not follow its gates")
        before = [item["sha256"] for item in parent["models"]]
        if decision:
            parent_path = path.with_name("accepted_models.json")
            parent = read_accepted_committee(parent_path, resolve=relocated)
            if parent["models"] != report["models"] or parent["dataset_sha256"] != report["dataset_sha256"]:
                raise ValueError("Published committee differs from the validated candidate")
        elif path.with_name("accepted_models.json").exists():
            raise ValueError("A rejected round must not publish a candidate committee")
        test_parent = evaluate(baseline, test)
        test_candidate = evaluate(models, test)
        if "sampling" in settings or training.get("report_test_metrics"):
            monitor = report["test_monitor"]
            if (monitor["sha256"] != splits["test"] or monitor["frames"] != len(test)
                    or monitor["used_for_acceptance"] is not False):
                raise ValueError("Invalid independent test monitor")
            _match(test_parent, monitor["baseline_metrics"], "Parent test")
            _match(test_candidate, monitor["metrics"], "Candidate test")
        profile = None
        if timings:
            elapsed = {1: [], batch_size: []}
            for size in elapsed:
                _evaluate(models, validation, batch_size=size, stress=stress)
            for _ in range(5):
                for size in elapsed:
                    start = perf_counter()
                    result = _evaluate(models, validation, batch_size=size, stress=stress)
                    elapsed[size].append(perf_counter() - start)
                    _match(result, metrics, "Serial and batched validation")
            from resource import RUSAGE_SELF, getrusage

            profile = {"samples_s": elapsed, "median_s": {k: median(v) for k, v in elapsed.items()},
                       "batch_size": batch_size, "validation_models": len(models),
                       "validation_frames": len(validation),
                       "peak_worker_rss_os_units": getrusage(RUSAGE_SELF).ru_maxrss}
        labels[origin or "unknown"] += row["count"]
        rows.append({
            "round": number, "accepted": decision, "limits": gates,
            "label_origin": origin, "label_sha256": label_digest,
            "train_before": old_count, "train_after": len(train),
            "parent": before, "candidate": [item["sha256"] for item in report["models"]],
            "retained": [item["sha256"] for item in parent["models"]],
            "parent_validation": parent_metrics, "candidate_validation": metrics,
            "parent_test": test_parent, "candidate_test": test_candidate,
            "profile": profile,
        })
        previous_dataset = data_path.parent
    ledger = state.get("label_ledger")
    ledger_source = "recorded"
    if ledger is None and state["status"] in {
        "budget_exhausted", "max_rounds_reached", "no_progress", "converged_within_scope",
    }:
        ledger_source = "legacy_terminal_counts"
        ledger = dict(limit=settings["label_budget"], committed=state["labels_used"],
                      reserved=0, available=settings["label_budget"] - state["labels_used"])
    if ledger is None:
        raise ValueError("Incomplete campaign has no recorded label ledger")
    if (ledger["committed"] != sum(labels.values()) or ledger["committed"] != state["labels_used"]
            or ledger["limit"] != settings["label_budget"] or ledger["reserved"] < 0
            or ledger["available"] < 0
            or sum(ledger[k] for k in ("committed", "reserved", "available")) != ledger["limit"]
            or relocated(state["committee"]) != parent_path
            or relocated(state["dataset"]) != previous_dataset):
        raise ValueError("Recorded campaign ledger or retained lineage differs")
    return {"status": "verified", "campaign_status": state["status"],
            "state_sha256": digest_file(state_file), "held_out": splits, "rounds": rows,
            "label_ledger": ledger, "ledger_source": ledger_source, "label_origins": labels,
            "model_load_seconds": load_times, "absolute_tolerance": ATOL,
            "relative_tolerance": RTOL}
