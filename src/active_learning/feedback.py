"""Measure observed force errors on the imported labels from one selection."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.core.structure import ExtXYZWriter
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json

from .labeling import _geometry_key, _same_geometry, read_reference, structure_from_frame, verify_dataset


def _property_scores(models, refs, rows, limits, lower, error):
    """Keep force selection unchanged. Report stress and energy-pair misses separately."""
    if not limits:
        return {}
    from .calibration import check_property_limits, property_calibration

    check_property_limits(limits)
    scores = property_calibration(
        models, refs, [r.structure.info for r in refs],
        dict(limits, forces=[lower, error]), 1, rows,
    )
    return {"properties": scores}


def measure_feedback(selection_dir, dataset_dir, output_file, *, force_error_threshold,
                     property_limits=None):
    """Re-evaluate only the newly labeled frames with the original committee.

    The force RMSE is computed over all Cartesian components of the difference
    between the committee mean and the reference forces, in eV/Angstrom.
    """
    from .engine import _load_model

    if (type(force_error_threshold) not in (int, float)
            or not math.isfinite(force_error_threshold) or force_error_threshold <= 0):
        raise ValueError("force_error_threshold must be positive and finite")
    directory = Path(selection_dir).resolve()
    dataset = Path(dataset_dir).resolve()
    output = Path(output_file).resolve()
    if output.exists():
        raise FileExistsError(f"Feedback output already exists: {output}")
    report_path = directory / "selection.json"
    selection_hash = digest_file(report_path)
    report = read_json(report_path)
    candidates = directory / "candidates.extxyz"
    candidate_hash = digest_file(candidates)
    manifest = verify_dataset(dataset)
    if (report.get("schema_version") != 1 or report["candidates_sha256"] != candidate_hash
            or manifest.get("source_sha256", {}).get("selection") != selection_hash
            or manifest["source_sha256"].get("candidates") != candidate_hash):
        raise ValueError("Dataset was not imported from this selection")
    selected = report["selected"]
    requested = list(read_frames(candidates))
    ids = [row["candidate_id"] for row in selected]
    if (not ids or len(set(ids)) != len(ids)
            or ids != [frame["info"].get("candidate_id") for frame in requested]):
        raise ValueError("Feedback requires a complete nonempty selection")
    if set(ids) != set(manifest["label_provenance"]):
        raise ValueError("Imported label IDs do not match the selection")
    # import_labels appends this batch in the original selection order.
    references = read_reference(
        dataset / "train.extxyz", allow_missing_energy=True
    )[-len(ids):]
    if len(references) != len(ids):
        raise ValueError("Imported labels are incomplete")
    for ref, key, frame in zip(references, ids, requested):
        if not _same_geometry(ref.structure, structure_from_frame(frame)):
            raise ValueError(f"Imported label geometry does not match candidate {key}")

    settings = report["parameters"]
    lower = settings["lower_threshold"]
    if type(lower) not in (int, float) or not math.isfinite(lower) or lower < 0:
        raise ValueError("Invalid lower_threshold in the selection report")
    checksums = report["model_sha256"]
    paths = settings["model_paths"]
    if (len(paths) < 2 or set(paths) != set(checksums)
            or len(set(checksums.values())) != len(paths)):
        raise ValueError("Feedback requires the original distinct selection models")
    for path in paths:
        if digest_file(path) != checksums[path]:
            raise ValueError(f"Selection model checksum mismatch: {path}")
    options = {key: settings[key] for key in ("dataset_type", "device", "dtype")}
    models = [_load_model(path, **options) for path in paths]
    rows = []
    for selected_frame, ref in zip(selected, references):
        disagreement, error = _force_scores(models, ref)
        rows.append({
            "candidate_id": selected_frame["candidate_id"],
            "selection_status": selected_frame["selection_status"],
            "disagreement_ev_per_angstrom": disagreement,
            "force_rmse_ev_per_angstrom": error,
            "low_disagreement_high_error": disagreement < lower and error >= force_error_threshold,
        })
    audits = [row for row in rows if row["selection_status"] == "selected_audit"]
    audit_by_strategy = {}
    for row, selected_frame in zip(rows, selected):
        if row["selection_status"] == "selected_audit":
            strategy = selected_frame.get("audit_strategy") or "unspecified"
            row["audit_strategy"] = strategy
            counts = audit_by_strategy.setdefault(strategy, {"count": 0, "hits": 0})
            counts["count"] += 1
            counts["hits"] += row["low_disagreement_high_error"]
    atomic_dump_json({
        "schema_version": 1,
        "selection_sha256": selection_hash,
        "model_sha256": checksums,
        "inference": options,
        "source_train_sha256": manifest["files"]["train"],
        "candidates": str(candidates),
        "candidates_sha256": candidate_hash,
        "lower_threshold_ev_per_angstrom": lower,
        "force_error_threshold_ev_per_angstrom": force_error_threshold,
        **_property_scores(models, references, rows, property_limits, lower,
                           force_error_threshold),
        "audit_by_strategy": audit_by_strategy,
        "audit_count": len(audits),
        "audit_hits": sum(row["low_disagreement_high_error"] for row in audits),
        "frames": rows,
    }, output)
    return output


def _read_feedback(path, *, current=None):
    """Read a verified geometry and observation pair for each historical frame."""
    path = Path(path).resolve()
    checksum = digest_file(path)
    report = read_json(path)
    if report.get("schema_version") != 1:
        raise ValueError("Unsupported feedback schema version")
    if current is not None and report.get("kind") == "current_committee_training_recheck":
        if any(report.get(key) != value for key, value in current.items()):
            raise ValueError("Refreshed feedback is stale for the current models, training data or inference settings")
    candidates = path.parent / report["candidates"]
    candidate_hash = digest_file(candidates)
    if candidate_hash != report["candidates_sha256"]:
        raise ValueError("Feedback candidate checksum mismatch")
    frames = list(read_frames(candidates))
    rows = report["frames"]
    if [row["candidate_id"] for row in rows] != [f["info"].get("candidate_id") for f in frames]:
        raise ValueError("Feedback candidate IDs do not match")
    if digest_file(candidates) != candidate_hash or digest_file(path) != checksum:
        raise ValueError("Feedback inputs changed while being read")
    return [(structure_from_frame(frame), row) for frame, row in zip(frames, rows)], checksum, report


def read_feedback_anchors(path, *, current_models=None, training_sha256=None,
                          lower_threshold=None, inference=None, with_severity=False):
    """Return verified error anchors, optionally paired with bounded error severity."""
    current = None
    if current_models is not None:
        current = {"model_sha256": current_models, "source_train_sha256": training_sha256,
                   "lower_threshold_ev_per_angstrom": lower_threshold, "inference": inference}
    entries, checksum, report = _read_feedback(path, current=current)
    flagged = [(structure, row) for structure, row in entries if row["low_disagreement_high_error"] is True]
    if not with_severity:
        return [structure for structure, _ in flagged], checksum
    threshold = report["force_error_threshold_ev_per_angstrom"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid feedback force error threshold")
    anchors = []
    for structure, row in flagged:
        error = row["force_rmse_ev_per_angstrom"]
        if type(error) not in (int, float) or not math.isfinite(error) or error < threshold:
            raise ValueError("Invalid force RMSE for a flagged feedback anchor")
        anchors.append((structure, 1.0 / (1.0 + threshold / error)))
    return anchors, checksum


def _force_scores(models, reference):
    """Return maximum atomic disagreement and Cartesian-component force RMSE."""
    from .engine import _predict_forces, force_disagreement

    predictions = _predict_forces(models, reference.structure)
    disagreement = float(force_disagreement(predictions).max())
    error = float(np.sqrt(np.mean(np.square(predictions.mean(axis=0) - reference.forces))))
    if not math.isfinite(error):
        raise ValueError("Nonfinite force error")
    return disagreement, error


def _check_thresholds(lower, error):
    if (type(lower) not in (int, float) or not math.isfinite(lower) or lower <= 0
            or type(error) not in (int, float) or not math.isfinite(error) or error <= 0):
        raise ValueError("Disagreement and force error thresholds must be finite and positive")


def refresh_feedback(feedback_paths, dataset_dir, committee_path, output_dir, *,
                     lower_threshold, force_error_threshold, device="cpu", dtype="float64",
                     property_limits=None):
    """Re-evaluate distinct historical configurations with the accepted committee.

    References come only from the current cumulative training snapshot. These
    in-sample scores update feedback priorities and are unsuitable for calibration.
    """
    from .committee import read_accepted_committee
    from .engine import _load_model

    _check_thresholds(lower_threshold, force_error_threshold)
    if not feedback_paths:
        raise ValueError("At least one feedback report is required")
    dataset = Path(dataset_dir).resolve()
    train_hash = verify_dataset(dataset)["files"]["train"]
    historical, receipts = {}, {}
    for source in feedback_paths:
        entries, checksum, _ = _read_feedback(source)
        receipts[str(Path(source).resolve())] = checksum
        for structure, row in entries:
            key = _geometry_key(structure)
            historical[key] = historical.get(key, False) or row["low_disagreement_high_error"]
    train_path = dataset / "train.extxyz"
    references = {
        _geometry_key(row.structure): row
        for row in read_reference(train_path, allow_missing_energy=True)
    }
    if digest_file(train_path) != train_hash:
        raise ValueError("Training data changed while being read")
    if historical.keys() - references.keys():
        raise ValueError("Historical feedback geometry is missing from the cumulative training set")
    committee = read_accepted_committee(committee_path)
    options = dict(dataset_type=committee["dataset_type"], device=device, dtype=dtype)
    models = [_load_model(row["model_path"], **options) for row in committee["models"]]
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Feedback output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(prefix=".feedback-", dir=output.parent) as work:
        staged = Path(work) / "feedback"
        staged.mkdir()
        candidates = staged / "candidates.extxyz"
        with ExtXYZWriter(candidates) as writer:
            for key in sorted(historical):
                ref = references[key]
                disagreement, error = _force_scores(models, ref)
                writer.write_frame(ref.structure, candidate_id=key)
                rows.append({
                    "candidate_id": key,
                    "previously_flagged": historical[key],
                    "disagreement_ev_per_angstrom": disagreement,
                    "force_rmse_ev_per_angstrom": error,
                    "low_disagreement_high_error":
                        disagreement < lower_threshold and error >= force_error_threshold,
                })
        atomic_dump_json({
            "schema_version": 1,
            "kind": "current_committee_training_recheck",
            **_property_scores(
                models, [references[key] for key in sorted(historical)], rows,
                property_limits, lower_threshold, force_error_threshold,
            ),
            "model_sha256": {row["model_path"]: row["sha256"] for row in committee["models"]},
            "inference": options,
            "feedback_sources": receipts,
            "source_train_sha256": train_hash,
            "lower_threshold_ev_per_angstrom": lower_threshold,
            "force_error_threshold_ev_per_angstrom": force_error_threshold,
            "candidates": candidates.name,
            "candidates_sha256": digest_file(candidates),
            "frames": rows,
        }, staged / "feedback.json")
        staged.rename(output)
    return output / "feedback.json"
