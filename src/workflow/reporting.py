"""Portable execution/candidate tables and read-only workflow status inspection."""

from collections import Counter
import csv
import io
import json
from pathlib import Path

import numpy as np

from canvas.workflow.artifacts import atomic_write, load_artifact, save_artifact


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is float and not np.isfinite(value):
        return None
    return value if value is None or type(value) in (bool, str, int, float) else None


def scalar_metrics(value, prefix="", depth=0):
    """Expose small named scalar results without flattening trajectories or cells."""
    if depth > 3 or not isinstance(value, dict):
        return {}
    result = {}
    for key, item in value.items():
        if key.startswith("_") or key in (
            "structure",
            "candidate",
            "records",
            "params",
        ):
            continue
        name = f"{prefix}.{key}" if prefix else key
        if item is None or isinstance(item, (bool, str, int, float, np.generic)):
            result[name] = _scalar(item)
        elif isinstance(item, dict):
            result.update(scalar_metrics(item, name, depth + 1))
    return result


def candidate_table(envelope):
    """Produce flat, unit-labelled rows while preserving failures and exclusions."""
    rows = []
    for record in envelope.get("records", []):
        candidate = record.get("candidate") or {}
        row = {
            key: _scalar(record.get(key))
            for key in (
                "candidate_id",
                "input_index",
                "status",
                "selection_status",
                "group",
                "rank",
                "selection_rank",
                "delta_ev_per_atom",
                "sort_by",
                "duplicate_of",
                "error",
                "state_file",
                "input_structure_sha256",
            )
        }
        row["selection_reasons"] = "; ".join(record.get("selection_reasons", []))
        row["selection_notes"] = "; ".join(record.get("selection_notes", []))
        row["converged"] = _scalar(candidate.get("converged"))
        row["num_atoms"] = candidate.get("num_atoms")
        row["geometry_sha256"] = candidate.get("geometry_sha256")
        row.update(
            {key: _scalar(value) for key, value in candidate.get("metrics", {}).items()}
        )
        row["properties"] = scalar_metrics(record.get("outputs", {}))
        rows.append(row)
    return rows


def _csv_file(path, rows):
    """Write CSV atomically, keeping missing quantities empty instead of zero."""
    fields = sorted({key for row in rows for key in row}) or ["status"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: (
                    json.dumps(value, sort_keys=True, allow_nan=False)
                    if isinstance(value, (dict, list))
                    else value
                )
                for key, value in row.items()
            }
        )
    target = Path(path)
    temporary = target.with_name("." + target.name + ".tmp")
    temporary.write_text(stream.getvalue(), encoding="utf-8")
    temporary.replace(target)


def write_candidate_report(directory, envelope):
    """Persist full recovery evidence and compact standard JSON/CSV reports."""
    directory = Path(directory)
    save_artifact(directory / "candidate_records.json", {"records": envelope})
    rows = candidate_table(envelope)
    atomic_write(
        directory / "candidate_report.json",
        {
            "report_version": "1.0",
            "rows": rows,
            "statistics": dict(Counter(row["status"] for row in rows)),
        },
    )
    _csv_file(directory / "candidate_report.csv", rows)


def write_summary(directory, state):
    """Collect immutable results and per-candidate provenance into one run table."""
    directory = Path(directory)
    nodes, candidates = [], []
    for name, record in state["nodes"].items():
        row = {
            "node": name,
            **{
                key: _scalar(record.get(key))
                for key in (
                    "status",
                    "error",
                    "skip_reason",
                    "reused",
                    "plot_replay_required",
                    "started_at",
                    "finished_at",
                    "work_directory",
                    "artifact_file",
                    "partial_failures",
                )
            },
        }
        outputs = {}
        if record.get("status") == "succeeded" and record.get("artifact_file"):
            try:
                outputs = load_artifact(
                    record["artifact_file"], record["artifact_sha256"]
                )
                row["metrics"] = scalar_metrics(outputs)
            except (OSError, ValueError, KeyError) as exc:
                row["report_error"] = str(exc)
        envelope = outputs.get("records")
        evidence = (
            Path(record.get("work_directory", directory / "__none__"))
            / "candidate_records.json"
        )
        if envelope is None and evidence.is_file():
            try:
                envelope = load_artifact(evidence)["records"]
            except (OSError, ValueError, KeyError) as exc:
                row["report_error"] = str(exc)
        if (
            isinstance(envelope, dict)
            and envelope.get("candidate_records_version") == "1.0"
        ):
            candidates.extend(
                {"node": name, **item} for item in candidate_table(envelope)
            )
        nodes.append(row)
    report = {
        "summary_version": "1.0",
        "success": state.get("success", False),
        "error": state.get("error"),
        "nodes": nodes,
        "candidates": candidates,
    }
    atomic_write(directory / "summary.json", report)
    _csv_file(
        directory / "summary.csv",
        [{"entity": "node", **row} for row in nodes]
        + [{"entity": "candidate", **row} for row in candidates],
    )
    return {
        "json": str(directory / "summary.json"),
        "csv": str(directory / "summary.csv"),
    }


def state_path(path):
    """Resolve a run directory, state file or original JSON without loading models."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        return path / "workflow_state.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("workflow_version"):
        return (
            path.parent
            / value.get("output_directory", "workflow_output")
            / "workflow_state.json"
        ).resolve()
    if value.get("workflow_state_version") != "1.0":
        raise ValueError("Expected a workflow manifest, state file or run directory")
    return path


def inspect_status(path):
    """Read current atomic checkpoints, including nested and mapped item states."""
    path = state_path(path)
    state = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    candidate_counts = {}

    def visit(current, prefix="", depth=0):
        if depth > 32:
            raise ValueError("Status nesting exceeds limit")
        for name, record in current.get("nodes", {}).items():
            full_name = f"{prefix}/{name}" if prefix else name
            rows.append(
                {
                    "node": full_name,
                    **{
                        key: record.get(key)
                        for key in (
                            "status",
                            "error",
                            "skip_reason",
                            "reused",
                            "plot_replay_required",
                            "partial_failures",
                            "started_at",
                            "finished_at",
                        )
                    },
                }
            )
            if record.get("map_statistics") is not None:
                candidate_counts[full_name] = record["map_statistics"]
            directory = record.get("work_directory")
            if not directory:
                continue
            for kind in ("map", "workflow"):
                child = Path(directory) / kind / "workflow_state.json"
                if child.is_file():
                    visit(
                        json.loads(child.read_text(encoding="utf-8")),
                        full_name,
                        depth + 1,
                    )

    visit(state)
    return {
        "state_file": str(path),
        "success": state.get("success", False),
        "error": state.get("error"),
        "nodes": rows,
        "counts": dict(Counter(row["status"] for row in rows)),
        "candidate_counts": candidate_counts,
    }
