"""Read-only inspection of completed task receipts and their provenance."""

from pathlib import Path

from canvas.io.json_files import digest_file, read_json
from canvas.io.review import review_receipt


def evidence_for(receipt, quantity=None):
    """Trace stored fields to their checks. Never dereference a receipt path."""
    tasks = (receipt.get("data") or {}).get("tasks", [])
    rows = []
    for row in review_receipt(receipt)["tasks"]:
        i = row["index"]
        task = tasks[i] if i < len(tasks) else {}
        root = f"/data/tasks/{i}"
        names = [dict(quantity=key, pointer=f"{root}/{kind}/{key}",
                      unit=task.get("units", {}).get(key))
                 for kind in ("scalars", "arrays") for key in task.get(kind, {})
                 if quantity is None or key == quantity]
        provenance = row["provenance"]
        gaps = []
        if not names:
            gaps.append("missing_output")
        if not provenance.get("input_sha256"):
            gaps.append("unknown_input_identity")
        if not provenance.get("model_metadata_sha256"):
            gaps.append("unknown_model_identity")
        issues = row["advice"].get("issues", [])
        if row["status"] not in ("PASS", "passed") and not issues:
            gaps.append("unverified_checks")
        rows.append(dict(task=row["task"], status=row["status"],
                         fields=names, input_sha256=provenance.get("input_sha256"),
                         model_sha256=provenance.get("model_metadata_sha256"),
                         head=provenance.get("head"), gaps=gaps,
                         checks=f"{root}/scientific_diagnostic/quality",
                         review=issues, follow_up=(
                             "Inspect archived fields and input identities first."
                             if gaps else "Review stored check criteria before reuse."
                         )))
    return {"execution": receipt.get("status"), "evidence": rows,
            "scope": "stored_receipt" if rows else "unknown"}


def _local(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Expected a relative path under the index directory")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("File outside the index directory")
    return path


def query_receipts(index_file, **filters):
    """Read a portable manifest. Never execute a replay or load a model.

    Artifact digests are checked under the manifest root. A model being
    available alone cannot imply that dependencies or hardware are available.
    """
    index_file = Path(index_file).resolve()
    index = read_json(index_file)
    if index.get("receipt_index_version") != 1:
        raise ValueError("Expected receipt_index_version 1")
    keys = {"formula", "model", "pressure_gpa", "constraints", "head",
            "property_name", "unit", "status", "task", "record_id"}
    if filters.keys() - keys:
        raise ValueError("Unknown receipt query field")
    rows = []
    seen = set()
    for entry in index["receipts"]:
        file = _local(index_file.parent, entry["path"])
        if file in seen:
            raise ValueError("Duplicated receipt path")
        seen.add(file)
        if not file.is_file() or digest_file(file) != entry["sha256"]:
            raise ValueError(f"Missing or modified receipt {entry['path']}")
        receipt = read_json(file)
        dependencies = entry.get("dependencies", [])
        missing = []
        for dep in dependencies:
            path = _local(index_file.parent, dep["path"])
            if not path.is_file() or digest_file(path) != dep["sha256"]:
                missing.append(dep["path"])
        for i, evidence in enumerate(evidence_for(receipt)["evidence"]):
            record = dict(path=entry["path"], record_id=f"{entry['sha256']}:{i}",
                          sha256=entry["sha256"], task=evidence["task"],
                          formula=entry.get("formula"), model=evidence["model_sha256"],
                          head=evidence["head"], pressure_gpa=entry.get("pressure_gpa"),
                          constraints=entry.get("constraints"), status=evidence["status"],
                          receipt_readable=True, unavailable_inputs=missing,
                          replay="blocked" if missing else "unverified",
                          source="manifest conditions and recorded identities")
            for prop in evidence["fields"] or [{}]:
                candidate = dict(record, property_name=prop.get("quantity"),
                                 unit=prop.get("unit"), pointer=prop.get("pointer"))
                if all(candidate[key] == value for key, value in filters.items()):
                    rows.append(candidate)
    return rows


def build_receipt_index(root, entries):
    """Build a portable JSON document without launching jobs or writing files.

    Each input supplies path and optional formula, pressure_gpa, constraints,
    and relative dependency paths. Hash only explicitly listed local inputs.
    A missing dependency at catalog creation cannot acquire a trusted identity.
    """
    root = Path(root).resolve(strict=True)
    receipts = []
    seen = set()
    for item in entries:
        fields = dict(item)
        file = _local(root, fields.pop("path"))
        if file in seen:
            raise ValueError("Duplicated receipt path")
        seen.add(file)
        stored = read_json(file)
        if stored.get("status") != "succeeded" or not stored.get("result_version"):
            raise ValueError(f"Expected a successful versioned receipt at {file}")
        dependencies = []
        for path in fields.pop("dependencies", ()):
            source = _local(root, path)
            dependencies.append(dict(path=str(source.relative_to(root)),
                                     sha256=digest_file(source)))
        if fields.keys() - {"formula", "pressure_gpa", "constraints"}:
            raise ValueError("Unknown receipt condition")
        receipts.append(dict(path=str(file.relative_to(root)), **fields,
                             sha256=digest_file(file), dependencies=dependencies))
    return dict(receipt_index_version=1, receipts=receipts)
