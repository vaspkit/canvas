"""Provenance and reuse checks for completed local MCP calculations."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

from canvas.workflow.artifacts import atomic_write, digest_file
from canvas.workflow.checkpoint import source_digest
from canvas.workflow.schema import strict_json_loads

from .artifacts import open_registered


def implementation():
    """Identify installed source and numerical dependencies conservatively."""
    packages = {}
    for name in ("numpy", "scipy", "spglib", "torch", "e3nn", "mace-torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    package_root = Path(__file__).resolve().parents[1]
    native = {str(path.relative_to(package_root)): digest_file(path)
              for path in sorted(package_root.rglob("*.c"))}
    return {"source": source_digest(), "native_source": native, "packages": packages,
            "python": platform.python_version(), "platform": platform.platform()}


def _result_paths(receipt, result):
    return [str(receipt), *(entry["path"] for entry in result.get("artifacts", []))]


def register(root, receipt, result):
    """Save an immutable signature after the successful result is published."""
    from .jobs import input_snapshot

    if result["status"] != "succeeded":
        return
    try:
        files = input_snapshot(root, _result_paths(receipt, result))
    except (OSError, ValueError, KeyError):
        # A completed result can still be read if its attachments are unavailable.
        files = None
    atomic_write(receipt.with_name("reuse.json"), {"files": files})


def inspect(root, receipt, *, candidate_identity=None):
    """Explain which provenance checks permit an exact local result to be reused."""
    from .jobs import input_snapshot

    def read(name):
        return strict_json_loads(open_registered(
            root, receipt.with_name(name), 8 * 1024 * 1024,
        ))

    try:
        record = read("request.json")
        result = read("result.json")
    except FileNotFoundError:
        return {"eligible": False, "reasons": ["result_or_request_unavailable"]}
    reasons = []
    if candidate_identity is not None and record["identity"] != candidate_identity:
        reasons.append("request_or_workdir_changed")
    if result["status"] != "succeeded":
        reasons.append("execution_incomplete")
    if "implementation" not in record or "input_snapshot" not in record:
        reasons.append("legacy_provenance_unavailable")
    else:
        if record["implementation"] != implementation():
            reasons.append("implementation_or_runtime_changed")
        snapshot = record["input_snapshot"]
        try:
            if input_snapshot(root, snapshot) != snapshot:
                reasons.append("input_changed")
        except (OSError, ValueError):
            reasons.append("input_missing_or_unavailable")
        files = None
        try:
            files = read("reuse.json")["files"]
            if not files or input_snapshot(root, files) != files:
                reasons.append("result_or_artifact_changed")
        except (OSError, ValueError):
            reasons.append("result_or_artifact_missing_or_unavailable")
    return {
        "eligible": not reasons, "reasons": reasons,
        "status": result["status"], "operation": result.get("operation"),
        "request": record["request"], "workdir": record["workdir"],
        "resume": record.get("resume", False),
        "inputs": record.get("input_snapshot"),
        "receipt_sha256": hashlib.sha256(
            open_registered(root, receipt, 8 * 1024 * 1024)
        ).hexdigest(),
    }
