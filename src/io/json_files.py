"""Strict JSON reading and atomic publication shared by request adapters."""

import hashlib
import json
import math
import os
from pathlib import Path
import uuid


def digest_file(path):
    """Hash file contents in bounded chunks."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _finite_configuration(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite_configuration(item)
    elif isinstance(value, list):
        for item in value:
            _finite_configuration(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Workflow configuration values must be finite")


def strict_json_loads(text):
    """Parse JSON with duplicate-key and nonfinite-value rejection."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Non-standard JSON constant: {value}")

    result = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    _finite_configuration(result)
    return result


def read_json(path):
    """Read strict UTF-8 JSON from disk."""
    return strict_json_loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path, value):
    """Publish complete JSON atomically in the same filesystem directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
