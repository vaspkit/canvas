"""Interpret saved Slurm accounting without submitting or changing jobs."""

import csv
import hashlib
import io
import re

from .artifacts import open_registered


def slurm_status(root, file, job_id, sha256=None):
    """Look up the exact parent job in a saved sacct pipe-delimited export."""
    if not re.fullmatch(r"[0-9]+(?:_[0-9]+|\+[0-9]+)?", job_id):
        raise ValueError("Specify an exact Slurm parent or array task ID.")
    data = open_registered(root, file, 2 * 1024 * 1024)
    actual = hashlib.sha256(data).hexdigest()
    if sha256 is not None and actual != sha256:
        raise ValueError("Slurm snapshot checksum differs.")
    rows = csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="|")
    required = {"JobID", "State", "Elapsed", "ExitCode"}
    if not required.issubset(rows.fieldnames or ()):
        raise ValueError("Export sacct fields JobID, State, Elapsed and ExitCode.")
    matches = [row for row in rows if row["JobID"] == job_id]
    if len(matches) != 1:
        raise ValueError("The snapshot must contain exactly one matching job row.")
    row = matches[0]
    state = ((row.get("State") or "").split() or ["UNKNOWN"])[0].rstrip("+")
    exit_code = row["ExitCode"]
    if not re.fullmatch(r"[0-9]+:[0-9]+", exit_code or ""):
        raise ValueError("Slurm ExitCode must contain an exit status and signal.")
    mapping = {
        "PENDING": "queued", "RUNNING": "running", "COMPLETING": "running",
        "COMPLETED": "succeeded" if exit_code == "0:0" else "failed",
        "CANCELLED": "cancelled", "FAILED": "failed", "TIMEOUT": "failed",
        "OUT_OF_MEMORY": "failed", "NODE_FAIL": "interrupted", "PREEMPTED": "interrupted",
    }
    return {
        "status": "reported", "job_status": mapping.get(state, "unknown"), "slurm_state": state,
        "job_id": job_id, "exit_code": exit_code, "elapsed": row["Elapsed"],
        "file": str(file.relative_to(root)), "sha256": actual,
        "scope": "Saved Slurm accounting snapshot",
    }
