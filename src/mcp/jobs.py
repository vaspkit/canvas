"""Persist and supervise MCP jobs independently of the stdio connection."""

from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Thread
import time

from canvas.workflow.artifacts import atomic_write
from canvas.workflow.schema import strict_json_loads

from .artifacts import open_registered, open_workspace_file
from .sandbox import run_worker

def asynchronous(family, operation):
    """Schedule native calculations and workflow operations with input observations."""
    return (
        family in {"calculation", "md_analysis", "active_learning"} and
        operation != "active_learning.label-vasp"
    ) or operation in {"workflow", "md.concat", "replot"}


def input_snapshot(root, paths):
    """Fingerprint explicit native inputs without leaving the workspace."""
    snapshot = {}
    for path in sorted({str(Path(value)) for value in paths}):
        with open_workspace_file(root, Path(path)) as stream:
            sha = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        snapshot[path] = sha.hexdigest()
    return snapshot


def _state(location, state, status, **fields):
    """Publish a whole job record with an updated timestamp."""
    atomic_write(location, {**state, "status": status, "updated_at": time.time(), **fields})


@contextmanager
def work_directory_lease(state, directory):
    """Prevent concurrent MCP writes from the same working directory."""
    import fcntl

    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = ".work-" + hashlib.sha256(os.fsencode(directory)).hexdigest()
    root_fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with os.fdopen(os.open(name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
                               | os.O_NONBLOCK, 0o600, dir_fd=root_fd), "rb+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("A calculation already owns this working directory.") from error
            yield lock.fileno()
    finally:
        os.close(root_fd)


def submit(root, receipt, arguments, operation, inputs, *, retry_of=None,
           work_fd=None, limits=None):
    """Transfer an active lease and the approved arguments to a detached process."""
    import fcntl

    location = receipt.with_name("job.json")
    arguments = {**arguments, "snapshot_root": str(root), "expected_inputs": inputs,
                 "receipt": str(receipt), "control_attempt": 1,
                 "limits": limits or {}}
    job = {"run_id": receipt.parent.name, "operation": operation, "attempt": 1,
           "workdir": arguments["base"], "submitted_at": time.time(),
           "input_snapshot": inputs, "limits": limits or {}}
    if retry_of is not None:
        job["retry_of"] = retry_of
    with TemporaryFile(mode="w+b") as payload, (
        location.with_name("worker.lock").open("xb")
    ) as lease, location.with_name("worker.log").open("xb") as log:
        payload.write(json.dumps({"root": str(root), "arguments": arguments, "job": job},
                                 allow_nan=False).encode())
        payload.seek(0)
        fcntl.flock(lease, fcntl.LOCK_EX)
        _state(location, job, "queued")
        try:
            process = subprocess.Popen(
                [sys.executable, "-m", "canvas.mcp.jobs"], stdin=payload,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=((lease.fileno(), work_fd) if work_fd is not None
                          else (lease.fileno(),)),
            )
        except OSError as error:
            _state(location, job, "failed", error=str(error))
            raise
        Thread(target=process.wait, daemon=True).start()
    return {"run_id": job["run_id"], "operation": operation, "status": "accepted",
            "attempt": job["attempt"]}


def _read_optional(root, location):
    try:
        return strict_json_loads(open_registered(root, location, 1024 * 1024))
    except FileNotFoundError:
        return None


def progress_callback(root, receipt, attempt, *, limits=None, workdir=None):
    """Persist progress and observe only this attempt's stop request."""
    location = receipt.with_name("progress.json")
    last_write = 0.0
    last_stage = None
    checkpoint = {}
    stages = {}
    marker_path = receipt.with_name("cancel.json")
    limits = limits or {}
    start = time.monotonic()
    stop_reason = None

    def update(fields):
        nonlocal last_write, last_stage, checkpoint, stop_reason
        marker = _read_optional(root, marker_path) if marker_path.is_file() else None
        now = time.monotonic()
        if marker is not None and marker["attempt"] == attempt:
            stop_reason = stop_reason or "cancel_requested"
        elif limits.get("max_walltime_s") and now - start >= limits["max_walltime_s"]:
            stop_reason = stop_reason or "walltime_budget"
        elif limits.get("minimum_free_bytes") and (
            shutil.disk_usage(workdir).free < limits["minimum_free_bytes"]
        ):
            stop_reason = stop_reason or "insufficient_free_space"
        stopping = stop_reason is not None
        if fields.get("checkpoint_file"):
            checkpoint.pop("checkpoint_step", None)
        checkpoint.update({key: fields[key] for key in (
            "checkpoint_file", "checkpoint_step", "workflow_state", "scan_state",
        ) if fields.get(key) is not None})
        stage = fields["stage"]
        stages[stage] = fields
        at_target = any(
            key in fields and fields[key] == fields.get(target)
            for key, target in (("step", "target_step"), ("completed_pairs", "total_pairs"),
                                ("completed_rows", "total_rows"),
                                ("completed_nodes", "total_nodes"))
        )
        if (stopping or fields.get("finished") or stage != last_stage or at_target
                or now - last_write >= 0.25):
            saved = {**fields, **checkpoint, "stages": stages,
                     "attempt": attempt, "updated_at": time.time()}
            if stop_reason is not None:
                saved["stop_reason"] = stop_reason
            atomic_write(location, saved)
            last_write, last_stage = now, fields["stage"]
        return stopping

    return update


def cancel(root, receipt, attempt, authorize):
    """Request a safe stop without signaling a PID or changing terminal state."""
    state = status(root, receipt)
    if not authorize(state["operation"]):
        raise ValueError("Cancellation requires execution permission for this operation.")
    if state["attempt"] != attempt:
        raise ValueError("Cancellation attempt does not match the current run.")
    if state["status"] not in {"queued", "running", "cancel_requested"}:
        return state
    marker = receipt.with_name("cancel.json")
    if state["status"] != "cancel_requested":
        atomic_write(marker, {"attempt": attempt, "requested_at": time.time()})
    return status(root, receipt)


def status(root, receipt, *, verify_inputs=False):
    """Read durable state and detect a missing worker without trusting its PID."""
    import fcntl

    location = receipt.with_name("job.json")
    state = strict_json_loads(open_registered(root, location, 1024 * 1024))
    if state["status"] in {"queued", "running"}:
        try:
            with open_workspace_file(root, location.with_name("worker.lock")) as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Re-read in case the worker finished just before the lock was taken.
                state = strict_json_loads(open_registered(root, location, 1024 * 1024))
                if state["status"] in {"queued", "running"}:
                    try:
                        result = strict_json_loads(
                            open_registered(root, receipt, 8 * 1024 * 1024),
                        )
                    except FileNotFoundError:
                        state["status"] = "interrupted"
                    else:
                        state.update(status=result["status"], error=result.get("error"),
                                     failure_kind=result.get("failure_kind"))
        except BlockingIOError:
            pass
    state["worker_log"] = str(receipt.with_name("worker.log"))
    progress = _read_optional(root, receipt.with_name("progress.json"))
    if progress is not None and progress["attempt"] == state["attempt"]:
        state["progress"] = progress
    if state["status"] in {"queued", "running"}:
        marker = _read_optional(root, receipt.with_name("cancel.json"))
        if marker is not None and marker["attempt"] == state["attempt"]:
            state["status"] = "cancel_requested"
    if "started_at" in state and state["status"] != "interrupted":
        end = time.time() if state["status"] in {"running", "cancel_requested"} else state["updated_at"]
        state["elapsed_seconds"] = max(0.0, end - state["started_at"])
    if verify_inputs:
        expected = state["input_snapshot"]
        try:
            state["inputs_changed"] = input_snapshot(root, expected) != expected
        except (OSError, ValueError):
            state["inputs_changed"] = True
    return state


def read_log(root, receipt, start, count):
    """Read a bounded log page using stable byte offsets."""
    import base64

    with open_workspace_file(root, receipt.with_name("worker.log")) as stream:
        total = os.fstat(stream.fileno()).st_size
        if start > total:
            raise ValueError("Log offset is past the current file size.")
        stream.seek(start)
        data = stream.read(min(count, total - start))
    stop = start + len(data)
    return {"start": start, "stop": stop, "size_at_read": total,
            "next_start": stop, "encoding": "base64",
            "data": base64.b64encode(data).decode("ascii")}


def failure_kind(error):
    """Map explicit allocation and storage errors without inferring OOM kills."""
    if isinstance(error, MemoryError) or getattr(error, "errno", None) == errno.ENOMEM:
        return "out_of_memory"
    if getattr(error, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
        return "out_of_storage"
    return "worker_error"


def main():
    """Run a preflighted job and publish its final outcome and receipt."""
    payload = json.load(sys.stdin)
    arguments = payload["arguments"]
    root = Path(payload["root"])
    job = payload["job"]
    receipt = Path(arguments["receipt"])
    location = receipt.with_name("job.json")
    job["started_at"] = time.time()
    _state(location, job, "running")
    try:
        result = run_worker(arguments, root, Path(job["workdir"]), write=True)
    except (OSError, ValueError, RuntimeError) as error:
        result = {"result_version": 2, "operation": job["operation"], "status": "failed",
                  "error": str(error), "failure_kind": failure_kind(error)}
    result.setdefault("operation", job["operation"])
    if result["status"] == "cancelled":
        progress = _read_optional(root, receipt.with_name("progress.json"))
        result["data"] = {"progress": progress}
        result["stop_reason"] = (progress or {}).get("stop_reason", "cancel_requested")
        result["artifacts"] = [{"path": str(receipt.with_name("worker.log"))}]
        for field in ("checkpoint_file", "workflow_state", "scan_state"):
            evidence = progress.get(field) if progress else None
            if evidence:
                path = Path(evidence).resolve()
                if root in path.parents and path.is_file():
                    result["artifacts"].append({"path": str(path)})
    if not receipt.exists():
        atomic_write(receipt, result)
    from .history import register

    register(root, receipt, result)
    _state(location, job, result["status"], error=result.get("error"),
           **{key: result[key] for key in ("failure_kind", "stop_reason") if key in result})


if __name__ == "__main__":
    main()
