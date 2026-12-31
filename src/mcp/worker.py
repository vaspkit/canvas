"""Isolated process entry point for one CANVAS MCP request."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from canvas.cli.requests import execute
from canvas.core import mpi
from canvas.core.progress import CalculationCancelled, progress_observer, report_progress

from . import preflight
from .jobs import failure_kind, input_snapshot, progress_callback


@mpi.collective
def main():
    """Keep stdout reserved for the worker result."""
    # MPICH gforker can truncate a forwarding pipe at its first non-ASCII
    # byte. Preserve Unicode request paths via JSON escapes on the reply.
    launched = mpi._launched()
    if launched:
        sys.stderr.reconfigure(encoding="ascii", errors="backslashreplace")
    arguments = json.load(sys.stdin)
    if "campaign_audit" in arguments:
        from canvas.active_learning.audit import audit_campaign

        try:
            with redirect_stdout(sys.stderr):
                result = audit_campaign(**arguments["campaign_audit"])
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            result = {"status": "failed", "error": str(error)}
        print(json.dumps(result, ensure_ascii=launched, allow_nan=False))
        return
    details = arguments.pop("details", None)
    model_check = arguments.pop("model_check", "static")
    snapshot_root = arguments.pop("snapshot_root", None)
    expected = arguments.pop("expected_inputs", None)
    attempt = arguments.pop("control_attempt", None)
    limits = arguments.pop("limits", {})
    callback = (progress_callback(
        Path(snapshot_root), Path(arguments["receipt"]), attempt,
        limits=limits, workdir=arguments["base"],
    ) if attempt is not None else None)
    inputs = []
    if details is not None or snapshot_root is not None and expected is None:
        observers = {
            "structure": preflight.structure, "task": preflight.task,
            "potential": preflight.potential, "md": preflight.md,
            "workflow": preflight.workflow,
        }

        def observe(event, *values):
            if details is not None and event in observers:
                if event == "potential":
                    preflight.potential(details, *values, model_check=model_check)
                else:
                    observers[event](details, *values)
            if event == "input_files":
                inputs.extend(values[0])

        arguments["observe"] = observe
    try:
        with redirect_stdout(sys.stderr), progress_observer(callback):
            if callback is not None:
                report_progress("starting")
            if expected is not None and input_snapshot(Path(snapshot_root), expected) != expected:
                raise ValueError("Inputs changed after submission; use a new request_id.")
            result = execute(**arguments)
            if snapshot_root is not None and expected is None:
                result["input_snapshot"] = input_snapshot(Path(snapshot_root), inputs)
    except CalculationCancelled as error:
        result = {"result_version": 2, "status": "cancelled", "error": str(error)}
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError, EOFError,
            MemoryError) as error:
        result = {"result_version": 2, "status": "failed", "error": str(error),
                  "failure_kind": failure_kind(error)}
    if details is not None:
        failed = result["status"] == "failed"
        details["checks"].append({
            "code": "NATIVE_PREFLIGHT", "state": "failed" if failed else "passed",
            "evidence": result.get("error", "Native request validation completed."),
        })
        result["preflight"] = {"scope": model_check, **details}
    print(json.dumps(result, ensure_ascii=launched, allow_nan=False))


if __name__ == "__main__":
    main()
