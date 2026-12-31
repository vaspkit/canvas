"""Shared dispatch and file dependencies for opt-in reliability operations."""

from pathlib import Path

from canvas.io.checkpoint import sanitize_for_json
from canvas.io.json_files import strict_json_loads

from .schema import canonical_model_action


def resolve_automation(value):
    """Parse a single action. File resolution also serves request preflight."""
    if isinstance(value, str):
        value = strict_json_loads(value)
    if not isinstance(value, dict):
        raise ValueError("Expected an automation object with one supported action")
    action = canonical_model_action(value.get("action"))
    if value and action not in (
        "confidence", "targets", "extended", "lifecycle", "data_audit", "deploy",
        "physical", "error_budget", "materials", "assess", "convergence", "drift",
    ):
        raise ValueError("Expected an automation object with one supported action")
    required = {"drift": "observations_file", "convergence": "observations_file", "error_budget": "observations_file", "materials": "suite_file"}
    if action == "materials" and "panel" in value:
        from .suite import PANELS
        if (not isinstance(value["panel"], str) or value["panel"] not in (*PANELS, "quick")
                or "suite_file" in value):
            raise ValueError("Select one known archive panel without suite_file")
    if action in required and not value.get(required[action]) and not (
        action=="materials" and value.get("panel")
    ):
        raise ValueError(f"Supply {required[action]} for {action}")
    if action == "deploy" and "tasks" in value:
        tasks = value["tasks"]
        if (not isinstance(tasks, list) or not tasks or
                not all(isinstance(t, dict) and t.get("task") for t in tasks)):
            raise ValueError("Supply deployment tasks as a list of task objects")
    return value


def inputs(value, base):
    """Bind nested inputs to the request directory without changing the request."""
    value = resolve_automation(value)
    files = []

    def bind(obj, key=None):
        if isinstance(obj, list):
            return [bind(item, key) for item in obj]
        if isinstance(obj, dict):
            return {name: bind(item, name) for name, item in obj.items()}
        if key in {
            "resume_file", "parent_file", "observations_file", "endpoint_file", "suite_file", "history_file",
            "ledger_file", "reference", "calibration_file", "test_file", "labels", "provenance",
            "holdouts", "path", "validation_file", "members_file", "baseline_file",
        } or (key == "trajectory" and value.get("action") == "extended"):
            if not isinstance(obj, str) or not obj.strip():
                raise ValueError(f"Expected an input path for {key}")
            path = (Path(base) / Path(obj).expanduser()).resolve()
            files.append(path)
            return str(path)
        return obj

    return bind(value), files


def execute(cell, potential, request, folder):
    """Return the same JSON-safe result for native and serialized calls."""
    settings = dict(request)
    action = settings.pop("action")
    if action == "drift":
        from .drift import run_drift as run
    elif canonical_model_action(action) == "assess":
        from .assessment import run_assessment as run
    elif action == "convergence":
        from canvas.active_learning.stopping import audit_rounds as run
    elif action == "error_budget":
        from .error_budget import run_budget as run
    elif action == "materials":
        from .suite import run_suite as run
    elif action == "physical":
        from .physical import run_physical as run
    elif action == "data_audit":
        from .data_audit import run_audit as run
    elif action == "deploy":
        from .deploy_task import run_deployment as run
    elif action == "confidence":
        from .confidence import run_confidence as run
    elif action == "targets":
        from canvas.active_learning.targets import run_targets as run
    elif action == "extended":
        from .extended import run_extended as run
    elif action == "lifecycle":
        from .lifecycle import run_lifecycle as run
    else:
        raise ValueError("Unknown automation action")
    result = run(cell, potential, settings, folder)
    return sanitize_for_json({"action": action, **result})
