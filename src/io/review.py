"""Read-only receipt comparison and actionable follow-up without solver access."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from canvas.io.result_diagnostics import _assessed

RULESET = "R11-R30.1"
ACTIONS = {
    "input": "Check structure, boundary conditions, units and required fields.",
    "environment": "Verify installed dependencies and the selected executable.",
    "numerical": "Inspect residuals and the original stopping criteria.",
    "physical": "Inspect the unstable modes or strain directions before continuing.",
    "model": "Check model identity, supported elements, head and training domain.",
    "sampling": "Compare independent windows or settings before extending sampling.",
    "output": "Check artifact availability and checksums before considering a rerun.",
    "unknown": "Review the original diagnostic and the missing evidence.",
}


def guidance(quality, *, failure=None):
    """Classify recorded evidence without granting execution or retry rights."""
    issues = []
    if failure:
        kind = failure if failure in ACTIONS else "unknown"
        issues.append(dict(source="execution", category=kind, action=ACTIONS[kind]))
    for section in ("inputs", "model", "checks"):
        for name, item in quality.get(section, {}).items():
            state = item.get("status", "NOT_CHECKED")
            if state == "PASS":
                continue
            if section == "inputs":
                kind = "input"
            elif section == "model":
                kind = "model"
            elif name in (
                "signed_modes",
                "dynamic_stability",
                "elastic_stability",
                "saddle_order",
                "spectrum",
            ):
                kind = "physical"
            elif name in (
                "optimizer",
                "force",
                "cell",
                "path_forces",
                "thermal_identities",
                "modal_closure",
                "translation_asr",
                "fit_residuals",
            ):
                kind = "numerical"
            elif name == "native":
                kind = "unknown"
            else:
                kind = "sampling"
            issues.append(
                dict(
                    source=section + "." + name,
                    status=state,
                    category=kind,
                    reason=item.get("reason")
                    or item.get("reasons")
                    or item.get("criterion")
                    or state,
                    action=ACTIONS[kind],
                )
            )
    return dict(issues=issues, automatic_retry=False)


def retry_review(quality, identity, budget, *, failure):
    """Report prerequisites for manual retry without reserving or spending."""
    advice = guidance(quality, failure=failure)
    reasons = []
    if identity.get("eligible") is not True:
        reasons.append("Reconcile the scientific identity and artifact checksums.")
    if budget.get("action") != "fits":
        reasons.append("Resolve the cost, reservation or in-flight request first.")
    if failure not in {"environment", "output"}:
        reasons.append("Review the scientific inputs and original diagnostic.")
    return dict(**advice, prerequisites=reasons, manual_approval_required=True)


def review_receipt(receipt):
    """Summarize stored judgments without promoting a missing assessment."""
    rows = []
    data = receipt.get("data") or {}
    tasks = data.get("tasks", [])
    if not tasks and "scientific_diagnostic" in data:
        tasks = [dict(data, task=receipt.get("operation"))]
    for index, task in enumerate(tasks):
        native = task.get("scientific_diagnostic") or {}
        quality = native.get("quality") or {}
        rows.append(
            dict(
                index=index,
                task=task.get("task"),
                recorded_rules=quality.get("rule_version"),
                status=quality.get("status", "NOT_CHECKED"),
                native=native.get("status"),
                scope=quality.get("scope"),
                checks=quality.get("checks", {}),
                inputs=quality.get("inputs", {}),
                model=quality.get("model", {}),
                provenance=quality.get("provenance", {}),
                advice=guidance(quality),
            )
        )
    return dict(
        execution=receipt.get("status"),
        tasks=rows,
        rules=RULESET,
        source="Stored receipt only",
        error=receipt.get("error"),
    )


# Only fields with explicit, supported conventions can be reassessed.
UNITS = {
    "single_point": {
        "energy": "eV",
        "forces": "eV/angstrom",
        "stress": "eV/angstrom^3",
    },
    "eos": {
        "v0_ang3": "angstrom^3",
        "b0_gpa": "GPa",
        "raw_volumes": "angstrom^3",
        "raw_energies": "eV",
        "e0_ev": "eV",
        "rmse_ev": "eV",
    },
    "phonon": {"bands": "THz", "q_coords_frac": "fractional", "dos_omega": "THz"},
    "qha": {
        "temperatures": "K",
        "raw_volumes": "angstrom^3",
        "v0_t": "angstrom^3",
        "cp": "J/mol-cell/K",
        "cv": "J/mol-cell/K",
    },
    "relax": {"final_fmax": "eV/angstrom", "final_energy": "eV"},
    "neb": {"forward_barrier": "eV", "reverse_barrier": "eV", "reaction_energy": "eV"},
}


def _fields(task, data, read, index):
    """Require matching array identity, shape, dtype and field units."""
    fields = dict(task.get("scalars", {}))
    kind = task["task"]
    if kind not in UNITS:
        raise ValueError("No reviewed unit mapping for this task.")
    arrays = task.get("arrays", {})
    if fields.keys() & arrays.keys():
        raise ValueError("Ambiguous scalar and array identity.")
    for name, unit in UNITS[kind].items():
        if (name in fields or name in arrays) and task.get("units", {}).get(
            name
        ) != unit:
            raise ValueError(f"Missing or incompatible unit for {name}.")
    for name, meta in arrays.items():
        if name not in UNITS[kind]:
            continue
        key = meta["key"]
        if key != f"{index}_{name}":
            raise ValueError("Array key is inconsistent with the task or field.")
        if data.get("array_file"):
            value = read(key)
        else:
            value = np.asarray(data["array_values"][key])
        if list(value.shape) != meta["shape"] or value.dtype.name != meta["dtype"]:
            raise ValueError("Array metadata mismatch.")
        fields[name] = value
    required = {
        "single_point": {"energy", "forces"},
        "eos": {"v0_ang3", "b0_gpa", "raw_volumes", "raw_energies"},
        "phonon": {"bands", "is_dynamically_stable"},
        "qha": {"temperatures", "v0_t", "raw_volumes", "cp", "cv"},
        "relax": {"final_fmax", "converged"},
        "neb": {"forward_barrier", "reverse_barrier", "reaction_energy"},
    }
    absent = required[kind] - fields.keys()
    if absent:
        raise ValueError(f"Missing required result fields: {sorted(absent)}.")
    return fields


def reassess(path, *, output=None):
    """Create an independent, versioned local review. Never replace an archive."""
    from canvas.mcp.artifacts import read_array
    from canvas.workflow.schema import strict_json_loads

    path = Path(path).resolve()
    raw = path.read_bytes()
    receipt = strict_json_loads(raw)
    data = receipt.get("data", {})
    rows = []
    result = dict(
        rules=RULESET,
        receipt_sha256=sha256(raw).hexdigest(),
        array_sha256=data.get("array_sha256"),
        tasks=rows,
    )
    if receipt.get("result_version") != 2 or receipt.get("status") != "succeeded":
        result.update(
            status="NOT_CHECKED", reason="Require a successful version 2 receipt."
        )
    elif not data.get("tasks"):
        result.update(status="NOT_CHECKED", reason="No calculation tasks.")
    else:

        def read(key):
            return read_array(path.parent, path, receipt, key)

        for index, task in enumerate(data["tasks"]):
            old = task.get("scientific_diagnostic") or {}
            previous = (old.get("quality") or {}).get("status", "NOT_CHECKED")
            row = dict(task=task.get("task"), original=old, previous=previous)
            try:
                fields = _fields(task, data, read, index)
                new = _assessed(task["task"], fields, potential=task.get("potential"))
                row.update(current=new, status=new["quality"]["status"])
            except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
                row.update(status="NOT_CHECKED", reason=str(exc))
            row["changed"] = row["status"] != previous
            row["scope"] = "Stored scalar and unit-verified array fields only."
            rows.append(row)
    if output is not None:
        payload = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
        with Path(output).open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    return result
