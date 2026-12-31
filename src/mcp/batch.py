"""Build a bounded native workflow from explicit batch axes."""

from itertools import product
from math import prod

from canvas.workflow.artifacts import digest
from canvas.workflow.schema import normalize


def plan(base, *, task, structures, potentials, output_directory, max_jobs,
         parameters=None, axes=None, max_workers=1):
    """Return a native DAG and row identities without opening a calculator."""
    from canvas.workflow.adapters import input_ports

    axes = axes or {}
    if input_ports(task) != {"structure"}:
        raise ValueError("Batch planning requires a task with one structure input.")
    if (not structures or not potentials or len(axes) > 8 or
            any(not isinstance(path, str) or not path for path in structures) or
            any(not isinstance(model, dict) or not model.get("potential_type")
                for model in potentials) or
            any(not isinstance(values, list) or not values for values in axes.values())):
        raise ValueError("Supply structures, explicit potentials and nonempty parameter axes.")
    total = len(structures) * len(potentials) * prod(map(len, axes.values()))
    if total > max_jobs:
        return {"status": "budget_exhausted", "required_jobs": total,
                "max_jobs": max_jobs, "workflow": None}
    names = ["case_" + str(index + 1).zfill(4) for index in range(total)]
    rows, nodes = [], []
    for name, (structure, potential, *values) in zip(
        names, product(structures, potentials, *axes.values()),
    ):
        chosen = dict(zip(axes, values))
        nodes.append({
            "id": name, "task_type": task, "inputs": {"structure": {"file": structure}},
            "potential": potential, "parameters": {**(parameters or {}), **chosen},
        })
        rows.append({"node_id": name, "structure": structure, "potential": potential,
                     "swept_parameters": chosen})
    workflow = {
        "workflow_version": "1.0", "output_directory": output_directory,
        "max_workers": max_workers, "cpu_budget": max_workers,
        "failure_policy": "continue_independent", "nodes": nodes,
    }
    normalize(workflow, base)
    seen, duplicates = {}, []
    for row in rows:
        fingerprint = digest({k: v for k, v in row.items() if k != "node_id"})
        if fingerprint in seen:
            duplicates.append({"duplicate": row["node_id"], "first": seen[fingerprint]})
        else:
            seen[fingerprint] = row["node_id"]
    return {"status": "planned", "required_jobs": total, "max_jobs": max_jobs,
            "workflow": workflow, "rows": rows, "duplicate_rows": duplicates}
