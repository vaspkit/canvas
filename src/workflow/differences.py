"""Read-only workflow differences and local invalidation boundaries."""

from copy import deepcopy

from canvas.io.json_files import digest_file, read_json
from canvas.workflow.artifacts import digest
from canvas.workflow.graph import topological_order
from canvas.workflow.reporting import state_path


def scientific_node(node):
    """Separate plot-only preferences from simulation inputs."""
    if node["node_type"] in {"workflow", "map"}:
        result = deepcopy(node)
        child = result["workflow"]
        child["nodes"] = [scientific_node(n) for n in child["nodes"]]
        child.get("defaults", {}).pop("plot", None)
        return result
    if node["node_type"] != "calculation":
        return node
    result = deepcopy(node)
    result.pop("plot", None)
    return result


def plot_identity(node, params, base):
    """Retain the render request separately so stale figures are visible."""
    if node["node_type"] != "calculation":
        return None
    from canvas.io.plot_config import load_plot_config

    config = load_plot_config(params, launch_dir=base)
    return digest({"plot": node.get("plot", {}),
                   "files": [digest_file(path) for path in config.files]})


def compare_definitions(before, after):
    """Use normalized workflow definitions. Report direct and inherited edits."""
    left = {n["id"]: n for n in before["nodes"]}
    right = {n["id"]: n for n in after["nodes"]}
    decisions = {}
    for key in topological_order(after["nodes"]):
        new, old = right[key], left.get(key)
        changed = []
        if old:
            a, b = scientific_node(old), scientific_node(new)
            changed = sorted(k for k in set(a) | set(b)
                             if digest(a.get(k)) != digest(b.get(k)))
        upstream = [p for p in new["depends_on"] if decisions[p]["recompute"]]
        external = [name for name, ref in new.get("inputs", {}).items()
                    if isinstance(ref, str) and ref.startswith("@inputs.")
                    and digest(before["inputs"].get(ref.split(".")[1])) !=
                    digest(after["inputs"].get(ref.split(".")[1]))]
        nested = None
        if old and "workflow" in old and "workflow" in new:
            nested = compare_definitions(old["workflow"], new["workflow"])
        visual = bool(old and old.get("plot") != new.get("plot"))
        if nested:
            visual |= any(item["plot_changed"] for item in nested["nodes"].values())
        decisions[key] = dict(
            added=old is None, fields=changed, upstream=upstream, inputs=external,
            recompute=bool(not old or changed or external or upstream),
            plot_changed=visual, children=nested,
        )
    return dict(nodes=decisions, removed=sorted(set(left) - set(right)))


def compare_saved_runs(first, second):
    """Inspect two checkpoint files. Never follow stored executable paths."""
    a, b = [read_json(state_path(path))["nodes"] for path in (first, second)]
    result = {}
    for key in sorted(set(a) | set(b)):
        old, new = a.get(key, {}), b.get(key, {})
        result[key] = {
            "before": old.get("status"), "after": new.get("status"),
            "scientific_change": old.get("fingerprint") != new.get("fingerprint"),
            "result_change": old.get("artifact_sha256") != new.get("artifact_sha256"),
            "plot_change": old.get("plot_fingerprint") != new.get("plot_fingerprint"),
            "reused": new.get("reused", False),
        }
    return result
