"""Evidence-bound versions and reversible local model promotion."""

from pathlib import Path

import numpy as np

from canvas.io.json_files import atomic_write, digest_file, read_json

from .registry import _digest, register


def _record(path, manifest):
    """Bind one deployed member to its original, trusted training report."""
    report = read_json(path)
    model = manifest["model"]
    weights = model["files"]["model"]["sha256"]
    indices = [
        i for i, row in enumerate(report["models"]) if row["sha256"] == weights
    ]
    gate = report.get("property_gate", {})
    if (len(indices) != 1 or report.get("accepted") is not True
            or report.get("violations") != []
            or (report["dataset_type"] != model["head"]
                and not (report["dataset_type"] == "default" and model["head"] == "Default"))
            or gate.get("accepted") is not True or gate.get("violations") != []):
        raise ValueError("Require an accepted, matching member and independent gate")
    index = indices[0]
    scores = {}
    for item in gate["probes"]:
        if item["role"] != "validation":
            continue
        values = np.asarray(item["values"], dtype=float)
        ref = np.asarray(item["reference"], dtype=float)
        if (not ref.size or values.shape != (len(report["models"]), *ref.shape)
                or not np.isfinite(values).all() or not np.isfinite(ref).all()
                or item["reasons"] or item["name"] in scores):
            raise ValueError("Invalid validation observations")
        absolute = np.abs(values - ref)
        if (float(absolute.max()) != item["max_error"]
                or not 0 < item["limit"] or absolute.max() > item["limit"]):
            raise ValueError("Inconsistent validation report")
        scores[item["name"]] = dict(
            property=item["property"], unit=item["unit"],
            probe=item["input_sha256"], max_error=float(absolute[index].max()),
        )
    if not scores:
        raise ValueError("No independent validation property")
    member = report["models"][index]
    return dict(
        sha256=weights, parent=member.get("initialized_from", {}).get("sha256"),
        trainable=member.get("trainable_sha256"), dataset=report["dataset_sha256"],
        report=digest_file(path), scores=scores, metrics=report["metrics"][index],
        scope=_digest([manifest["structure_sha256"], model["head"], model["backend"],
                       model["precision"], model["settings"].get("electric_field_v_a")]),
    )


def _rank(records, anchor, limits, deprecated):
    """Minimize the worst fraction of a property budget across identical probes."""
    if not isinstance(limits, dict) or not limits or any(
        type(x) not in (float, int) or not np.isfinite(x) or x <= 0
        for x in limits.values()
    ):
        raise ValueError("Use positive probe limits in the original probe units")
    if limits.keys() - anchor["scores"].keys():
        raise ValueError("Unknown or missing reference probe")
    rows = []
    for key, item in records.items():
        reasons = []
        if key in deprecated:
            reasons.append("deprecated")
        if item["scope"] != anchor["scope"]:
            reasons.append("different_scope")
        ratios = {}
        for name, budget in limits.items():
            score = item["scores"].get(name)
            if not score or score["probe"] != anchor["scores"][name]["probe"]:
                reasons.append("missing_or_different:" + name)
                continue
            ratios[name] = score["max_error"] / budget
            if ratios[name] > 1:
                reasons.append("exceeded:" + name)
        rows.append(dict(model_id=key, ratios=ratios, reasons=reasons))
    rows.sort(key=lambda r: (bool(r["reasons"]), max(r["ratios"].values(), default=0),
                             r["model_id"]))
    return rows


def run_lifecycle(cell, potential, settings, folder):
    """Change a local active ID only. Never load a path from a supplied report."""
    from canvas.active_learning.campaign import _campaign_lock
    from .deployment import _manifest

    op = settings.get("operation")
    allowed = {
        "record": {"validation_file"}, "recommend": {"limits"},
        "rollback": set(), "promote": set(), "history": set(), "deprecate": set(),
    }
    if op not in allowed or settings.keys() - {"operation"} != allowed[op]:
        raise ValueError("Invalid lifecycle operation or fields")
    request = dict(manifest=_manifest(potential, cell))
    filename = Path(folder) / "lifecycle.json"
    if filename.is_symlink():
        raise ValueError("Use a local lifecycle file")
    with _campaign_lock(folder):
        state = dict(active=None, records={}, events=[], deprecated=[])
        if filename.exists():
            state = read_json(filename)
            if state.pop("checksum", None) != _digest(state):
                raise ValueError("Damaged lifecycle history")
        register(folder, request)
        key = request["model_id"]
        records = state["records"]
        retired = state["deprecated"]
        ranking = []
        if op == "record":
            row = _record(settings["validation_file"], request["manifest"])
            if key in records and records[key] != row:
                raise ValueError("A different evaluation is already bound to these weights")
            if key in records:
                return dict(state, status="already_recorded", model_id=key)
            records[key] = row
        elif op != "history":
            if key not in records:
                raise ValueError("Record this model before using its evidence")
            if op == "recommend":
                ranking = _rank(records, records[key], settings["limits"], retired)
            elif op == "deprecate":
                if key == state["active"] or key in retired:
                    raise ValueError("Deprecate only inactive, available versions")
                retired.append(key)
            else:
                if key in retired or key == state["active"]:
                    raise ValueError("Select a different, non-deprecated model")
                if op == "rollback" and not any(
                    event["active"] == key for event in state["events"]
                ):
                    raise ValueError("Rollback requires an earlier active version")
                state["active"] = key
        if op not in ("history", "recommend"):
            state["events"].append(dict(operation=op, model_id=key, active=state["active"]))
            atomic_write(filename, dict(state, checksum=_digest(state)))
        selected = ranking[0]["model_id"] if ranking and not ranking[0]["reasons"] else None
        return dict(state, model_id=key, ranking=ranking, recommended=selected, status=op)
