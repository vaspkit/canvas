"""Offline split, parity and model transition checks on recorded data only."""

import numpy as np

from canvas.io.quality_evidence import criterion, finite, missing, sensitivity


def evaluate(task, f, params):
    """Keep independent labels, per-component errors and adoption decisions separate."""
    meta = f.get("metadata") or {}
    parity = f.get("parity_data") or {}
    if task == "train" and meta.get("potential_type") == "mace_field":
        left, right = meta.get("train_groups"), meta.get("valid_groups")
        out = {"split": missing("Need the supervised and validation groups.")}
        if left and right:
            overlap = set(left) & set(right)
            out["split"] = criterion(not overlap, conflicts=len(overlap))
        units = {"e0": meta["e0_unit"], "born": "e", "dielectric": "1",
                 "trend": meta["e0_unit"], "replay": "eV/Angstrom"}
        counts = meta.get("response_counts", {"e0": meta["valid_components"]})
        for name, count in counts.items():
            a, b = parity.get(name + "_ref"), parity.get(name + "_pred")
            key = name + "_errors"
            out[key] = missing("No validation response pairs.")
            if a is not None and b is not None:
                a, b = finite(a), finite(b)
                if a.shape != b.shape or a.size != count:
                    raise ValueError(f"Incomplete {name} validation data")
                out[key] = sensitivity(
                    np.sqrt(np.mean((b - a) ** 2)), metric="RMSE",
                    mae=float(np.mean(abs(b - a))), unit=units[name], components=a.size,
                )
        return out
    out = {
        "split": missing("Need disjoint structure and trajectory identifiers."),
        "energy_reference": missing("Check the model and reference energy origins."),
    }
    for name in ("structure", "trajectory", "element"):
        left = meta.get("train_" + name + "_ids")
        right = meta.get("test_" + name + "_ids")
        if left and right:
            issue = (
                set(right) - set(left) if name == "element" else set(right) & set(left)
            )
            out[name + "_ids"] = criterion(not issue, conflicts=len(issue))
    if all(k in out for k in ("structure_ids", "trajectory_ids")):
        out["split"] = criterion(
            all(out[k]["status"] == "PASS" for k in ("structure_ids", "trajectory_ids"))
        )
    if meta.get("reference_origin") and meta.get("model_origin"):
        out["energy_reference"] = criterion(
            meta["reference_origin"] == meta["model_origin"]
        )
    for key, unit in (
        ("energy", "eV/atom"),
        ("force", "eV/Angstrom"),
        ("stress", "GPa"),
    ):
        a, b = parity.get(key + "_ref"), parity.get(key + "_pred")
        out[key + "_errors"] = missing("No paired labels and predictions.")
        if a is None or b is None or not np.size(a):
            continue
        a, b = finite(a), finite(b)
        if a.shape != b.shape:
            raise ValueError("Mismatched reference and prediction shape.")
        delta = b - a
        n = meta.get(key + "_expected_components")
        if n is not None and n < a.size:
            raise ValueError("More observations than expected.")
        out[key + "_errors"] = sensitivity(
            np.sqrt(np.mean(delta**2)),
            meta.get(key + "_rmse_limit"),
            metric="RMSE",
            mae=float(np.mean(abs(delta))),
            components=a.size,
            coverage=a.size / n if n else None,
            unit=unit,
        )
    if task == "active_learning.campaign":
        out["model_transition"] = missing("Need recorded gates and model identities.")
        rows = f.get("model_transitions") or []
        if rows:
            decisions = []
            for row in rows:
                limits = row["limits"]
                if not limits:
                    raise ValueError("No validation limits.")
                ok = all(
                    0 <= float(finite(row["errors"][k])) <= float(finite(v))
                    for k, v in limits.items()
                )
                required = row["candidate"] if ok else row["parent"]
                decisions.append(ok == row["accepted"] and required == row["active"])
            out["model_transition"] = criterion(all(decisions), rounds=len(rows))
        if f.get("label_ids") is not None:
            ids = f["label_ids"]
            out["unique_labels"] = criterion(len(ids) == len(set(ids)))
    return out
