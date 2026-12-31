"""Consecutive validation-only decisions for bounded active learning."""

import math

import numpy as np

from canvas.io.json_files import digest_file, read_json


def validate_goals(goals):
    """These are opt-in upper bounds, never inferred from external test errors."""
    scalars = {
        "max_risk_fraction",
        "max_novel_fraction",
        "novel_distance",
        "max_gain_per_cost",
        "max_regression",
        "max_audit_upper",
    }
    maps = {"limits", "max_change", "property_error", "property_spread", "shared_bias"}
    if not isinstance(goals, dict) or not goals or goals.keys() - scalars - maps:
        raise ValueError("Specify supported validation goals")
    if ("max_novel_fraction" in goals) != ("novel_distance" in goals):
        raise ValueError("Pair max_novel_fraction with novel_distance")
    for key, value in goals.items():
        if key in maps:
            if (
                not isinstance(value, dict)
                or not value
                or not all(isinstance(k, str) and k for k in value)
            ):
                raise ValueError(f"Specify named bounds for {key}")
            if key in {"limits", "max_change"} and value.keys() - {
                "force_rmse",
                "energy_rmse",
                "stress_rmse",
            }:
                raise ValueError("Specify a validation RMSE in native units")
        for x in value.values() if key in maps else [value]:
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"Use finite nonnegative bounds for {key}")
            if (
                key in {"max_novel_fraction", "max_risk_fraction", "max_audit_upper"}
                and x > 1
            ):
                raise ValueError(f"{key} must be a fraction")


def evidence(validation, selection, benefit, goals):
    """Use the worst member and component. Never read a frozen test result."""

    def worst(rows):
        if not rows:
            return {}
        return {
            k: max(r[k] for r in rows)
            for k in ("energy_rmse", "force_rmse", "stress_rmse")
            if all(k in r for r in rows)
        }

    scores = worst(validation["metrics"])
    parent = worst(validation.get("baseline_metrics"))
    data = dict(limits=scores, property_error={}, property_spread={}, shared_bias={})
    if parent and scores.keys() == parent.keys():
        values = []
        for key, x in scores.items():
            if not parent[key] and x:
                break
            values.append(x / parent[key] - 1 if parent[key] else 0.0)
        else:
            data["max_regression"] = max(values)
    for row in validation.get("property_gate", {}).get("probes", []):
        if row.get("role") != "validation":
            continue
        name = row["name"]
        values = np.asarray(row["values"], float)
        residual = values - np.asarray(row["reference"], float)
        data["property_error"][name] = float(np.abs(residual).max())
        data["property_spread"][name] = float(np.std(values, axis=0).max())
        # Mean signed residual over members, then maximum absolute component.
        data["shared_bias"][name] = float(np.abs(residual.mean(axis=0)).max())
    frames = selection["frames"]
    if frames:
        data["max_risk_fraction"] = sum(
            r["classification"] in ("invalid_geometry", "high_uncertainty", "candidate")
            for r in frames
        ) / len(frames)
        if "novel_distance" in goals and all(
            r.get("training_descriptor_distance") is not None for r in frames
        ):
            data["max_novel_fraction"] = sum(
                r["training_descriptor_distance"] >= goals["novel_distance"]
                for r in frames
            ) / len(frames)
    if benefit and benefit.get("cost", 0) > 0:
        data["max_gain_per_cost"] = benefit["realized_per_cost"]
    return data


def decision(cfg, observation, previous=None):
    """All requested tests must be observed and pass on the same round."""
    goals = cfg["goals"]
    if not isinstance(observation["metrics"], dict):
        raise ValueError("Use a validation metric mapping")
    data = dict(observation["metrics"])
    for k, v in data.items():
        if k in {"limits", "property_error", "property_spread", "shared_bias"}:
            if not isinstance(v, dict) or any(
                type(x) not in (float, int) or not 0 <= x < math.inf for x in v.values()
            ):
                raise ValueError("Require named, nonnegative finite errors")
        elif (
            type(v) not in (float, int)
            or not math.isfinite(v)
            or k.endswith("fraction")
            and not 0 <= v <= 1
        ):
            raise ValueError("Invalid metric " + k)
    if data.keys() - {
        "limits",
        "property_error",
        "property_spread",
        "shared_bias",
        "max_risk_fraction",
        "max_novel_fraction",
        "max_gain_per_cost",
        "max_regression",
    }:
        raise ValueError("Only validation metrics are allowed")
    failed, missing = [], []
    if type(observation["accepted"]) is not bool:
        raise ValueError("Require boolean acceptance")
    if not observation["accepted"]:
        failed.append("proposal_rejected")
    for key in ("quarantined", "remaining_candidates", "audits", "hits"):
        if type(observation[key]) is not int or observation[key] < 0:
            raise ValueError("Use nonnegative integer counts")
    n, hits = observation["audits"], observation["hits"]
    if hits > n:
        raise ValueError("Random audit hits exceed audit count")
    if observation["quarantined"] or observation["remaining_candidates"]:
        failed.append("unresolved_candidates")
    if n < cfg["min_random_audits"]:
        missing.append("random_audits")
    if n:
        p = hits / n
        if p > cfg["max_hit_rate"]:
            failed.append("hit_rate")
        # Upper endpoint of the two-sided 95% Wilson score interval.
        z = 1.959963984540054
        data["max_audit_upper"] = (
            p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        ) / (1 + z * z / n)
    old = previous.get("limits", {}) if previous else {}
    data["max_change"] = {
        k: abs(v - old[k]) for k, v in data.get("limits", {}).items() if k in old
    }
    for key, bound in goals.items():
        if key == "novel_distance":
            continue
        for name, limit in (
            bound.items() if isinstance(bound, dict) else [(None, bound)]
        ):
            value = data.get(key, {}).get(name) if name else data.get(key)
            label = key + "." + name if name else key
            if value is None:
                missing.append(label)
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid convergence metric: " + label)
            elif value > limit or (key == "max_gain_per_cost" and value < 0):
                failed.append(label)
            elif (
                value < 0
                and key != "max_regression"
                or (key.endswith("fraction") and value > 1)
            ):
                raise ValueError("Invalid convergence metric: " + label)
    return dict(
        qualified=not (failed or missing), failed=failed, missing=missing, metrics=data
    )


def audit_rounds(cell, potential, settings, folder):
    """Replay measured summaries without promoting any model or reading paths from data."""
    if set(settings) != {"observations_file"}:
        raise ValueError("Provide observations_file only for convergence replay")
    path = settings["observations_file"]
    doc = read_json(path)
    cfg = doc["convergence"]
    if (
        set(doc) != {"convergence", "rounds"}
        or not isinstance(doc["rounds"], list)
        or not doc["rounds"]
        or set(cfg) != {"rounds", "min_random_audits", "max_hit_rate", "goals"}
        or any(
            type(cfg[k]) is not int or cfg[k] < 1
            for k in ("rounds", "min_random_audits")
        )
        or type(cfg["max_hit_rate"]) not in (float, int)
        or not 0 <= cfg["max_hit_rate"] <= 1
    ):
        raise ValueError(
            "Specify consecutive rounds, positive audit count, hit rate and goals"
        )
    validate_goals(cfg["goals"])
    history = []
    streak = 0
    for record in doc["rounds"]:
        if not isinstance(record, dict) or set(record) != {
            "accepted",
            "metrics",
            "quarantined",
            "remaining_candidates",
            "audits",
            "hits",
        }:
            raise ValueError("Expected validation and random audit summaries per round")
        previous = doc["rounds"][len(history) - 1] if history else None
        prior = previous["metrics"] if previous and previous["accepted"] else None
        row = decision(cfg, record, prior)
        streak = streak + 1 if row["qualified"] else 0
        history.append(dict(row, streak=streak))
    status = "continue"
    if streak >= cfg["rounds"]:
        status = "converged_within_scope"
    elif history[-1]["missing"]:
        status = "insufficient_evidence"
    return dict(status=status, history=history, criteria=cfg, sha256=digest_file(path))
