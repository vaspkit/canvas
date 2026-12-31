"""Validation-only acquisition planning. Never consult final test metrics."""

import math


def validate(cfg, selection, live):
    plan = cfg["planning"]
    if (
        not isinstance(plan, dict)
        or not plan
        or plan.keys()
        - {
            "targets",
            "seconds_budget",
            "initial_seconds_per_label",
            "patience",
            "adapt",
        }
    ):
        raise ValueError("Invalid convergence.planning options")
    targets = plan.get("targets", {})
    if not isinstance(targets, dict):
        raise ValueError("Map validation objectives to acquisition probe names")
    acquisition = selection.get("property_acquisition", {})
    names = {p["name"] for p in acquisition.get("probes", [])}
    goals = {
        f"{k}.{key}"
        for k, g in cfg["goals"].items()
        if isinstance(g, dict)
        for key in g
    }
    if (
        not acquisition.get("adaptive")
        or targets.keys() - goals
        or any(name not in names for name in targets.values())
    ):
        raise ValueError("Planning requires adaptive acquisition and known objectives")
    if "patience" in plan and (type(plan["patience"]) != int or plan["patience"] < 1):
        raise ValueError("Expected positive integer patience")
    if {"seconds_budget", "initial_seconds_per_label"} & plan.keys():
        if not live or not all(
            type(plan.get(k)) in (int, float) and 0 < plan[k] < math.inf
            for k in ("seconds_budget", "initial_seconds_per_label")
        ):
            raise ValueError(
                "Projected seconds require live labeling, budget and initial cost"
            )


def capacity(plan, history, maximum):
    """Budget in measured job seconds, not wall time. Never truncate a running job."""
    if "seconds_budget" not in plan:
        return dict(labels=maximum)
    seconds = 0.0
    n = 0
    for r in history:
        elapsed = r.get("measured_cost", {}).get("job_seconds")
        if type(elapsed) not in (int, float) or not 0 < elapsed < math.inf:
            return dict(labels=0, reason="missing_measured_cost")
        seconds += elapsed
        n += r["count"]
    per = seconds / n if n else plan["initial_seconds_per_label"]
    remaining = plan["seconds_budget"] - seconds
    return dict(
        labels=min(maximum, max(0, math.floor(remaining / per))),
        remaining_seconds=remaining,
        seconds_per_label=per,
    )


def propose(cfg, assessment, benefit, history):
    """Bounded weight boost for failed objectives. Missing evidence calls for coverage."""
    plan = cfg["planning"]
    failed = assessment["failed"]
    focus = sorted({name for k, name in plan.get("targets", {}).items() if k in failed})
    weights = dict(benefit["next_weights"])
    for name in focus:
        weights[name] = 2 * weights.get(name, 1.0)
    # Preserve the mean weight, hence relative acquisition and the cost scale.
    norm = sum(weights.values()) / sum(benefit["next_weights"].values())
    weights = {k: v / norm for k, v in weights.items()}
    low = benefit["realized"] <= 0
    old = history[-1].get("plan", {}) if history else {}
    count = old.get("nonpositive_rounds", 0) + 1 if low else 0
    veto = "proposal_rejected" in failed or "max_regression" in failed
    coverage = bool(low or veto or assessment["missing"] or "hit_rate" in failed)
    return dict(
        focus=focus,
        weights=weights,
        nonpositive_rounds=count,
        priority="coverage" if coverage else benefit.get("next_priority", "gain"),
        strategy=(
            "review_retention"
            if veto
            else "expand_pool" if coverage else "targeted" if focus else "audit"
        ),
        stop=count >= plan.get("patience", math.inf),
    )


def controls(plan, training):
    """Validate a bounded opt-in schedule without changing optimizer defaults."""
    cfg = plan["adapt"]
    if (
        not isinstance(cfg, dict)
        or not cfg
        or cfg.keys()
        - {
            "learning_rate",
            "total_epochs",
            "energy_weight",
            "forces_weight",
            "stress_weight",
            "objective_costs",
        }
    ):
        raise ValueError("Invalid planning.adapt options")
    costs = cfg.get("objective_costs", {})
    if (
        not isinstance(costs, dict)
        or costs.keys() - plan.get("targets", {}).keys()
        or any(
            type(v) not in (int, float) or not 0 < v < math.inf for v in costs.values()
        )
    ):
        raise ValueError("Specify positive costs for known validation objectives")
    result = {}
    for key in cfg.keys() - {"objective_costs"}:
        bounds = cfg[key]
        value = training.get(key)
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(
                type(x) not in (int, float) or not 0 < x < math.inf
                for x in [value, *bounds]
            )
            or (key == "total_epochs" and any(type(x) != int for x in [value, *bounds]))
            or not bounds[0] <= value <= bounds[1]
        ):
            raise ValueError(f"Require explicit {key} inside positive [min,max] bounds")
        result[key] = value
    return result


def adapt(cfg, proposal, assessment, benefit, current, accepted):
    """Use previous validation only. Never modify promotion limits or test data.

    Relative priority grows with validation excess per declared unit cost.
    A rejected trial rolls back via the campaign's incumbent, with a smaller
    step for the next proposal. A plateau is evidence of low gain, not proof
    of underfitting. Do not expand training effort on missing observations.
    """
    plan = cfg["planning"]
    settings = plan["adapt"]
    failed = set(assessment["failed"])
    gain = benefit.get("realized_per_cost")
    plateau = gain is not None and gain <= 0
    reasons = []
    nxt = dict(current)

    def adjust(key, value):
        low, high = settings[key]
        nxt[key] = min(high, max(low, value))

    if not accepted:
        reasons.append("incumbent_retained")
        if "learning_rate" in current:
            adjust("learning_rate", current["learning_rate"] / 2)
    elif assessment["missing"]:
        reasons.append("missing_validation")
    else:
        if plateau:
            reasons.append("nonpositive_validation_gain_per_cost")
            if "learning_rate" in current:
                adjust("learning_rate", current["learning_rate"] * 0.8)
            if "total_epochs" in current:
                adjust("total_epochs", current["total_epochs"] + 1)
        for objective, key in (
            ("force_rmse", "forces_weight"),
            ("energy_rmse", "energy_weight"),
            ("stress_rmse", "stress_weight"),
        ):
            if "limits." + objective in failed and key in current:
                reasons.append(objective)
                adjust(key, current[key] * 1.25)
    if any(k.startswith("shared_bias.") for k in failed):
        reasons.append("shared_bias")
        proposal.update(priority="coverage", strategy="expand_pool")
    costs = settings.get("objective_costs", {})
    scores = {}
    for target, cost in costs.items():
        if target not in failed:
            continue
        group, name = target.split(".", 1)
        observed = assessment["metrics"].get(group, {}).get(name)
        goal = cfg["goals"][group][name]
        if observed is not None and goal > 0:
            scores[target] = max(0.0, observed / goal - 1) / cost
    weights = proposal["weights"]
    if scores:
        total = sum(weights.values())
        for target, score in scores.items():
            weights[plan["targets"][target]] *= 1 + min(score, 1.0)
        scale = total / sum(weights.values())
        proposal["weights"] = {k: v * scale for k, v in weights.items()}
    proposal.update(
        training_used=current,
        next_training=nxt,
        reasons=reasons,
        excess_per_cost=scores,
    )
