"""Report realized changes separately for predictions and independent errors."""

import numpy as np

from .engine import _load_committee
from .properties import PropertyAcquisition


def evaluate_benefit(selection, validation, committee):
    """Measure retained model changes after one batch, without fitting holdouts.

    Each variance is the population mean of squared member deviations over
    components, divided by the squared physical scale. Predicted gain assumes
    linear conditioning. Actual gain can be negative after nonlinear training.
    """
    settings = selection["parameters"]
    options = settings["property_acquisition"]
    scores = selection["property_acquisition"]
    policy = PropertyAcquisition(options)
    if validation["accepted"]:
        models, _ = _load_committee(dict(settings, accepted_committee=str(committee)))
        policy.initialize(models)
    prior = options.get("weights", {})
    total = 0.0
    weights, curves = {}, {}
    for probe in policy.probes:
        name = probe.name
        initial = scores["probes"][name]
        final = policy.summary[name] if validation["accepted"] else initial

        def variance(record):
            sd = np.asarray(record["model_std"], float)
            return float(np.mean((sd / probe.row["scale"]) ** 2))

        before, after = variance(initial), variance(final)
        weight = prior.get(name, 1.0)
        curves[name] = dict(before=before, after=after, weight=weight)
        total += weight * (before - after)
        # Under-resolved targets gain relative priority. Keep all weights
        # positive and retain a fixed total weight across rounds.
        weights[name] = weight * ((1 + after) / (1 + before)) ** 0.5
    normalizer = sum(row["weight"] for row in curves.values()) / sum(weights.values())
    errors = {}
    for item in validation.get("property_gate", {}).get("probes", []):
        if item["role"] == "calibration" or "baseline" not in item:
            continue
        old = float(np.max(np.abs(np.asarray(item["baseline"]) - item["reference"])))
        errors[item["name"]] = dict(
            unit=item["unit"], before=old, proposed=item["max_error"],
            retained=item["max_error"] if validation["accepted"] else old,
        )
    predicted = sum(scores["gains"].values())
    spent = scores["spent"]
    return dict(
        predicted=predicted, realized=total, cost=spent,
        realized_per_cost=total / spent if spent else None,
        ratio=total / predicted if predicted > 0 else None,
        variances=curves, independent_errors=errors,
        next_weights={key: value * normalizer for key, value in weights.items()},
    )


def gain_decision(benefit, rounds, settings):
    """Update utility from training probes only. Never inspect test performance.

    The realized utility is dimensionless variance reduction per cost unit.
    A rejected proposal leaves all retained variances and errors unchanged.
    """
    options = settings["property_acquisition"]
    policy = options["gain_policy"]
    previous = rounds[-1]["property_benefit"] if rounds else {}
    proposed = benefit["realized"]
    rollback = policy.get("reject_negative", False) and proposed < 0
    if rollback:
        for row in benefit["variances"].values():
            row["proposed"] = row["after"]
            row["after"] = row["before"]
        for row in benefit["independent_errors"].values():
            row["retained"] = row["before"]
        benefit.update(realized=0.0, realized_per_cost=0.0,
                       ratio=0.0 if benefit["predicted"] > 0 else None,
                       next_weights={k: v["weight"] for k, v in benefit["variances"].items()})
    gain = benefit["realized_per_cost"]
    low = gain is None or gain <= policy.get("min_gain_per_cost", 0)
    consecutive = previous.get("low_gain_rounds", 0) + 1 if low else 0
    switch = consecutive >= policy.get("switch_after", float("inf"))
    benefit.update(
        priority=options.get("priority", "gain"), proposed_gain=proposed,
        low_gain_rounds=consecutive, promotion_veto=rollback,
        next_priority="coverage" if switch else "gain",
        stop=consecutive >= policy.get("stop_after", float("inf")),
    )
    return rollback
