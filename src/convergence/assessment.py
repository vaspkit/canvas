"""Review complete or budget-limited scans from archived observations."""

from itertools import islice, product
import math

from .engine import assess_scan
from .plan import joint_window


def _setting(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    if isinstance(value, list) and value:
        if all(type(item) is int for item in value):
            return tuple(value)
        if len(value) == 3 and all(
            isinstance(row, list) and len(row) == 3
            and all(type(item) is int for item in row) for row in value
        ):
            return tuple(tuple(row) for row in value)
    raise ValueError("Settings must be finite numbers, integer lists or 3×3 integer matrices.")


def assess_observations(settings, observations, observable, unit,
                        absolute_tolerance, relative_tolerance, stable_steps=2,
                        minimum_replicas=1, *, axes=None, stop_reason=None):
    """Assess a scalar series or a prefix of an ordered Cartesian grid."""
    if not 1 <= len(settings) <= 128 or not observable.strip() or not unit.strip():
        raise ValueError("Provide 1–128 settings and the observable with its unit.")
    if type(minimum_replicas) is not int or not 1 <= minimum_replicas <= 64:
        raise ValueError("minimum_replicas must be between 1 and 64.")
    if type(stable_steps) is not int or not 1 <= stable_steps <= 127:
        raise ValueError("stable_steps must be between 1 and 127.")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
           for x in (absolute_tolerance, relative_tolerance)):
        raise ValueError("Supply finite, nonnegative tolerances.")
    extra = {} if axes is None else axes
    if not isinstance(extra, dict) or len(extra) > 7 or any(
        not isinstance(name, str) or not name.strip() or name == "primary"
        for name in extra
    ):
        raise ValueError("Supply up to seven named secondary axes.")
    for axis in (settings, *extra.values()):
        if not isinstance(axis, list) or not 1 <= len(axis) <= 128:
            raise ValueError("Each axis needs 1–128 ordered settings.")
        if len({_setting(x) for x in axis}) != len(axis):
            raise ValueError("Each axis needs distinct settings.")
    total = math.prod(map(len, (settings, *extra.values())))
    count = len(observations)
    if not 0 <= count <= min(total, 100000) or any(
        not isinstance(row, list) or not 1 <= len(row) <= 64
        or any(type(value) not in (int, float) or not math.isfinite(value)
               for value in row)
        for row in observations
    ):
        raise ValueError("Supply up to 64 finite independent samples per observed setting.")
    allowed = {None, "scan_complete", "setting_budget", "walltime_budget",
               "cancelled", "target_reached"}
    if stop_reason not in allowed or (extra and stop_reason == "target_reached"):
        raise ValueError("Invalid stop reason for this scan.")
    if count != total and stop_reason in (None, "scan_complete"):
        raise ValueError("An incomplete scan requires an explicit stop reason.")
    if extra:
        names = ("primary", *extra)
        scanned = [dict(zip(names, row)) for row in islice(
            product(settings, *extra.values()), count
        )]
    else:
        scanned = settings[:count]
    criterion = dict(absolute_tolerance=absolute_tolerance,
                     relative_tolerance=relative_tolerance, stable_steps=stable_steps)
    report = assess_scan(scanned, observations, **criterion)
    if extra:
        native = dict(criterion, scan_values=settings, scan_axes=extra)
        status, index = joint_window(native, report["rows"], count == total)
        report.update(status=status, stable_start=index,
                      recommended=None if index is None else scanned[index])
        for row in report["rows"]:
            row["absolute_change"] = row["relative_change"] = None
    counts = [len(row) for row in observations]
    if stop_reason == "cancelled":
        report["status"] = "cancelled"
    elif stop_reason in ("setting_budget", "walltime_budget"):
        report["status"] = "budget_exhausted"
    elif counts and min(counts) < minimum_replicas:
        report["status"] = "insufficient_replicas"
    if report["status"] != "stable":
        report["recommended"] = None
    if report["status"] in ("budget_exhausted", "cancelled"):
        report["stable_start"] = None
    from .advice import joint_support, next_step

    if extra:
        report["joint_support"] = joint_support(
            scanned, {"primary": settings, **extra}, report["rows"]
        )
    return {
        **report, "next_step": next_step(report), "observable": observable, "unit": unit,
        "replica_counts": counts, "minimum_replicas": minimum_replicas,
        "criterion": criterion, "planned_settings": total,
        "evaluated_settings": count, "stop_reason": stop_reason or "scan_complete",
        "scope": "Provided settings in order. The caller declares sample independence.",
    }
