"""Joint assessment of mode-specific scans without rerunning calculations."""

from itertools import product

import numpy as np

from .assessment import assess_observations

AXES = {
    "polarization": {"field_step", "displacement", "strain_step", "branch_step"},
    "piezoelectricity": {"strain_amplitude", "field_step"},
    "ferroelectricity": {"domain_width", "transverse_size", "field_step"},
    "tensile": {"strain_step", "strain_increment", "force_tol", "qpoint_mesh"},
    "diffusion": {"image_count", "temperature_step", "sampling_time_ps", "mesh"},
}


def assess_joint_scan(task, axes, points, criteria, *, stable_steps=2,
                      minimum_replicas=1):
    """Require simultaneous suffix stability of every observable and branch.

    Input order is increasing refinement, last axis fastest. Identity denotes
    a physical branch (phase, site mapping and constraint class), not a hash
    of coordinates that move continuously on a single branch. Every metric
    supplies a list of independent samples at each point and its own units.
    """
    if task not in AXES or not axes or set(axes) - AXES[task] or not criteria:
        raise ValueError("Specify supported axes and at least one observable")
    main, *extra = axes
    if not points or any(not p.get("identity") for p in points):
        raise ValueError("All points require an explicit physical branch identity")
    grid = product(*axes.values())
    for p in points:
        if p.get("settings") != dict(zip(axes, next(grid, ()))):
            raise ValueError("Unexpected grid order, missing point or repeated setting")
    results = {}
    for name, limits in criteria.items():
        samples = [point["samples"][name] for point in points]
        results[name] = assess_observations(
            axes[main], samples, name, stable_steps=stable_steps,
            axes={key: axes[key] for key in extra},
            minimum_replicas=minimum_replicas, **limits)
    changed = [i for i in range(1, len(points))
               if points[i]["identity"] != points[i-1]["identity"]]
    # Overlapping suffixes can start at different points for different
    # metrics. Requiring a common eligible suffix prevents cancellation.
    accepted = np.ones(len(points), bool)
    for result in results.values():
        accepted &= np.array([row["stable"] for row in result["rows"]], bool)
        if result["status"] != "stable":
            accepted[:] = False
    if not extra:
        if all(r["status"] == "stable" for r in results.values()):
            start = max(r["stable_start"] for r in results.values())
            accepted = np.arange(len(points)) >= start
    status = ("branch_change" if changed else "stable" if accepted.any()
              else "unresolved")
    recommended = points[int(np.argmax(accepted))]["settings"] if status == "stable" else None
    return dict(status=status, recommended=recommended, changed_at=changed,
                metrics=results)


def run_joint_scan(task, axes, evaluate, criteria, *, stable_steps=2,
                   minimum_replicas=1):
    """Evaluate a Cartesian grid and retain one complete, auditable sample table.

    The callback receives the physical settings as keyword arguments. It must
    return the branch identity and samples for every observable in its native
    units. Callers decide which coordinates describe a phase or site, never
    inferring branch continuity from a small scalar energy difference.
    """
    if task not in AXES or not axes or set(axes) - AXES[task] or not criteria:
        raise ValueError("Specify supported axes and at least one observable")
    if any(not len(values) for values in axes.values()):
        raise ValueError("A refinement axis is empty")
    points = []
    for values in product(*axes.values()):
        settings = dict(zip(axes, values))
        result = evaluate(**settings)
        if not result.get("identity") or set(result["samples"]) != set(criteria):
            raise ValueError("The solver must return the branch and all metrics")
        samples = {
            name: [x.item() if isinstance(x, np.generic) else x for x in row]
            for name, row in result["samples"].items()
        }
        points.append(dict(settings=settings, identity=result["identity"],
                           samples=samples))
    outcome = assess_joint_scan(task, axes, points, criteria,
                                stable_steps=stable_steps,
                                minimum_replicas=minimum_replicas)
    return dict(outcome, points=points)
