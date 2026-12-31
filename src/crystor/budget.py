"""Cost-limited postprocessing of chronological Crystor trial records."""
import numpy as np


class CountedPotential:
    """Count force-bearing compute attempts, including preconditioner probes."""

    def __init__(self, potential, info):
        self._potential = potential
        self._info = info
        info["force_calls"] = 0

    def __getattr__(self, name):
        return getattr(self._potential, name)

    def compute(self, struct, *args, **kwargs):
        requested = args[0] if args else kwargs.get("compute_forces", True)
        if requested:
            self._info["force_calls"] += 1
        return self._potential.compute(struct, *args, **kwargs)


def rank_trials(records, diagnostics, *, force_budget):
    """Pareto fronts for completed attempts with independently supplied diagnostics."""
    if type(force_budget) is not int or force_budget <= 0:
        raise ValueError("Specify a positive integer force budget")
    spent = failed = previous = 0
    unknown, scores = [], {}
    for row in records:
        cost = row["force_calls"]
        trial = row["trial_id"]
        if trial <= previous or type(cost) is not int or cost < 0:
            raise ValueError("Ordered trial IDs and measured force costs required")
        if spent + cost > force_budget:
            break
        spent += cost
        previous = trial
        if row["status"] == "Failed":
            failed += 1
            continue
        d = diagnostics.get(trial, {})
        if (row["status"] != "Converged" or d.get("stability") is None
                or d.get("disagreement") is None):
            unknown.append(trial)
            continue
        score = np.array([row["enthalpy_per_atom"], -d["stability"],
                          d["disagreement"]], float)
        if not np.isfinite(score).all() or score[2] < 0:
            raise ValueError("Require finite enthalpy, stability and nonnegative disagreement")
        scores[trial] = score
    fronts = []
    while scores:
        front = [i for i, x in scores.items()
                 if not any(np.all(y <= x) and np.any(y < x) for y in scores.values())]
        fronts.append(front)
        for i in front:
            del scores[i]
    return dict(force_calls=spent, failed=failed, unscored=unknown, fronts=fronts)


def next_batch(candidates, *, observations, batch, maximize=True):
    """Rank a feasible finite pool by Gaussian-process expected improvement.

    Candidates require independent stability and energy constraints and
    observations hold measured objective values only for previously probed IDs.
    """
    from scipy.special import ndtr

    if not observations or type(batch) is not int or batch < 1:
        raise ValueError("Provide independent observations and a positive batch")
    pool = {}
    rejected = {}
    for c in candidates:
        key = c["id"]
        if key in pool or key in rejected:
            raise ValueError("Duplicate candidate")
        if c.get("energy_ok") is not True:
            rejected[key] = "energy_failed_or_missing"
        elif c.get("stable") is not True or c.get("phonon_ok") is not True:
            rejected[key] = "stability_failed_or_missing"
        elif c.get("target_supported") is not True:
            rejected[key] = "unsupported_target"
        else:
            pool[key] = c["features"]
    if set(observations)-pool.keys() or len(observations) < 2:
        raise ValueError("Require at least two feasible, independently evaluated candidates")
    x = np.array(list(pool.values()), float)
    y = np.array(list(observations.values()), float) * (1. if maximize else -1.)
    if (x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all()
            or y.ndim != 1 or not np.isfinite(y).all()):
        raise ValueError("Use finite feature vectors and objective values")
    x = (x-x.mean(0))/np.where(x.std(0)>0, x.std(0), 1.)
    scale = y.std() or 1.
    target = (y-y.mean())/scale
    kernel = np.exp(-.5*np.sum((x[:,None]-x)**2,axis=2))
    labels = list(pool)
    idx = [labels.index(i) for i in observations]
    k = kernel[np.ix_(idx,idx)] + 1.e-8*np.eye(len(idx))
    weights = np.linalg.solve(k,kernel[idx])
    improvement = target @ weights - target.max()
    std = np.sqrt(np.maximum(1.-np.sum(weights*kernel[idx],axis=0),1.e-16))
    z = improvement/std
    ei = scale*(improvement*ndtr(z)+std*np.exp(-.5*z*z)/np.sqrt(2*np.pi))
    picked = [dict(id=labels[i], expected_improvement=float(ei[i]), uncertainty=float(scale*std[i]))
              for i in np.argsort(-ei,kind="stable") if labels[i] not in observations][:batch]
    return dict(selected=picked, rejected=rejected, evaluated=len(observations))


def compare_design(candidates, initial, measurements, *, budget, seed, maximize=True):
    """Replay adaptive, one-shot and random orders on a common blind pool.

    Only revealed IDs enter the GP. Every failed call consumes one evaluation.
    The independent repeat is read *after* choosing each incumbent. Values
    and repeats must have a common declared target unit. The cost of the
    common initial observations is reported separately.
    """
    if type(budget) is not int or budget < 1 or type(seed) is not int:
        raise ValueError("Use a positive integer evaluation budget and integer seed")
    first = next_batch(candidates, observations=initial, batch=len(candidates),
                       maximize=maximize)
    ranked = [item["id"] for item in first["selected"]]
    if len(ranked) < budget or not set(ranked) <= measurements.keys():
        raise ValueError("Supply measured or failed outcomes for the feasible pool")
    if set(initial) & measurements.keys():
        raise ValueError("Keep initial observations separate from held-out candidates")
    units = {m.get("unit") for m in measurements.values() if m.get("value") is not None}
    if len(units) != 1 or not all(units):
        raise ValueError("One target unit required")
    random = np.random.default_rng(seed).permutation(len(ranked))
    results = {}
    for policy in ("adaptive", "one_shot", "random"):
        measured, history, failed = dict(initial), [], {}
        for step in range(budget):
            if policy == "adaptive":
                pool = [c for c in candidates if c["id"] not in failed]
                batch = next_batch(pool, observations=measured, batch=1,
                                   maximize=maximize)
                label = batch["selected"][0]["id"]
            else:
                label = ranked[random[step] if policy == "random" else step]
            row = measurements[label]
            if row.get("value") is None:
                failed[label] = row.get("reason") or "missing_target"
            elif not np.isfinite(row["value"]):
                raise ValueError("A nonfinite target must be recorded as a failure")
            else:
                measured[label] = float(row["value"])
            best = (max if maximize else min)(measured, key=measured.get)
            history.append(dict(candidate=label, best=best, value=measured[best]))
        winner = history[-1]["best"]
        repeat = measurements.get(winner, {}).get("repeat")
        if repeat is not None and not np.isfinite(repeat):
            raise ValueError("Invalid held-out repeat")
        results[policy] = dict(history=history, failed=failed, best=winner,
                               repeat=repeat, success_fraction=1-len(failed)/budget)
    return dict(arms=results, excluded=first["rejected"], unit=units.pop(),
                seed=seed, initial_count=len(initial), budget=budget)
