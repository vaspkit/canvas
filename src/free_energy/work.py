"""Bidirectional, equilibrium-start switching work in eV per simulated system."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

from canvas.constants import KB_EV_PER_KELVIN


def switching_work(forward, reverse, *, minimum_effective, bootstrap, seed):
    """Match pulling protocols and fit Crooks' relation by logistic likelihood.

    Equal numbers of independent forward and reverse trials are required.
    Return directional diagnostics even when the bidirectional fit is withheld.
    """
    if (len(forward) != len(reverse) or len(forward) < 2 or type(bootstrap) is not int
            or bootstrap < 2 or not np.isfinite(minimum_effective) or minimum_effective < 2):
        raise ValueError("Pair two or more independent trials with an effective-count target.")
    ref = forward[0]
    kt = KB_EV_PER_KELVIN*ref["temperature_k"]
    if not 0 < kt < np.inf or not ref["protocol"]:
        raise ValueError("Require a named protocol and positive finite temperature.")
    samples = []
    for runs, direction in ((forward,"forward"),(reverse,"reverse")):
        values = []
        if len(set(row["seed"] for row in runs)) != len(runs):
            raise ValueError("Repeated seeds within one protocol.")
        for row in runs:
            if row["direction"] != direction or not row["equilibrated"]:
                raise ValueError("Require equilibrium starts in the stated directions.")
            for key in ("protocol","temperature_k","dt_fs","stiffness","cv","pbc",
                        "lattice_a","elements","friction_per_fs"):
                if row[key] != ref[key]:
                    raise ValueError("Incompatible pulling protocols.")
            centers = row["centers"] if direction == "forward" else row["centers"][::-1]
            work = np.asarray(row["cumulative_work_ev"],float)
            if (centers != ref["centers"] or len(centers) < 2 or work.shape != (len(centers),)
                    or not np.isfinite(work).all() or work[0] != 0):
                raise ValueError("Require exactly reversed centers and work starting at zero.")
            values.append(work[-1])
        samples.append(values)
    wf, wr = np.asarray(samples)
    logw = -np.asarray(samples)/kt
    jar = -kt*(logsumexp(logw,axis=1)-np.log(len(wf)))
    ess = np.exp(2*logsumexp(logw,axis=1)-logsumexp(2*logw,axis=1))

    def crooks(a,b):
        lo, hi = min(min(a),-max(b)), max(max(a),-min(b))
        return brentq(lambda df: expit((df-a)/kt).sum()-expit((-df-b)/kt).sum(), lo, hi)

    overlap = max(min(wf),-max(wr)) <= min(max(wf),-min(wr))
    out = dict(jarzynski_forward_ev=jar[0], jarzynski_reverse_ev=-jar[1],
               work_ev=samples, effective_count=ess.tolist(), empirical_overlap=bool(overlap),
               crooks_ev=None, interval_ev=None, status="unresolved")
    if overlap and min(ess) >= minimum_effective*(1-1e-12):
        df = crooks(wf,wr)
        rng = np.random.default_rng(seed)
        estimates = [crooks(rng.choice(wf,len(wf)),rng.choice(wr,len(wr))) for _ in range(bootstrap)]
        out.update(crooks_ev=df, interval_ev=np.percentile(estimates,[2.5,97.5]).tolist(),
                   dissipation_ev=[wf.mean()-df,wr.mean()+df], status="candidate")
    return out


def compare_switching(protocols, *, minimum_effective, bootstrap, seed,
                      max_duration_fs):
    """Rank sampled, matched pulling schedules by bidirectional dissipation.

    Require the same system identity and endpoint biases, with labelled
    independent trials per schedule. Select only among overlap-qualified
    protocols within the supplied time budget. This discrete comparison
    does not establish a global optimum or equilibrate the initial states.
    """
    if len(protocols) < 2 or not 0 < max_duration_fs < np.inf:
        raise ValueError("Compare at least two schedules under a finite time budget.")
    controls = ("temperature_k", "cv", "stiffness", "elements", "pbc",
                "lattice_a", "friction_per_fs", "dt_fs")
    reference = None
    trials, results = set(), []
    generators = np.random.SeedSequence(seed).spawn(len(protocols))
    for group, rng in zip(protocols, generators):
        fwd, rev = group["forward"], group["reverse"]
        if not fwd or not group.get("system_id"):
            raise ValueError("Specify the physical system identity for each ensemble.")
        sample = fwd[0]
        centers = np.asarray(sample["centers"], float)
        dt = float(sample["dt_fs"])
        if (centers.ndim != 1 or len(centers) < 2 or not np.isfinite(centers).all()
                or not 0 < dt < np.inf or centers[0] == centers[-1]):
            raise ValueError("Supply distinct finite endpoints and a positive timestep.")
        info = [group["system_id"], centers[0], centers[-1], len(fwd)]
        info.extend(sample[key] for key in controls)
        if reference is not None and info != reference:
            raise ValueError("Changing the system, trial count or endpoints is not allowed.")
        reference = info
        if any(sample["protocol"] == r["protocol"] for r in results):
            raise ValueError("Use distinct protocol names.")
        for row in [*fwd, *rev]:
            if row["seed"] in trials or row["seed"] is None:
                raise ValueError("Use independent, identified trials across the comparison.")
            trials.add(row["seed"])
        estimate = switching_work(fwd, rev, minimum_effective=minimum_effective,
                                  bootstrap=bootstrap, seed=rng)
        duration = dt*(len(centers)-1)
        # The reversible contribution cancels between matched opposite
        # directions, so the mean dissipated work is (mean Wf + mean Wr)/2.
        loss = float(np.mean(estimate["work_ev"]))
        results.append(dict(protocol=sample["protocol"], duration_fs=duration,
                            mean_speed_per_fs=float((centers[-1]-centers[0])/duration),
                            dissipation_ev=loss, estimate=estimate,
                            eligible=bool(duration <= max_duration_fs and loss >= 0
                                          and estimate["status"] == "candidate")))
    eligible = [r for r in results if r["eligible"]]
    choice = None
    if len(eligible) > 1:
        intervals = [r["estimate"]["interval_ev"] for r in eligible]
        if max(x[0] for x in intervals) <= min(x[1] for x in intervals):
            choice = min(eligible, key=lambda x: (x["dissipation_ev"], x["duration_fs"]))
    return dict(system_id=reference[0], schedules=results,
                selected=choice["protocol"] if choice else None)
