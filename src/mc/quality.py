"""Review recorded chain statistics and finite-state balance without sampling."""

import numpy as np

from canvas.io.quality_evidence import criterion, finite, missing, sensitivity
from canvas.soec.sampling import effective_samples


def evaluate(task, f, params):
    """Check reversible fluxes only for explicitly supplied stationary models."""
    meta = f.get("extra_metadata") or {}
    out = {
        "equilibrium": missing("Check independent replicas and sizes."),
        "balance": missing(
            "Need equilibrium populations and transition probabilities or rates."
        ),
        "energy_ess": missing(
            "Need a stationary, uniformly spaced, fluctuating history."
        ),
    }
    if "acceptance_rates" in f and np.size(f["acceptance_rates"]):
        rates = finite(f["acceptance_rates"])
        out["acceptance"] = criterion(((rates >= 0) & (rates <= 1)).all())
    if f.get("steps") is not None and f.get("energies") is not None:
        steps, e = finite(f["steps"]), finite(f["energies"])
        if steps.shape != e.shape or e.ndim != 1 or np.any(np.diff(steps) <= 0):
            raise ValueError("Invalid MC series.")
        t = f.get("temperatures")
        if (
            len(e) >= 4
            and np.ptp(e) > 0
            and np.ptp(np.diff(steps)) == 0
            and (t is not None and finite(t).shape == steps.shape and np.ptp(t) == 0)
        ):
            count = effective_samples(e[:, None])
            if count:
                out["energy_ess"] = dict(
                    status="WARNING" if count < 2 else "PASS",
                    value=count,
                    correlation_length_samples=len(e) / count,
                    half_means=[float(np.mean(b)) for b in np.array_split(e, 2)],
                    criterion="Effective count only, conditional on stationarity.",
                )
    if "energy_ess" in out and "half_means" in out["energy_ess"]:
        early, late = out["energy_ess"]["half_means"]
        out["energy_drift"] = sensitivity(
            late - early,
            meta.get("energy_drift_limit"),
            criterion="Change of half-series means",
        )
    if "physical_time_s" in meta:
        elapsed = float(finite(meta["physical_time_s"]))
        out["kmc_time"] = criterion(elapsed > 0, value=elapsed, unit="s")
    if "equilibrium_probabilities" in meta:
        p = finite(meta["equilibrium_probabilities"])
        kinetic = "rates_per_second" in meta
        key = "rates_per_second" if kinetic else "transition_matrix"
        if key in meta:
            mat = finite(meta[key])
            if (
                p.ndim != 1
                or mat.shape != (len(p), len(p))
                or np.any(mat < 0)
                or np.any(p < 0)
                or abs(sum(p) - 1) > 1e-12
            ):
                raise ValueError("Invalid probability or transition table.")
            if kinetic:
                if np.any(mat.diagonal() != 0):
                    raise ValueError("Use off-diagonal event rates with zero diagonal.")
            elif np.max(abs(mat.sum(axis=1) - 1)) > 1e-12:
                raise ValueError("Transition rows must sum to one.")
            flux = p[:, None] * mat
            out["balance"] = sensitivity(
                np.max(abs(flux - flux.T)),
                meta.get("balance_limit"),
                unit="s^-1" if kinetic else "probability",
            )
    for name in ("replica", "size"):
        if name + "_means" in meta:
            values = finite(meta[name + "_means"])
            if len(values) > 1:
                out[name + "_sensitivity"] = sensitivity(
                    np.ptp(values), meta.get(name + "_limit")
                )
    return out
