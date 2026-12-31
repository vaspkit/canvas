"""Uniform test-particle insertion into a frozen reference configuration."""
import numpy as np
from scipy.special import logsumexp

from canvas.constants import EV_TO_JOULE


def insertions(engine):
    """Estimate excess mu and, for an empty host, zero-loading Henry weight.

    Use an independent stream to avoid perturbing the sampled Markov chain.
    A single geometry is not a thermal average over a flexible framework.
    """
    n = engine.p.widom_trials
    rng = engine.rng
    reference = engine.p.guest_reference_ev or {}
    out = {}
    try:
        engine.rng = np.random.default_rng(
            np.random.SeedSequence(engine.p.random_seed, spawn_key=(401,))
        )
        for name in engine.names:
            logs = np.empty(n)
            for j in range(n):
                guest = (engine.next_id, name, engine._draw(name))
                delta = engine.evaluate(engine.guests+[guest])-engine.energy
                logs[j] = (reference.get(name, 0.)-delta)/engine.kt
            log_w = float(logsumexp(logs)-np.log(n))
            weights = np.exp(logs-logs.max())
            ess = weights.sum()**2/(weights@weights)
            row = dict(mu_ex_ev=-engine.kt*log_w, log_mean_weight=log_w,
                       trials=n, effective_trials=ess,
                       status="estimate" if ess >= 20 else "insufficient_sampling")
            if not engine.guests:
                # Mean count per Pa of ideal gas at infinite dilution.
                log_h = log_w+np.log(engine.volume*1e-30/(engine.kt*EV_TO_JOULE))
                row["log_henry_count_pa"] = log_h
                if -708 < log_h < 709:
                    row["henry_count_pa"] = np.exp(log_h)
            out[name] = row
    finally:
        engine.rng = rng
    return out
