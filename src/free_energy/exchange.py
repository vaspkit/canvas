"""Restartable replica exchange on a tabulated, bounded Cartesian CV."""

import hashlib
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp

from canvas.constants import KB_EV_PER_KELVIN
from canvas.core.response_fit import finite_array

from .adaptive import Hills


def _digest(value):
    text = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def replica_sampling(potential_curve, temperatures_k, edges, proposal_width,
                     seed, steps, equilibration, *, hills=None, checkpoint=None):
    """Run additional Metropolis sweeps with odd/even adjacent exchange.

    A single shared Gaussian bias may be built from the cold walker during
    burn-in only. Production starts after a separate frozen-bias relaxation.
    For B fixed, cold-slot weights are exp(B/kT), never applied to build-up
    frames. The returned ESS accounts for weights, not autocorrelation.
    """
    table = finite_array(potential_curve, 2)
    t = finite_array(temperatures_k, 1)
    grid = finite_array(edges, 1)
    if (table.shape[1] != 2 or len(table) < 4 or len(t) < 2 or min(t) <= 0
            or len(grid) < 3 or grid[0] < table[0, 0] or grid[-1] > table[-1, 0]
            or any(np.any(np.diff(x) <= 0) for x in (grid, t, table[:, 0]))
            or not 0 < proposal_width <= np.ptp(grid)
            or any(type(x) is not int or x < 0 for x in (steps, seed, equilibration))
            or not steps):
        raise ValueError("Check the ordered PES, temperature ladder, bins and schedule")
    curve = CubicSpline(*table.T, extrapolate=False)
    kt = t*KB_EV_PER_KELVIN
    build = 0
    bias = None
    if hills is not None:
        build, pace = hills["steps"], hills["interval"]
        if (not equilibration or type(build) is not int or type(pace) is not int
                or not 0 < pace <= build or not 0 < hills["height_ev"] < np.inf
                or not 0 < hills["width"] < np.inf):
            raise ValueError("Require positive hills and a frozen relaxation interval")
        bias = Hills(dict(hill_widths=[hills["width"]], method="metadynamics",
                          hill_height_ev=hills["height_ev"], bias_interval=pace,
                          sampling_steps=build), [False], kt[0])

    def correction(x):
        return bias.evaluate(np.array([x]))[0] if bias else 0.

    identity = _digest([1, table.tolist(), t.tolist(), grid.tolist(), proposal_width,
                        seed, equilibration, hills])
    rng = np.random.default_rng(seed)
    start = 0
    x = np.full(len(t), (grid[0]+grid[-1])/2)
    accepts = np.zeros(len(t)-1, int)
    attempts = np.zeros_like(accepts)
    samples = []
    if checkpoint is not None:
        state = checkpoint["state"]
        if state["identity"] != identity or _digest(state) != checkpoint["sha256"]:
            raise ValueError("Replica checkpoint or input identity mismatch")
        start = state["sweeps"]
        rng.bit_generator.state = state["rng"]
        x[:], accepts[:], attempts[:] = state["x"], state["accepts"], state["attempts"]
        samples = list(state["samples"])
        if bias and state["hills"]:
            bias.count = len(state["hills"])
            bias.rows[:bias.count] = state["hills"]
    for step in range(start+1, start+steps+1):
        trial = x + rng.uniform(-proposal_width, proposal_width, len(x))
        for i, y in enumerate(trial):
            if grid[0] <= y <= grid[-1]:
                du = curve(y)-curve(x[i])+correction(y)-correction(x[i])
                if du <= 0 or rng.random() < np.exp(-du/kt[i]):
                    x[i] = y
        for i in range((step-1) % 2 if len(t) > 2 else 0, len(t)-1, 2):
            j = i+1
            du = curve(x[i])-curve(x[j])+correction(x[i])-correction(x[j])
            log_ratio = (1/kt[i]-1/kt[j])*du
            attempts[i] += 1
            if log_ratio >= 0 or rng.random() < np.exp(log_ratio):
                x[i], x[j] = x[j], x[i]
                accepts[i] += 1
        if step <= build:
            bias.update(x[:1], step)
        elif step > build+equilibration:
            samples.append(float(x[0]))
    state = dict(identity=identity, rng=rng.bit_generator.state, sweeps=start+steps,
                 samples=samples, accepts=accepts.tolist(), attempts=attempts.tolist(),
                 x=x.tolist(), hills=bias.rows[:bias.count].tolist() if bias else [])
    result = dict(checkpoint=dict(state=state, sha256=_digest(state)),
                  probability=None, weight_ess=None, samples=len(samples))
    if samples:
        lw = np.array([correction(y) for y in samples])/kt[0]
        w = np.exp(lw-logsumexp(lw))
        result.update(probability=np.histogram(samples, bins=grid, weights=w)[0],
                      weight_ess=1/(w @ w))
    return result
