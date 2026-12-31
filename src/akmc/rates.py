"""Classical transition-state rates and a rejection-free residence clock."""

import math

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN, PLANCK_CONSTANT_EV_S
from canvas.mc.kmc import sample_log_rates
from canvas.neb.kinetics import vineyard


def paired_rates(source, target, saddle, params):
    """Return the two directed rates through the same index-one saddle.

    Energies are total eV. The constrained spectra contain only stable ordinary
    frequencies (Hz), after removing the same permitted rigid motions. Vineyard
    takes h*f, not angular frequency. A failed spectrum must never silently use
    the constant prefactor.
    """
    thermal = KB_EV_PER_KELVIN * params["temperature_k"]
    if not math.isfinite(thermal) or thermal <= 0:
        raise ValueError("The thermal energy must be finite and positive")
    barriers = [saddle["energy_eV"] - state["energy_eV"]
                for state in (source, target)]
    if any(not math.isfinite(x) or x <= params["energy_tol"] for x in barriers):
        raise ValueError("Nonpositive or unresolved activation barrier")
    pair = []
    for i, state in enumerate((source, target)):
        if params["prefactor_mode"] == "vineyard":
            h = PLANCK_CONSTANT_EV_S
            log_nu = vineyard(np.asarray(state["frequencies_hz"]) * h,
                              np.asarray(saddle["frequencies_hz"]) * h)
        else:
            log_nu = math.log(params["attempt_frequency"])
        log_rate = log_nu - barriers[i] / thermal
        if not math.isfinite(log_rate):
            raise FloatingPointError("Nonfinite activation rate")
        prefactor = (math.exp(log_nu) if params["prefactor_mode"] == "vineyard"
                     else params["attempt_frequency"])
        if prefactor == 0:
            raise FloatingPointError("Unrepresentable prefactor")
        pair.append(dict(
            barrier_ev=barriers[i], reverse_barrier_ev=barriers[1-i],
            prefactor_hz=prefactor, log_prefactor=log_nu, log_rate=log_rate,
            rate=math.exp(log_rate), prefactor_mode=params["prefactor_mode"],
        ))
    delta = (target["energy_eV"] - source["energy_eV"]) / thermal
    residual = (pair[0]["log_rate"] - pair[1]["log_rate"]
                - (pair[0]["log_prefactor"] - pair[1]["log_prefactor"]) + delta)
    for i, row in enumerate(pair):
        row["balance_residual"] = (-1)**i * residual
    return pair


def total_rate(channels):
    """Total escape rate (s^-1). Keep log rates for the actual draw."""
    return math.fsum(edge["rate"] for edge in channels)


def draw(channels, rng):
    """Draw one event and dt = -ln(U)/sum(k) in seconds, in stable ID order."""
    total = total_rate(channels)
    if not math.isfinite(total) or total <= 0:
        raise FloatingPointError("No representable escape rate")
    edge, waiting = sample_log_rates(channels, [e["log_rate"] for e in channels], rng)
    return edge, waiting, total



def observed_rate_coverage(reference_rates, discoveries):
    """Compare independent searches to a fixed labelled reference rate table.

    Keys must already distinguish source basin, signed winding and saddle.
    Repeated hits add no flux. Unmatched discoveries remain explicit.
    """
    if not reference_rates or any(
            not math.isfinite(x) or x <= 0 for x in reference_rates.values()):
        raise ValueError("Expected positive reference rates in s^-1.")
    total = math.fsum(reference_rates.values())
    rows = []
    for seed, hits in discoveries.items():
        known = set(hits).intersection(reference_rates)
        rate = math.fsum(reference_rates[key] for key in known)
        rows.append(dict(seed=seed, attempts=len(hits), matched=len(known),
                         observed_rate_s_inv=rate, fraction=rate/total,
                         missing=sorted(reference_rates.keys()-known),
                         unmatched=sorted(set(hits)-reference_rates.keys())))
    return dict(reference_rate_s_inv=total, searches=rows,
                scope="observed_reference_channels_only")


def basin_escape(internal_s, exits_s, entry, *, uniforms=None, exit_jumps_a=None):
    """Exact joint escape law for a supplied finite transient basin.

    Rows are source states. Exit columns are channels. Optional renewal
    diffusion assumes each exit returns to the same entry in a translated
    copy and that all inter-cell displacement is carried by the exit.
    """
    from scipy.linalg import expm
    from scipy.optimize import brentq

    k, r = np.asarray(internal_s, float), np.asarray(exits_s, float)
    if (k.ndim != 2 or k.shape[0] != k.shape[1] or r.ndim != 2
            or len(r) != len(k) or not r.shape[1] or type(entry) is not int
            or not 0 <= entry < len(k) or np.any(np.diag(k) != 0)
            or any(not np.isfinite(x).all() or np.any(x < 0) for x in (k, r))):
        raise ValueError("Use nonnegative rates, zero internal diagonal and a valid entry.")
    q = k - np.diag(k.sum(1)+r.sum(1))
    try:
        n = np.linalg.solve(-q, np.eye(len(k)))
    except np.linalg.LinAlgError as e:
        raise ValueError("Every basin state must have a path to an exit.") from e
    b = n @ r
    if not np.allclose(b.sum(axis=1), 1., atol=1e-10, rtol=1e-10) or np.any(n < 0):
        raise ValueError("Ill-conditioned or non-transient basin.")
    p, mean, second = b[entry], n[entry].sum(), 2*(n[entry] @ n).sum()
    out = dict(exit_probability=p, mean_s=mean, variance_s2=second-mean**2)
    if uniforms is not None:
        u, v = uniforms
        if not (0 < u < 1 and 0 <= v < 1):
            raise ValueError("Use a time quantile in (0,1) and a channel draw in [0,1).")
        # Scale time by its mean so that the inversion also resolves ps events.
        def residual(z):
            return 1-expm(q*(mean*z))[entry].sum()-u
        z = brentq(residual, 0, 1/(1-u))
        t = mean*z
        density = expm(q*t)[entry] @ r
        weights = np.cumsum(density)
        if weights[-1] <= 0 or not np.isfinite(weights).all():
            raise ValueError("Numerically unresolved exit density.")
        out.update(waiting_s=t, exit_index=int(np.searchsorted(weights/weights[-1], v, side="right")))
    if exit_jumps_a is not None:
        jumps = np.asarray(exit_jumps_a, float)
        if jumps.shape != (len(p), 3) or not np.isfinite(jumps).all():
            raise ValueError("Supply one finite Cartesian displacement per exit.")
        velocity = p @ jumps/mean
        # E[T 1_exit=j] = (N² R)_ij. Preserve time/channel correlations.
        mixed = (n[entry] @ b) @ jumps
        cross = np.outer(velocity, mixed)
        cov = jumps.T @ (p[:, None]*jumps) - cross - cross.T + second*np.outer(velocity, velocity)
        out.update(renewal_velocity_a_s=velocity, renewal_diffusion_a2_s=cov/(2*mean))
    return out
