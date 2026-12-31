"""Residence-weighted moments and finite-window transport of committed AKMC jumps."""

from __future__ import annotations

import numpy as np

from canvas.diffusion.transport import time_average


def _moment(times, jumps, duration, lags):
    """Integrate a single vector process, including a censored terminal dwell.

    The shared KMC integrator uses the last event time as the end of the
    observation. A zero jump at the optional horizon only closes that interval.
    It is not added to the physical event list or to any event counts.
    """
    rows = np.zeros((len(times) + int(duration > times[-1]), 6))
    rows[:len(times), 0] = times
    rows[:len(times), 3:] = jumps
    rows[-1, 0] = duration
    rows[:, 1] = 1  # One labeled tracer, or the already summed vector process.
    return np.array([time_average(rows, 1, tau)[0] for tau in lags])


def _estimate(lags, moments, projection, count, duration):
    """Fit M(tau) = M0 + 2 D tau in the periodic subspace.

    Screening a finite lag window cannot establish convergence. The event
    count, time support and local log slope are diagnostics only. The fit has
    a free intercept. No negative eigenvalue is clipped or reflected.
    """
    info = {"moving_events": count}
    if not np.any(projection):
        info["reason"] = "nonperiodic system"
    elif count < 100:
        info["reason"] = "fewer than 100 moving events"
    elif lags[-1] > duration / 10:
        info["reason"] = "fewer than ten maximum-lag intervals"
    else:
        projected = projection @ moments @ projection.T
        trace = np.trace(projected, axis1=1, axis2=2)
        if np.all(trace > 0):
            x = np.log(lags)
            x -= x.mean()
            exponent = (x @ np.log(trace)) / (x @ x)
            info["log_slope"] = float(exponent)
            if 0.75 <= exponent <= 1.25:
                # Centering and scaling prevents loss of rank for tiny lags.
                x = (lags - lags.mean()) / lags[-1]
                slope = np.einsum("k,kij->ij", x, projected) / (x @ x)
                # 1 Å² = 1e-20 m². The tensor relation has no factor of d.
                tensor = 0.5e-20 * (slope + slope.T) / (2 * lags[-1])
                values = np.linalg.eigvalsh(tensor)
                if values[-1] > 0 and values[0] >= -1e-12 * values[-1]:
                    info["reason"] = "finite-window estimate only"
                    return info, tensor
                info["reason"] = "indefinite or nonpositive diffusion estimate"
                return info, None
        info["reason"] = "positive diffusive growth is unresolved"
    return info, None


def analyze_transport(structure, events, duration_s, *, active=None, lags_s=None):
    """Compute exact time-origin averages on one labeled, fixed-cell trajectory.

    A jump holds all N atoms' unwrapped Cartesian displacements (N, 3) in Å
    at **one** time (s). At lag tau, the integral is over 0 <= t < T - tau.
    Tracer moments average outer products of individual displacements. The
    collective moment uses the outer product of their sum divided by the
    number of active atoms, retaining all cross terms. Neither is charge
    weighted. A separate vacancy process requires an explicit jump vector
    per event. Raw moments remain Cartesian even for partial periodicity.

    The result contains moments_A2 (lag, 3, 3) and only supported finite-window
    estimates in diffusivity_m2_s (3, 3), with diagnostics per process.
    """
    duration = float(duration_s)
    times = np.array([event["time_s"] for event in events], float)
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("AKMC duration must be finite and nonnegative")
    if len(events) and (
        not np.isfinite(times).all() or times[0] <= 0 or times[-1] > duration
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Require increasing event times in (0, duration_s]")
    mask = np.asarray(structure.selective_mask if active is None else active, bool)
    if mask.shape != (structure.num_atoms, 3):
        raise ValueError("Expected an active mask of shape (N, 3)")
    mobile = mask.any(axis=1)
    count = int(mobile.sum())
    lags = np.asarray([] if lags_s is None else lags_s, float)
    if lags.ndim != 1 or (lags.size and (
        lags.size < 3 or not np.isfinite(lags).all()
        or lags[0] <= 0 or np.any(np.diff(lags) <= 0)
    )):
        raise ValueError("Use at least three strictly increasing positive lags")
    result = {
        "status": "insufficient_sampling",
        "active_atoms": count,
        "lags_s": np.array([], float),
        "moments_A2": {},
        "diffusivity_m2_s": {},
        "diagnostics": {},
    }
    if not count or len(events) < 2:
        result["reason"] = "need active atoms and at least two committed jumps"
        return result
    if not lags.size:
        lags = np.arange(1, 9) * (duration / max(16, len(events)))
    if lags[-1] >= duration or lags[0] <= 0:
        result["reason"] = "lag window outside the observed time range"
        return result
    result["lags_s"] = lags
    vectors = np.asarray([e["displacement"] for e in events], float)
    if vectors.shape != (len(events), *mask.shape) or not np.isfinite(vectors).all():
        raise ValueError("Require finite unwrapped (steps, N, 3) jumps")
    vectors = vectors[:, mobile]
    # Reuse the common exact integral per vector. Sequentially appending
    # simultaneous atomic moves would introduce artificial intermediate states.
    moments = result["moments_A2"]
    moments["tracer"] = sum(
        _moment(times, moves, duration, lags) for moves in vectors.transpose(1, 0, 2)
    ) / count
    collective = vectors.sum(axis=1)
    moments["collective"] = _moment(times, collective, duration, lags) / count
    moving = {
        "tracer": np.any(vectors != 0, axis=(1, 2)),
        "collective": np.any(collective != 0, axis=1),
    }
    vacancy = [e.get("vacancy_displacement") for e in events]
    if all(v is not None for v in vacancy):
        vacancy = np.asarray(vacancy, float)
        if vacancy.shape != (len(events), 3) or not np.isfinite(vacancy).all():
            raise ValueError("Require finite vacancy jumps of shape (steps, 3)")
        moments["vacancy"] = _moment(times, vacancy, duration, lags)
        moving["vacancy"] = np.any(vacancy != 0, axis=1)
    else:
        result["diagnostics"]["vacancy"] = {
            "reason": "no complete single-vacancy assignment"
        }

    # The periodic rows of the lattice can be oblique or rotated in space.
    basis = np.asarray(structure.lattice)[np.asarray(structure.pbc, bool)]
    q, _ = np.linalg.qr(basis.T, mode="reduced")
    projection = q @ q.T
    result["periodic_projector"] = projection
    for name, tensor in moments.items():
        info, estimate = _estimate(
            lags, tensor, projection, int(moving[name].sum()), duration
        )
        result["diagnostics"][name] = info
        if estimate is not None:
            result["diffusivity_m2_s"][name] = estimate
            result["status"] = "finite_window_only"
    return result
