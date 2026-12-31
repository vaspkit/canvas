"""Equilibrium diagnostics in sampled attempts, including rejected moves."""

import numpy as np
from scipy.stats import norm, rankdata


def chain_stats(samples):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite scalar samples")
    y = x - x.mean()
    n = len(x)
    ac = np.fft.irfft(abs(np.fft.rfft(y, 2*n))**2)[:n]
    tau = error = None
    blocks = 0
    if ac[0] > 0 and np.ptp(x) > 0:
        stop = next((i for i in range(1, n) if ac[i] <= 0), n)
        tau = float(1+2*ac[1:stop].sum()/ac[0])
        size = int(np.ceil(5*tau))
        blocks = n//size
        if blocks >= 8:
            means = x[:size*blocks].reshape(blocks, size).mean(axis=1)
            if means.std() > 0:
                error = means.std(ddof=1)/np.sqrt(blocks)
    return dict(mean=x.mean(), variance=x.var(), standard_error=error,
                blocks=blocks, tau_samples=tau, effective_samples=n/tau if tau else None,
                status="insufficient_sampling" if error is None else "estimated")


def diagnose(chains, *, max_error, min_blocks=20, min_effective_samples=1000):
    """Equal-weight replicas. Use common tail length only for split R-hat."""
    xs = [np.asarray(x, float) for x in chains]
    rows = [chain_stats(x) for x in xs]
    if not xs or not np.isfinite(max_error) or max_error <= 0:
        raise ValueError("Provide independent chains and a positive precision goal")
    means = np.array([r["mean"] for r in rows])
    se = means.std(ddof=1)/np.sqrt(len(xs)) if len(xs) > 1 else None
    ess = sum(r["effective_samples"] or 0 for r in rows)
    n = min(map(len, xs))//2
    rhat = None
    if n >= 2 and len(xs) >= 2:
        split = np.array([x[-2*n:] for x in xs]).reshape(-1, n)

        def ratio(values):
            # Blom rank transform across all split chains.
            z = norm.ppf((rankdata(values)-0.375)/(values.size+0.25))
            z = z.reshape(values.shape)
            w = z.var(axis=1, ddof=1).mean()
            if w == 0:
                return np.inf
            return np.sqrt(1-1/n+z.mean(axis=1).var(ddof=1)/w)

        value = max(ratio(split), ratio(abs(split-np.median(split))))
        if np.isfinite(value):
            rhat = float(value)
    ok = (len(xs) >= 4 and rhat is not None and rhat < 1.01
          and ess >= min_effective_samples and se <= max_error
          and all(r["blocks"] >= min_blocks and r["standard_error"] is not None
                  for r in rows))
    return dict(mean=means.mean(), standard_error=se, split_rhat=rhat,
                effective_samples=ess, chains=rows,
                status="passed" if ok else "insufficient_sampling")


def monitor(batches, *, max_batches, **criteria):
    """Each batch has shape (replicas, attempts, observables). Confirm separately."""
    history, consecutive, data = [], 0, None
    for _ in range(max_batches):
        batch = np.asarray(next(batches), float)
        if batch.ndim != 3 or not batch.shape[2]:
            raise ValueError("Expected replicas by samples by observables")
        data = batch if data is None else np.concatenate((data, batch), axis=1)
        confirm = consecutive == 2
        rows = [diagnose(x, **criteria) for x in
                (batch if confirm else data).transpose(2, 0, 1)]
        history.append(dict(confirm=confirm, results=rows))
        consecutive = consecutive+1 if all(r["status"] == "passed" for r in rows) else 0
        if consecutive == 3:
            return "passed", history
    return "insufficient_sampling", history


def canonical_heat(energies_ev, temperature_k):
    """Configurational heat capacity of the whole fixed-N cell in eV/K."""
    from canvas.constants import KB_EV_PER_KELVIN

    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Require positive temperature")
    return chain_stats(energies_ev)["variance"]/(KB_EV_PER_KELVIN*temperature_k**2)


def residence_average(values, end_times_s):
    """Average pre-event observables weighted by KMC residence times."""
    dt = np.diff(np.r_[0., end_times_s])
    if (not dt.size or not np.isfinite(dt).all() or min(dt) <= 0
            or len(dt) != len(values)):
        raise ValueError("Require one increasing end time per residence")
    return np.average(values, axis=0, weights=dt)


def _run_chain(potential, item):
    """Run one diagnostic batch with its own seed, prefix and atomic journal."""
    from .engine import run_mc_workflow

    struct, options = item
    return run_mc_workflow(struct, potential, options)


def run_monitored(struct, potential, p, resume, resources):
    """Check fixed-batch replicas and use a held-out final batch for confirmation.

    total_steps caps each chain including burn-in. A diagnostic target is
    an explicit column name and a maximum between-replica standard error.
    The returned structure belongs to replica zero, never a coordinate average.
    """
    from dataclasses import replace
    from pathlib import Path

    from canvas.core.execution import (
        _ordered_histories,
        current_execution,
        ordered_potential_map,
    )
    from canvas.io.checkpoint import atomic_dump_json

    if (p.mc_mode not in ("gcmc", "npt", "vcsgc", "gibbs") or p.random_seed is None
            or p.replica_exchange or p.scan_restart
            or p.extend_steps or p.extension_id):
        raise ValueError("Auto convergence needs a seeded, fixed equilibrium state")
    if (not p.convergence_targets or p.chain_count < 4 or p.batch_steps <= 0
            or p.batch_steps % p.sample_interval or p.min_blocks < 8
            or p.min_effective_samples < 1 or p.equilibration_steps < 0
            or p.equilibration_steps >= p.total_steps):
        raise ValueError("Check batch size, chain count, targets and sample interval")
    if any(not np.isfinite(v) or v <= 0 for v in p.convergence_targets.values()):
        raise ValueError("Each target needs a positive maximum standard error")
    full, rest = divmod(p.total_steps-p.equilibration_steps, p.batch_steps)
    if not full or rest:
        raise ValueError("Production must consist of whole diagnostic batches")
    grid = p.pressures or p.activity_factors
    if grid and len(grid) > 1:
        from .gcmc_result import GCMCResult

        if p.mc_mode != "gcmc":
            raise ValueError("Reservoir scans require GCMC")
        runs = []
        for i, seed in enumerate(np.random.SeedSequence(p.random_seed).spawn(len(grid))):
            point = replace(p, output_prefix=f"{p.output_prefix}_point{i:03d}",
                            random_seed=int(seed.generate_state(1)[0]))
            if p.pressures:
                point.pressures = [grid[i]]
                if p.fugacity_coefficients:
                    point.fugacity_coefficients = {
                        k: v[i] if isinstance(v, list) else v
                        for k, v in p.fugacity_coefficients.items()
                    }
            else:
                point.activity_factors = [grid[i]]
            runs.append(run_monitored(struct, potential, point, resume, resources))
        checks = [run.convergence for run in runs]
        result = GCMCResult.isotherm(runs, p)
        result.convergence = dict(
            points=checks,
            status=("passed" if all(c["status"] == "passed" for c in checks)
                    else "insufficient_sampling"),
        )
        atomic_dump_json(result.convergence, p.output_prefix+"_convergence.json")
        return result

    seeds = np.random.SeedSequence(p.random_seed).spawn(p.chain_count)
    settings = [replace(p, auto_convergence=False, auto_plot=False,
                        random_seed=int(seed.generate_state(1)[0]),
                        total_steps=p.equilibration_steps+p.batch_steps,
                        output_prefix=f"{p.output_prefix}_chain{i:03d}")
                for i, seed in enumerate(seeds)]
    # Multiple-try GCMC can batch independent insertion energies within a
    # chain. Otherwise distribute independent chain replicas, never moves.
    pool = current_execution(resources)
    inner = {}
    if pool["inference_batch"] > 1:
        inner, pool = pool, dict(num_workers=1, parallel_backend="serial")
    history = []
    consecutive = 0
    for b in range(full):
        jobs, arrays = [], []
        limit = p.equilibration_steps+(b+1)*p.batch_steps
        for child in settings:
            prefix = child.output_prefix
            path = Path(prefix+("_000" if grid else "")+"_checkpoint.json")
            recover = bool(b or (resume and path.exists()))
            options = child.to_dict()
            options.update(resume_calc=recover, **inner)
            if b:
                options.update(extend_steps=p.batch_steps, extension_id=f"batch-{b}")
            jobs.append((struct, options))
        # Wait for the full fixed-length batch before evaluating the stopping
        # criterion. ordered_potential_map preserves the seeded chain order.
        if p.mc_mode == "vcsgc":
            results = _ordered_histories(potential, _run_chain, jobs, pool,
                                         struct, p.total_steps * p.chain_count)
        else:
            results = list(ordered_potential_map(potential, _run_chain, jobs, pool))
        for r in results:
            names = (["step", "energy_ev", *r.species] if p.mc_mode == "gcmc"
                     else r.columns)
            lower = limit-p.batch_steps if consecutive == 2 else p.equilibration_steps
            rows = r.samples[(r.samples[:, 0] > lower) & (r.samples[:, 0] <= limit)]
            arrays.append(rows)
        checks = {}
        for key, error in p.convergence_targets.items():
            if key not in names[1:]:
                raise ValueError(f"Choose a convergence target from {names[1:]}")
            checks[key] = diagnose(
                [x[:, names.index(key)] for x in arrays], max_error=error,
                min_blocks=p.min_blocks, min_effective_samples=p.min_effective_samples,
            )
        history.append(dict(attempt=limit, confirmation=consecutive == 2, checks=checks))
        passed = all(v["status"] == "passed" for v in checks.values())
        consecutive = consecutive+1 if passed else 0
        if consecutive == 3:
            break
    result = results[0]
    result.convergence = dict(
        history=history, chain_seeds=[s.random_seed for s in settings],
        status="passed" if consecutive == 3 else "insufficient_sampling",
        stop_reason="confirmed" if consecutive == 3 else "budget",
    )
    atomic_dump_json(result.convergence, p.output_prefix+"_convergence.json")
    return result


def temperature_scan(struct, potential, params, temperatures_k, *, resume=False):
    """Monitor independent fixed-T points. Never reuse a previous point as burn-in.

    For molecular reservoirs, supply a separate standard chemical potential
    at each temperature by calling run_mc_workflow per temperature instead.
    """
    from .engine import run_mc_workflow

    temps = np.asarray(temperatures_k, float)
    seed = params.get("random_seed")
    if (temps.ndim != 1 or not temps.size or seed is None or not np.isfinite(temps).all()
            or np.any(temps <= 0) or params.get("pressures") is not None):
        raise ValueError("Require a seed and positive temperatures without a gas EOS")
    prefix = params.get("output_prefix", "mc")
    results = []
    for i, sub in enumerate(np.random.SeedSequence(seed).spawn(len(temps))):
        options = dict(params, output_prefix=f"{prefix}_T{i:03d}",
                       temperature_k=float(temps[i]), auto_convergence=True,
                       random_seed=int(sub.generate_state(1)[0]), resume_calc=resume)
        results.append(run_mc_workflow(struct, potential, options))
    return results


def residence_blocks(values, end_times_s, blocks):
    """Average pre-jump values over equal physical times, splitting straddling events.

    Each column is integrated against its residence in seconds. The resulting
    block means, not successive events, can be passed to diagnose for replicas.
    """
    x = np.asarray(values, float)
    ends = np.asarray(end_times_s, float)
    if (type(blocks) is not int or blocks < 2 or ends.ndim != 1 or not ends.size
            or x.ndim not in (1, 2) or len(x) != len(ends)
            or not np.isfinite(x).all() or not np.isfinite(ends).all()):
        raise ValueError("Invalid continuous-time series")
    times = np.r_[0., ends]
    dt = np.diff(times)
    if min(dt) <= 0:
        raise ValueError("Residence times must be positive")
    grid = np.linspace(0., ends[-1], blocks+1)
    out = []
    for column in x.reshape(len(x), -1).T:
        integral = np.r_[0., np.cumsum(dt*column)]
        out.append(np.diff(np.interp(grid, times, integral))/np.diff(grid))
    return np.asarray(out).T if x.ndim == 2 else out[0]
