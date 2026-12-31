"""Fixed-lag KMC diagnostics across independent continuous-time paths."""

from pathlib import Path

import numpy as np
from scipy.stats import t as student

from canvas.io.checkpoint import atomic_dump_json

from .engine import run_diffusion
from .transport import host_transport


def _interval(samples):
    """Marginal Student intervals for an equal-weight mean over independent runs."""
    values = np.asarray(samples, float)
    n = len(values)
    mean = values.mean(axis=0)
    result = dict(mean=mean.tolist(), n=n, standard_error=None, interval95=None)
    if n >= 3:
        se = values.std(axis=0, ddof=1)/np.sqrt(n)
        margin = student.ppf(.975, n-1)*se
        result.update(standard_error=se.tolist(),
                      interval95=[(mean-margin).tolist(), (mean+margin).tolist()])
    return result


def run_replicas(host, params, temperatures, seeds, directory, fractions=(.5, 1.)):
    """Run one independent KMC per (temperature, seed) with isolated checkpoints.

    Scan nested event-count prefixes at the same lag times (s). A prefix
    ending before the longest lag has no estimate. Never treat correlated
    prefixes of a trajectory as independent samples. The individual walk
    estimators use the exact duration of valid time origins at each lag.
    """
    from .schema import resolve_diffusion_params

    params = resolve_diffusion_params(params)
    temperatures = list(temperatures)
    seeds = list(seeds)
    fractions = list(fractions)
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(i) is not int or i < 0 for i in seeds)):
        raise ValueError("Provide distinct nonnegative integer seeds")
    if (not temperatures or len(set(temperatures)) != len(temperatures)
            or not np.isfinite(temperatures).all() or min(temperatures) <= 0):
        raise ValueError("Expected distinct positive finite temperatures")
    if (not fractions or not np.isfinite(fractions).all() or min(fractions) <= 0
            or fractions[-1] != 1 or np.any(np.diff(fractions) <= 0)):
        raise ValueError("Use increasing fractions ending at 1")
    if not params.get("kmc_steps") or not params.get("lags_s"):
        raise ValueError("Specify kmc_steps and fixed lags_s")
    report = []
    for temp in temperatures:
        scans = [[] for _ in fractions]
        for seed in seeds:
            folder = Path(directory)/f"T{float(temp)}"/f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            ck = folder/"checkpoint.json"
            controls = dict(params, temperature_k=temp, random_seed=seed,
                            checkpoint_file=str(ck), output_prefix=str(folder/"kmc"),
                            resume_calc=bool(params.get("resume_calc") and ck.exists()))
            if ck.exists() and not controls["resume_calc"]:
                raise FileExistsError(ck)
            data = run_diffusion(host, controls)
            events = data["events"]
            for fraction, rows in zip(fractions, scans):
                prefix = events[:int(len(events)*fraction)]
                if not prefix or prefix[-1][0] <= params["lags_s"][-1]:
                    rows.append(dict(seed=seed, status="insufficient_duration"))
                    continue
                fit = data["transport"] if fraction == 1 else host_transport(
                    host, prefix, controls)
                rows.append(dict(seed=seed, status="window_fit_only",
                                 duration_s=prefix[-1][0], events=len(prefix), fit=fit))
        for fraction, rows in zip(fractions, scans):
            summary = {}
            if all("fit" in row for row in rows):
                for key in ("tracer_m2_s", "collective_m2_s", "jumps_per_particle_s",
                            "nernst_einstein_S_m", "einstein_S_m",
                            "nernst_einstein_sheet_S", "einstein_sheet_S"):
                    if key in rows[0]["fit"]:
                        summary[key] = _interval([r["fit"][key] for r in rows])
            report.append(dict(temperature_K=temp, fraction=fraction,
                               samples=rows, summary=summary))
        atomic_dump_json(report, Path(directory)/"replicas.json")
    return report
