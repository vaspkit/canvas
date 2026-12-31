"""Finite-temperature polarization and conditional local pyroelectric slopes."""

from collections import defaultdict
from itertools import groupby

import numpy as np
from scipy.stats import t as student

from canvas.io.json_files import digest_file
from canvas.polarization.normalization import E_A2_TO_C_M2

from .sampling import directions, frames, rotation, sample


def _vector(value):
    a = np.asarray(value.split(), dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite Cartesian components")
    return a


def _correlation(values):
    """Initial positive pair estimate of statistical inefficiency in samples."""
    x = values - values.mean()
    n = len(x)
    if n < 4 or np.ptp(values) == 0:
        return None, None
    spec = np.fft.rfft(x, n=2 * n)
    cov = np.fft.irfft(abs(spec) ** 2, n=2 * n)[:n]
    rho = cov / cov[0]
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    end = next((i for i, v in enumerate(pairs) if v <= 0), len(pairs))
    g = max(1.0, 2 * float(pairs[:end].sum()) - 1)
    return g / 2, n / g


def summarize(rows, block):
    """Average normalized samples, keeping signed and absolute statistics distinct."""
    kept = [r for r in rows if r["production"]]
    times = np.diff([r["time_fs"] for r in rows])
    if len(kept) < 2 or not np.allclose(times, times[0], atol=1e-9, rtol=1e-9):
        raise ValueError("Require >=2 production frames and uniform sampling times")
    values = np.array([r["p"] for r in kept])
    z = np.array([r["signed"] for r in kept])
    tau, eff = _correlation(z)
    count = len(z) // block
    blocks = z[: count * block].reshape(count, block).mean(axis=1)
    return dict(
        frames=len(z),
        interval_fs=float(times[0]),
        mean_p=values.mean(0).tolist(),
        mean_magnitude=float(np.linalg.norm(values, axis=1).mean()),
        signed=float(z.mean()),
        corotating=float(np.mean([r["corotating"] for r in kept])),
        reversal=bool(z.min() <= 0 <= z.max()),
        tau_samples=tau,
        effective_samples=eff,
        block_means=blocks.tolist(),
        block_size=block,
        unused_tail=len(z) % block,
        block_se=float(blocks.std(ddof=1) / np.sqrt(count)) if count >= 2 else None,
    )


def _summary(temp, replicas):
    keys = ("mean_p", "signed", "mean_magnitude", "corotating")
    avg = {k: np.mean([r[k] for r in replicas], axis=0).tolist() for k in keys}
    n = len(replicas)
    signed = [r["signed"] for r in replicas]
    sd = float(np.std(signed, ddof=1)) if n > 1 else None
    return dict(
        target_k=temp,
        replicas=n,
        **avg,
        replica_sd=sd,
        se=sd / np.sqrt(n) if n > 1 else replicas[0]["block_se"],
        reversal=any(r["reversal"] for r in replicas) or min(signed) <= 0 <= max(signed)
    )


def slopes(table, confirmed):
    """Fit local linear slopes to independent temperature points, in SI per K."""
    results = []
    for i, row in enumerate(table):
        fits = []
        reason = (
            "confirm a reversible single-phase branch"
            if not confirmed
            else "need three temperatures"
        )
        for width in (3, 5):
            if not confirmed or len(table) < width:
                break
            begin = min(max(i - width // 2, 0), len(table) - width)
            window = table[begin : begin + width]
            y = np.array([r["signed"] for r in window])
            x = np.array([r["target_k"] for r in window], float)
            if any(r["reversal"] for r in window) or y.min() <= 0 <= y.max():
                reason = "zero crossing or reversal"
                break
            x0 = x - x.mean()
            weights = x0 / (x0 @ x0)
            slope = float(weights @ y)
            ci = None
            if all(r["replicas"] > 1 and r["se"] is not None for r in window):
                v = (weights * np.array([r["se"] for r in window])) ** 2
                df = np.array([r["replicas"] - 1 for r in window])
                if v.sum() > 0:
                    dof = v.sum() ** 2 / (v @ (v / df))
                    half = float(student.ppf(0.975, dof) * np.sqrt(v.sum()))
                    ci = [slope - half, slope + half]
            fits.append(dict(window_k=x.tolist(), degree=1, slope=slope, ci95=ci))
        results.append(
            dict(
                target_k=row["target_k"],
                slope=fits[0]["slope"] if fits else None,
                fits=fits,
                reason=None if fits else reason,
            )
        )
    return results


def temperature_scan(cell, potential, p, prefix):
    """Analyze a native or external trajectory using the instantaneous volume."""
    path = p["polar_trajectory"] or sample(cell, potential, p, prefix)
    infer = p["polar_reinfer"]
    if infer and not hasattr(potential, "electric_response"):
        raise ValueError("Reinference requires MACE-Field")
    model_hash = digest_file(potential.model_path) if infer else None
    axis = directions(p["polar_axis"])[0]
    samples = []
    stats = []
    grouped = defaultdict(list)
    conditions = None
    seen = set()
    initial = None
    for run, segment in groupby(frames(path), key=lambda row: row[0]):
        rows = []
        labels = None
        for _, step, time, frame, meta in segment:
            default = (p["polar_temperatures"] or [0])[0]
            temp = float(meta.get("target_k", default))
            seed = int(meta.get("seed", run))
            if (
                not temp > 0
                or not np.isfinite(temp)
                or default
                and p["polar_trajectory"]
                and default != temp
            ):
                raise ValueError(
                    "Specify target_k or one matching polar_temperatures value"
                )
            field = _vector(meta.get("field_v_a", "0 0 0"))
            source = meta.get("dipole_source")
            head = meta.get("head")
            if infer:
                if not np.array_equal(field, potential.electric_field):
                    raise ValueError("Trajectory and response electric fields differ")
                if source and (source != model_hash or head != potential.dataset_type):
                    raise ValueError("Mismatched checkpoint or head for reinference")
                source, head = model_hash, potential.dataset_type
                dipole = frame.volume * np.asarray(
                    potential.electric_response(frame, tensors=False)[
                        "polarization_e_a2"
                    ]
                )
            else:
                if not source or "dipole_e_a" not in meta:
                    raise ValueError(
                        "Supply dipole_e_a and dipole_source, or use polar_reinfer"
                    )
                dipole = _vector(meta["dipole_e_a"])
            ensemble = meta.get("ensemble", p["polar_ensemble"])
            pressure = float(meta.get("pressure_gpa", p["polar_pressure"]))
            if ensemble not in ("nvt_bussi", "npt_mtk") or not np.isfinite(pressure):
                raise ValueError("Unsupported ensemble or pressure")
            current = dict(
                ensemble=ensemble,
                cell_mode=(
                    meta.get("cell_mode", p["polar_cell_mode"])
                    if ensemble == "npt_mtk"
                    else "fixed"
                ),
                pressure_gpa=pressure if ensemble == "npt_mtk" else None,
                field_v_a=field.tolist(),
                dipole_source=source,
                head=head,
                dtype=meta.get("dtype"),
                axis=axis.tolist(),
            )
            if ensemble == "npt_mtk" and current["cell_mode"] not in (
                "isotropic",
                "anisotropic",
                "flexible",
            ):
                raise ValueError("Unsupported NPT cell mode")
            if initial is None:
                initial = frame.lattice.copy()
                conditions = current
            if current != conditions or (
                ensemble == "nvt_bussi"
                and not np.allclose(frame.lattice, initial, atol=1e-9, rtol=0)
            ):
                raise ValueError(
                    "Mixed fields, models or mechanical conditions in temperature scan"
                )
            equil = int(meta.get("equil", p["polar_equil"]))
            if rows and (temp, seed, equil) != labels or equil < 0:
                raise ValueError("Inconsistent replica target, seed or thermalization")
            labels = temp, seed, equil
            polar = dipole * E_A2_TO_C_M2 / frame.volume
            actual = float(meta["actual_k"]) if "actual_k" in meta else None
            if actual is not None and (not np.isfinite(actual) or actual < 0):
                raise ValueError("Expected finite nonnegative temperature in K")
            if not np.isfinite(polar).all():
                raise ValueError("Invalid instantaneous polarization")
            rows.append(
                dict(
                    run=run,
                    step=step,
                    time_fs=time,
                    production=step >= equil,
                    actual_k=actual,
                    target_k=temp,
                    volume_a3=frame.volume,
                    dipole_e_a=dipole.tolist(),
                    p=polar.tolist(),
                    signed=float(polar @ axis),
                    corotating=float(polar @ rotation(initial, frame.lattice) @ axis),
                )
            )
        if seed in seen:
            raise ValueError("Each replica needs a distinct seed")
        seen.add(seed)
        samples.extend(rows)
        record = dict(
            run=run,
            target_k=temp,
            seed=seed,
            equil_steps=equil,
            **summarize(rows, p["polar_block"])
        )
        stats.append(record)
        grouped[temp].append(record)
    table = [_summary(t, grouped[t]) for t in sorted(grouped)]
    return dict(
        fe_mode="temperature_scan",
        status="sampled",
        schema_version=1,
        units=dict(p="C/m2", pyroelectric="C/m2/K", time="fs", dipole="e angstrom"),
        conditions=conditions,
        samples=samples,
        replicas=stats,
        temperatures=table,
        pyroelectric=slopes(table, p["reversible_branch"]),
        diagnostics=dict(
            short_blocks=[r["run"] for r in stats if len(r["block_means"]) < 2],
            reversible_branch=p["reversible_branch"],
            convergence="not established",
        ),
        provenance=dict(
            trajectory_sha256=digest_file(path),
            source=(
                "reinferred"
                if infer
                else "stored" if p["polar_trajectory"] else "online"
            ),
        ),
    )
