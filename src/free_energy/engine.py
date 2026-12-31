"""Numerically stable isothermal estimators with explicit overlap diagnostics."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import correlate
from scipy.special import logsumexp

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, PLANCK_CONSTANT_EV_S
from canvas.free_energy.schema import resolve_free_energy_params
from canvas.io.values import parse_bool as _parse_bool
from canvas.workflow.artifacts import atomic_write


def _array(values, ndim=1):
    a = np.asarray(values)
    if (
        a.ndim != ndim
        or not a.size
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected nonempty finite {ndim}D numeric data.")
    return a.astype(float)


def _sample_info(series):
    """Estimate autocorrelation inefficiency up to the first nonpositive lag."""
    x = np.asarray(series, dtype=float)
    centered = x - x.mean()
    if len(x) < 4 or np.ptp(x) == 0:
        return dict(count=len(x), inefficiency=None)
    cov = correlate(centered, centered, mode="full", method="fft")[len(x) - 1 :]
    stop = np.flatnonzero(cov <= 0)
    end = stop[0] if stop.size else len(x)
    g = 1 + 2 * cov[1:end].sum() / cov[0]
    return dict(count=len(x), inefficiency=float(g), effective_count=float(len(x) / g))


def _ti(p, kt):
    grid = _array(p["lambda_grid"])
    series = [_array(row) for row in p["derivatives_ev"]]
    if (
        len(series) != grid.size
        or grid[0] != 0
        or grid[-1] != 1
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError(
            "Use one derivative series per lambda, increasing from 0 to 1."
        )
    means = np.array([y.mean() for y in series])
    value = float(trapezoid(means, grid))
    out = dict(
        delta_f_ev=value, mean_derivatives_ev=means.tolist(), lambda_grid=grid.tolist()
    )
    out["sampling"] = [_sample_info(y) for y in series]
    if len(grid) >= 3:
        ids = np.unique(np.r_[np.arange(0, len(grid), 2), len(grid) - 1])
        out["coarse_difference_ev"] = float(value - trapezoid(means[ids], grid[ids]))
    if p["estimator"] == "frenkel_ladd":
        freq = _array(p["reference_thz"])
        if np.any(freq <= 0):
            raise ValueError("Supply only positive unconstrained Einstein frequencies.")
        reference = kt * np.log(PLANCK_CONSTANT_EV_S * 1e12 * freq / kt).sum()
        out.update(
            pinned_reference_ev=float(reference),
            pinned_free_energy_ev=float(reference + value),
        )
        if any(
            p[k] for k in ("site_count", "volume_a3", "anchor_mass_amu", "size_series")
        ):
            from canvas.free_energy.solid import release_anchor

            release_anchor(p, out, kt)
    return out


def _mbar(energies, counts, kt):
    """Solve the log-domain MBAR equations with f[0] fixed at zero."""
    u = _array(energies, 2)
    n = _array(counts)
    if (
        len(n) < 2
        or u.shape != (len(n), n.sum())
        or np.any(n < 1)
        or np.any(n != np.floor(n))
    ):
        raise ValueError("Provide K by sum(N) energies and K positive integer counts.")
    u = (u - u.min(axis=0)) / kt
    f = np.zeros(len(n))
    for step in range(1, 10001):
        denom = logsumexp((np.log(n) + f)[:, None] - u, axis=0)
        updated = -logsumexp(-u - denom, axis=1)
        updated -= updated[0]
        if np.max(np.abs(updated - f)) < 1e-11:
            break
        f = updated
    else:
        raise ValueError("MBAR did not converge. Check window coverage and overlap.")
    weights = np.exp(f[:, None] - u - denom)
    overlap = (weights @ weights.T) * n
    gap = (
        1
        - np.sort(
            np.linalg.eigvalsh(
                (weights * np.sqrt(n[:, None])) @ (weights * np.sqrt(n[:, None])).T
            )
        )[-2]
    )
    if gap < 1e-8:
        raise ValueError(
            "Disconnected or nearly disconnected states. Add overlapping windows."
        )
    blocks = np.split(u, np.cumsum(n.astype(int))[:-1], axis=1)
    return dict(
        sampling=[
            _sample_info(block[(i + 1) % len(n)] - block[i])
            for i, block in enumerate(blocks)
        ],
        delta_f_ev=float(f[-1] * kt),
        state_offsets_ev=(f * kt).tolist(),
        overlap=overlap.tolist(),
        overlap_gap=float(gap),
        iterations=step,
        effective_samples=(1 / (weights**2).sum(axis=1)).tolist(),
    ), denom


def _umbrella(p, kt):
    windows = p["windows"]
    for row in windows:
        if not isinstance(row, dict) or set(row) != {"center", "stiffness", "samples"}:
            raise ValueError("Each window needs center, stiffness and samples.")
    centers = _array([r["center"] for r in windows])
    spring = _array([r["stiffness"] for r in windows])
    edges = _array(p["bin_edges"])
    samples = [_array(r["samples"]) for r in windows]
    x = np.concatenate(samples)
    if (
        np.any(spring <= 0)
        or len(edges) < 2
        or np.any(np.diff(edges) <= 0)
        or edges[0] > min(x)
        or edges[-1] < max(x)
    ):
        raise ValueError(
            "Positive stiffness and increasing bin_edges covering all samples required."
        )
    bias = 0.5 * spring[:, None] * (x - centers[:, None]) ** 2
    data, denom = _mbar(bias, list(map(len, samples)), kt)
    # Restore the per-sample shift used internally by the MBAR solver.
    logw = bias.min(axis=0) / kt - denom
    logw -= logsumexp(logw)
    indices = np.minimum(np.searchsorted(edges, x, side="right") - 1, len(edges) - 2)
    logmass = np.full(len(edges) - 1, -np.inf)
    np.logaddexp.at(logmass, indices, logw)
    pmf = -kt * (logmass - np.log(np.diff(edges)))
    pmf -= pmf.min()
    data.update(
        sampling=[_sample_info(y) for y in samples],
        bin_edges=edges.tolist(),
        probability=np.exp(logmass).tolist(),
        pmf_ev=[float(y) if np.isfinite(y) else None for y in pmf],
        unbiased_effective_samples=float(np.exp(-logsumexp(2 * logw))),
    )
    return data


def estimate(params):
    """Return a data-only estimate, with state differences in eV."""
    p = resolve_free_energy_params(params)
    if p["estimator"] == "uncertainty":
        from canvas.free_energy.uncertainty import uncertainty

        return dict(estimator="uncertainty", **uncertainty(p))
    if p["estimator"] == "melting":
        from canvas.free_energy.melting import melting

        return melting(p)
    kt = BOLTZMANN_CONSTANT_EV_K * p["temperature_k"]
    method = p["estimator"]
    if method == "instanton":
        from .instanton import periodic_orbit

        data = periodic_orbit(p, kt)
    elif method == "pimd":
        from .ring_polymer import sample_ring

        data = sample_ring(p, kt)
    elif method == "wham":
        from .wham import wham

        data = wham(p, kt)
        # Circular coordinates need continuous observables at the branch cut.
        data["window_sampling"] = []
        for window in p["windows"]:
            values = np.asarray(window["samples"], float).reshape(
                len(window["samples"]), -1)
            stats = []
            for x, periodic in zip(values.T, p["periodic_axes"] or [False]):
                if periodic:
                    stats.append(dict(sin=_sample_info(np.sin(x)),
                                      cos=_sample_info(np.cos(x))))
                else:
                    stats.append(_sample_info(x))
            data["window_sampling"].append(stats)
    elif method == "fes":
        from canvas.free_energy.surface import tabulated_surface

        data = tabulated_surface(p, kt)
    elif method in ("metadynamics", "abf", "sample_umbrella"):
        from canvas.free_energy.sampling import sample

        data = sample(p, kt)
        if method == "sample_umbrella":
            data = _umbrella(dict(p, windows=data), kt)
            data.update(
                sampling_seed=p["sampling_seed"], sampling_steps=p["sampling_steps"]
            )
    elif method in ("ti", "frenkel_ladd"):
        data = _ti(p, kt)
    elif method == "fep":
        logw = -_array(p["forward_ev"]) / kt
        norm = logsumexp(logw)
        data = dict(
            sampling=[_sample_info(logw)],
            delta_f_ev=float(kt * (np.log(len(logw)) - norm)),
            effective_samples=float(np.exp(-logsumexp(2 * (logw - norm)))),
        )
    elif method == "umbrella":
        data = _umbrella(p, kt)
    else:
        if method == "bar":
            a, b = _array(p["forward_ev"]), _array(p["reverse_ev"])
            delta = np.r_[a, -b]
            energies = np.stack((np.zeros_like(delta), delta))
            counts = [len(a), len(b)]
        else:
            energies, counts = p["energies_ev"], p["sample_counts"]
        data, _ = _mbar(energies, counts, kt)
    if method == "bar":
        data["fep_closure_ev"] = float(
            -kt
            * (
                logsumexp(-a / kt)
                - np.log(len(a))
                + logsumexp(-b / kt)
                - np.log(len(b))
            )
        )
    if p["bootstrap_replicates"] and method == "wham":
        from .wham import bootstrap_profile

        data["uncertainty"] = bootstrap_profile(p, kt, data)
    elif p["bootstrap_replicates"]:
        from canvas.free_energy.uncertainty import estimator_uncertainty

        data["uncertainty"] = estimator_uncertainty(p)
    return dict(estimator=method, temperature_k=p["temperature_k"], **data)


def run_free_energy(params):
    """Write the estimate and an optional PMF or TI curve."""
    data = estimate(params)
    prefix = params.get("output_prefix", "canvas")
    atomic_write(f"{prefix}_free_energy.json", data)
    if data["estimator"] == "instanton":
        print(f"Periodic instanton action S/ℏ = {data['action_over_hbar']:.9g}")
        return data
    if data["estimator"] == "pimd":
        print(f"Mean squared coordinate = {data['mean_square_A2']:.9g} Å²")
        return data
    if data["estimator"] == "uncertainty":
        print(f"Signed closure = {data['closure_ev']:.9g} eV")
        return data
    if data["estimator"] in ("fes", "wham"):
        from canvas.free_energy.plotter import plot_profile

        if _parse_bool(params.get("auto_plot", True), "auto_plot"):
            plot_profile(data, prefix)
        print(f"Free energy surface saved to {prefix}_free_energy.json")
        return data
    if _parse_bool(params.get("auto_plot", True), "auto_plot") and (
        "pmf_ev" in data or "lambda_grid" in data
    ):
        import matplotlib.pyplot as plt

        from canvas.io.plot_runtime import save_plot

        fig, ax = plt.subplots(layout="constrained")
        if "pmf_ev" in data:
            edges = np.array(data["bin_edges"])
            ax.plot((edges[1:] + edges[:-1]) / 2, data["pmf_ev"], "o-")
            ax.set(xlabel="Reaction coordinate", ylabel="Relative PMF (eV)")
            name = "pmf"
        else:
            ax.plot(data["lambda_grid"], data["mean_derivatives_ev"], "o-")
            ax.set(xlabel="Coupling λ", ylabel="Mean dU/dλ (eV)")
            name = "ti"
        save_plot(fig, f"{prefix}_{name}.pdf")
        plt.close(fig)
    if data["estimator"] == "melting":
        print("Melting temperature (K):", data["melting_temperature_k"])
    elif "absolute_free_energy_ev" in data:
        print(f"Solid Helmholtz energy = {data['free_energy_ev_atom']:.9g} eV/atom")
    elif "pmf_ev" in data:
        print(f"Relative PMF saved to {prefix}_free_energy.json")
    else:
        print(f"{data['estimator']} delta F = {data['delta_f_ev']:.9g} eV")
    return data
