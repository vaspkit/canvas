"""Fixed-cell heat transport in the center-of-mass frame."""

import json
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import cumulative_trapezoid

from canvas.constants import AMU_TO_EV_FS2_PER_ANG2, BOLTZMANN_CONSTANT_EV_K
from canvas.md.base import copy_md_structure
from canvas.md.green_kubo import _current_integral, _cutoff_indices
from canvas.md.heat_response import constrained_response, correlations
from canvas.potentials import check_potential


def _plateau(current, acf, curve, time, scale):
    """Screen the scalar integral using the existing MD cutoff convention."""
    first, last = _cutoff_indices(time, len(current), None)
    window = slice(first, last + 1)
    estimates = curve[window]
    mean = float(estimates.mean())
    spread = float(np.ptp(estimates) / abs(mean)) if mean else None
    trace = np.trace(acf, axis1=1, axis2=2)
    tail = float(np.abs(trace[window]).mean() / trace[0]) if trace[0] > 0 else None
    drift = (
        float(np.sum(current.mean(axis=0) ** 2) / trace[0]) if trace[0] > 0 else None
    )
    blocks = []
    for part in np.array_split(current, 4):
        if len(part) <= last + 1:
            continue
        _, integral = _current_integral(part, last, time[1], scale * 1e-12 / 3)
        blocks.append(float(integral[window].mean()))
    error = float(np.std(blocks, ddof=1) / 2) if len(blocks) == 4 else None
    reasons = []
    if len(estimates) < 5:
        reasons.append("too_few_cutoffs")
    if spread is None or spread > 0.20:
        reasons.append("cutoff_sensitive")
    if tail is None or tail > 0.10:
        reasons.append("persistent_correlation")
    if drift is None or drift > 0.02:
        reasons.append("large_or_undefined_mean_current")
    if error is None or mean <= 2 * error:
        reasons.append("unresolved_block_estimate")
    bounds = None
    if error is not None:
        # Resample time blocks as units. A short trajectory can fail this screen.
        rng = np.random.default_rng(617)
        means = rng.choice(blocks, (4096, len(blocks))).mean(axis=1)
        bounds = np.quantile(means, [0.025, 0.975])
        if bounds[0] <= 0 or np.ptp(bounds) > 0.4 * abs(mean):
            reasons.append("wide_block_interval")
    return dict(
        block_bootstrap_95_w_m_k=bounds,
        plateau_status="not_identified" if reasons else "candidate",
        reasons=reasons,
        cutoff_window_ps=time[[first, last]],
        relative_spread=spread,
        relative_tail_acf=tail,
        mean_current_fraction=drift,
        block_means_w_m_k=blocks,
        block_standard_error_w_m_k=error,
        plateau_w_m_k=None if reasons else mean,
    )


def heat_correlations(current, interval_fs, volume_a3, temperature_k, max_lag=0):
    """Integrate the unbiased heat-current correlation tensor over positive lags.

    Input is extensive current (frames, 3) in eV Å/ps. The equilibrium
    mean is zero. No finite-window sample mean is subtracted.
    """
    current = np.asarray(current, dtype=float)
    if (
        current.ndim != 2
        or current.shape[1] != 3
        or len(current) < 3
        or not np.isfinite(current).all()
    ):
        raise ValueError("Expected at least three finite heat-current vectors")
    if any(
        not np.isfinite(v) or v <= 0 for v in (interval_fs, volume_a3, temperature_k)
    ):
        raise ValueError("Sampling interval, volume and temperature must be positive")
    n = len(current)
    if (
        isinstance(max_lag, bool)
        or not isinstance(max_lag, (int, np.integer))
        or not 0 <= max_lag < n
    ):
        raise ValueError("heat_max_lag must be an integer in [0, frames)")
    lag = max_lag or n // 2
    origins, acf = correlations(current, lag)
    # 1 eV Å/ps = 100 e J m/s. Integrate in seconds and normalize once.
    scale = (100 * elementary_charge) ** 2 / (
        Boltzmann * temperature_k**2 * volume_a3 * 1e-30
    )
    kappa = (
        cumulative_trapezoid(acf, dx=interval_fs * 1e-15, axis=0, initial=0.0) * scale
    )
    iso = np.trace(kappa, axis1=1, axis2=2) / 3
    time = np.arange(lag + 1) * interval_fs * 1e-3
    return dict(
        lag_ps=time,
        origins=origins,
        hcacf_ev2_a2_ps2=acf,
        cumulative_kappa_w_m_k=kappa,
        isotropic_w_m_k=iso,
        temperature_k=float(temperature_k),
        volume_a3=float(volume_a3),
        interval_fs=float(interval_fs),
        **_plateau(current, acf, iso, time, scale),
    )


def compute_thermal_conductivity(result, potential, max_lag=0, *,
                                 thickness_a=0., heat_response="bulk"):
    """Recompute site terms from MDResult frames with the original potential.

    Return the extensive heat current, flux density and running conductivity.
    For mixtures keep energy and independent mass currents separately.
    For 2D report sheet conductance and optionally a thickness-based value.
    """
    if result.ensemble != "nve" or result.final_structure is None:
        raise ValueError("Heat transport requires an NVE result with a structure")
    cell = copy_md_structure(result.final_structure, result.pbc)
    check_potential(potential, cell, heat=True, heat_response=heat_response)
    site_terms = getattr(potential, "atomic_heat_terms", potential.atomic_energy_virial)
    times = np.asarray(
        result.time_points_fs
        if result.trajectory_times_fs is None
        else result.trajectory_times_fs,
        dtype=float,
    )
    velocities = result.velocities_m_s
    n = cell.num_atoms
    if (
        times.ndim != 1
        or len(times) < 3
        or velocities is None
        or n < 2
        or velocities.shape != (len(times), n, 3)
        or np.shape(result.trajectory_coords) != velocities.shape
        or np.shape(result.trajectory_cells) != (len(times), 3, 3)
        or list(result.elements) != list(cell.elements)
    ):
        raise ValueError(
            "Expected matching positions, velocities, cells and site order"
        )
    dt = np.diff(times)
    if (
        not np.isfinite(times).all()
        or not np.all(dt > 0)
        or not np.allclose(dt, dt[0], atol=1e-9, rtol=1e-9)
    ):
        raise ValueError("Heat current requires equally spaced increasing times")
    if not np.allclose(result.trajectory_cells, cell.lattice, rtol=0, atol=1e-10):
        raise ValueError("Heat current requires a fixed cell")
    if (
        not np.isfinite(result.trajectory_coords).all()
        or not np.isfinite(velocities).all()
    ):
        raise ValueError("Heat transport requires finite coordinates and velocities")
    masses = np.asarray(cell.masses) * AMU_TO_EV_FS2_PER_ANG2
    current = np.empty((len(times), 3))
    if not np.isfinite(thickness_a) or thickness_a < 0 or (
        thickness_a and sum(cell.pbc) != 2
    ):
        raise ValueError("Use a positive physical thickness only for 2D sheets")
    if not np.all(cell.selective_mask):
        raise ValueError("Heat-current temperature requires unconstrained atoms")
    # The last species is dependent because the total mass flux vanishes.
    species = np.asarray(cell.elements)
    masks = {s: species == s for s in sorted(set(cell.elements))[:-1]}
    flows = {s: np.empty_like(current) for s in masks}
    kinetic = np.empty(len(times))
    for k, xyz in enumerate(result.trajectory_coords):
        cell.cartesian_coords = xyz
        energy, virial = site_terms(cell)
        velocity = velocities[k] * 1e-5
        velocity -= np.average(velocity, axis=0, weights=masses)
        ke = 0.5 * masses * np.sum(velocity**2, axis=1)
        for name, mask in masks.items():
            flows[name][k] = 1000 * (np.asarray(cell.masses)[mask] @ velocity[mask])
        kinetic[k] = ke.sum()
        current[k] = 1000 * (
            (energy + ke) @ velocity + np.einsum("nij,nj->i", virial, velocity)
        )
    temperature = 2 * kinetic.mean() / ((3 * n - 3) * BOLTZMANN_CONSTANT_EV_K)
    if flows or sum(cell.pbc) == 2:
        data = constrained_response(
            current, flows, cell, dt[0], temperature, max_lag, thickness_a
        )
        data["time_ps"] = (times - times[0]) * 1e-3
        return data
    data = heat_correlations(current, dt[0], cell.volume, temperature, max_lag)
    data.update(
        time_ps=(times - times[0]) * 1e-3,
        heat_current_ev_a_ps=current,
        heat_flux_w_m2=current * (100 * elementary_charge / (cell.volume * 1e-30)),
    )
    return data


def export_thermal(result, potential, info, params, plotter):
    """Save the full tensor and optional per-property plots for an MD run."""
    from canvas.md.analysis import _to_json

    data = compute_thermal_conductivity(
        result, potential, params["heat_max_lag"],
        thickness_a=params.get("heat_thickness_a", 0.),
        heat_response=params.get("heat_response", "bulk"),
    )
    data["potential"] = info
    data["target_temperature_k"] = params["temperature_k"]
    data["random_seed"] = params.get("random_seed")
    prefix = Path(params["output_prefix"])
    folder = Path(params.get("analysis_output_dir") or prefix.parent)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{prefix.name}_thermal_conductivity.json"
    payload = dict(property="thermal_conductivity", result=_to_json(data))
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    result.thermal_conductivity = data
    if plotter is not None:
        plotter.plot_thermal(data, folder / prefix.name)
    print(f"  Heat transport curves (plateau {data['plateau_status']}): {path}")


def pool_heat(replicas):
    """Bootstrap whole independent trajectories at the same thermodynamic state."""
    if len(replicas) < 3:
        raise ValueError("Supply at least three independent heat-current replicas.")
    if any("isotropic_w_m_k" not in item for item in replicas):
        raise ValueError("Pooling requires single-species bulk heat-current runs")
    first = replicas[0]
    seeds = [item.get("random_seed") for item in replicas]
    if None in seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply unique random_seed values for all replicas.")
    temperatures = np.asarray([r["temperature_k"] for r in replicas], float)
    if not np.isfinite(temperatures).all() or min(temperatures) <= 0:
        raise ValueError("Expected finite positive measured temperatures.")
    temperatures_match = np.ptp(temperatures) <= 0.1 * temperatures.mean()
    currents = []
    curves = []
    for row in replicas:
        if (
            not np.array_equal(row["lag_ps"], first["lag_ps"])
            or not np.isclose(row["volume_a3"], first["volume_a3"], rtol=1e-8)
            or row.get("target_temperature_k") != first.get("target_temperature_k")
            or row.get("potential") != first.get("potential")
        ):
            raise ValueError("Match model, volume, temperature and lag grid.")
        current = np.asarray(row["heat_current_ev_a_ps"], float)
        if any(np.array_equal(old, current) for old in currents):
            raise ValueError("Duplicate heat-current replica.")
        if currents and current.shape != currents[0].shape:
            raise ValueError("Match replica durations.")
        currents.append(current)
        curves.append(np.asarray(row["isotropic_w_m_k"], float))
    if not np.isfinite(curves).all():
        raise ValueError("Nonfinite running integral.")
    time = np.asarray(first["lag_ps"])
    lo, hi = _cutoff_indices(time, len(currents[0]), None)
    values = np.mean(np.asarray(curves)[:, lo : hi + 1], axis=1)
    if not temperatures_match:
        return dict(
            replicas=len(values),
            temperatures_k=temperatures.tolist(),
            replica_means_w_m_k=values.tolist(),
            bootstrap_95_w_m_k=None,
            plateau_status="not_identified",
            plateau_w_m_k=None,
            reasons=["temperature_spread"],
        )
    rng = np.random.default_rng(617)
    means = rng.choice(values, (4096, len(values))).mean(axis=1)
    bounds = np.quantile(means, [0.025, 0.975])
    mean = float(values.mean())
    accepted = (
        all(row["plateau_status"] == "candidate" for row in replicas)
        and bounds[0] > 0
        and np.ptp(bounds) <= 0.4 * mean
    )
    return dict(
        replicas=len(values),
        window_ps=time[[lo, hi]].tolist(),
        replica_means_w_m_k=values.tolist(),
        bootstrap_95_w_m_k=bounds.tolist(),
        reasons=[] if accepted else ["replica_plateau_or_uncertainty"],
        plateau_status="candidate" if accepted else "not_identified",
        plateau_w_m_k=mean if accepted else None,
    )
