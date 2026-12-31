"""Finite-cell polar order and response along independent thermal histories."""

from collections import defaultdict

import numpy as np
from scipy.constants import Boltzmann, epsilon_0, elementary_charge

from canvas.core.structure import Structure
from canvas.phonon.nac import WangNAC
from canvas.polarization.normalization import E_A2_TO_C_M2

from .domains import analyze, partition
from .field_grid import production
from .thermal import _correlation


def susceptibility(dipoles, volumes, temperature):
    """Return cov(P_i,M_j)/(epsilon_0 k_B T), including volume fluctuations."""
    moment = np.asarray(dipoles) * elementary_charge * 1e-10
    polar = moment / (np.asarray(volumes)[:, None] * 1e-30)
    return (
        (polar - polar.mean(0)).T
        @ (moment - moment.mean(0))
        / (len(moment) * epsilon_0 * Boltzmann * temperature)
    )


def classify(polar, cutoff, fractions=None):
    """Keep orientational or domain cancellation separate from weak order."""
    norm = np.linalg.norm(polar, axis=1)
    if fractions is not None and np.any(np.sum(fractions[:, 1:] > 0, axis=1) > 1):
        return "multiple_domains"
    if np.linalg.norm(polar.mean(0)) < cutoff:
        if norm.mean() >= cutoff:
            return "orientational_cancellation"
        if fractions is not None and np.mean(fractions[:, 0]) < 0.5:
            return "local_order"
        return "weak_order"
    if np.any(polar @ polar.mean(0) < 0):
        return "reversal"
    return "polar"


def _observe(run, p, local, grid):
    frames = production(run, p)
    cells = np.array([r["cell_a"] for r in frames])
    volume = np.linalg.det(cells)
    dipoles = np.array([r["dipole_e_a"] for r in frames])
    polar = E_A2_TO_C_M2 * dipoles / volume[:, None]
    temp = run["target_k"]
    axis = np.array(p["field_direction"])
    tau, eff = _correlation(polar @ axis)
    chi = susceptibility(dipoles, volume, temp)
    eps = np.mean([r["epsilon_infinity"] for r in frames], axis=0)
    lengths = np.linalg.norm(cells, axis=2)
    unit = cells / lengths[:, :, None]
    cosine = np.sum(unit[:, [1, 2, 0]] * unit[:, [2, 0, 1]], axis=2)
    fractions = None
    if local:
        fractions = []
        for r in frames:
            current = Structure._from_native(
                lattice=np.array(r["cell_a"]),
                elements=grid["elements"],
                frac_coords=np.array(r["positions_a"]) @ np.linalg.inv(r["cell_a"]),
            )
            row = analyze(current, *local, p)
            fractions.append(row["fractions"])
        fractions = np.array(fractions)
    b = p["polar_block"]
    blocks = []
    for i in range(0, len(frames) - b + 1, b):
        sl = slice(i, i + b)
        cov = susceptibility(dipoles[sl], volume[sl], temp)
        electronic = np.mean([r["epsilon_infinity"] for r in frames[sl]], axis=0)
        blocks.append(float(axis @ (electronic + cov - np.eye(3)) @ axis))
    return dict(
        target_k=temp,
        frames=len(frames),
        effective_samples=eff,
        tau_samples=tau,
        mean_p=polar.mean(0).tolist(),
        mean_abs_p=float(np.linalg.norm(polar, axis=1).mean()),
        distribution_p=polar.tolist(),
        mean_lengths_a=lengths.mean(0).tolist(),
        c_over_a=float(np.mean(lengths[:, 2] / lengths[:, 0])),
        angles_deg=np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean(0).tolist(),
        mean_electric_ev=float(np.mean([r["electric_ev"] for r in frames])),
        mean_actual_k=float(np.mean([r["actual_k"] for r in frames])),
        domain_fractions=fractions.tolist() if local else None,
        order=classify(polar, p["phase_threshold"], fractions),
        chi_fluctuation=chi.tolist(),
        epsilon_infinity=eps.tolist(),
        epsilon_relative=(eps + chi).tolist(),
        chi_axis=float(axis @ (eps + chi - np.eye(3)) @ axis),
        block_chi=blocks,
        block_se=(
            float(np.std(blocks, ddof=1) / np.sqrt(len(blocks)))
            if len(blocks) >= 2 and b >= 2
            else None
        ),
    )


def scan(points, field, confirmed, local):
    """Resolve interior peaks and bracket changes without averaging branches."""
    points = sorted(points, key=lambda r: r["target_k"])
    t = np.array([r["target_k"] for r in points], float)
    x = np.array([r["chi_axis"] for r in points])
    peaks = []
    changes = []
    for i in range(1, len(t) - 1):
        if x[i] > max(x[i - 1], x[i + 1]):
            peaks.append(
                dict(
                    temperature_k=float(t[i]),
                    bracket_k=t[i - 1 : i + 2 : 2].tolist(),
                    resolution_k=float(max(t[i] - t[i - 1], t[i + 1] - t[i])),
                )
            )
    for a, b in zip(points, points[1:]):
        orders = (a["order"], b["order"])
        if orders == ("polar", "polar"):
            u, v = map(np.array, [a["mean_p"], b["mean_p"]])
            cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            if cosine > np.cos(np.pi / 6):
                continue
            kind = "reversal" if cosine < -np.cos(np.pi / 6) else "polar_rotation"
        elif orders[0] == orders[1]:
            continue
        else:
            kind = "polar_loss" if orders == ("polar", "weak_order") else "order_change"
        changes.append(
            dict(
                kind=kind,
                orders=list(orders),
                interval_k=[a["target_k"], b["target_k"]],
            )
        )
    reasons = []
    if field != 0:
        reasons.append("finite_field_characteristic_only")
    if not confirmed:
        reasons.append("equilibration_not_confirmed")
    if not local:
        reasons.append("local_order_unchecked")
    if any((r["effective_samples"] or 0) < 10 or r["block_se"] is None for r in points):
        reasons.append("insufficient_sampling")
    if len(peaks) != 1 or int(np.argmax(x)) in (0, len(t) - 1):
        reasons.append("peak_not_uniquely_bracketed")
    if len(changes) != 1 or changes[0]["kind"] != "polar_loss":
        reasons.append("no_isolated_loss_of_polar_order")
    elif len(peaks) == 1 and peaks[0]["temperature_k"] not in changes[0]["interval_k"]:
        reasons.append("peak_outside_order_change")
    if any(r["order"] not in ("polar", "weak_order") for r in points):
        reasons.append("ambiguous_order")
    focus = [r["interval_k"] for r in changes] + [r["bracket_k"] for r in peaks]
    if not peaks or int(np.argmax(x)) in (0, len(t) - 1):
        if x[0] >= x[-1]:
            focus.append([max(0.0, 2 * t[0] - t[1]), t[0]])
        if x[-1] >= x[0]:
            focus.append([t[-1], 2 * t[-1] - t[-2]])
    return dict(
        points=points,
        peaks=peaks,
        changes=changes,
        reasons=reasons,
        suggested_intervals_k=focus,
    )


def transition(grid, p):
    """Keep both temperature directions, each size, field and replica distinct."""
    local = None
    if p.get("born_file"):
        ref = Structure.from_file(p["polar_reference"], backend=None)
        born = np.asarray(WangNAC.from_file(p["born_file"]).born)
        if born.shape != (5, 3, 3) or not np.isfinite(born).all():
            raise ValueError("Phase analysis needs five reference Born tensors")
        shape = np.asarray(p["polar_supercell"])
        local = (ref, shape, partition(ref, shape, p["b_site"]), born)
    groups = defaultdict(list)
    for run in grid["runs"]:
        groups[run["replica"], run["branch"], run["field_v_a"]].append(
            _observe(run, p, local, grid)
        )
    scans = []
    for (seed, branch, field), rows in groups.items():
        summary = scan(rows, field, p["equilibrium_confirmed"], bool(local))
        if not field:
            for h in p["field_values"]:
                if h > 0 and -h in p["field_values"]:
                    for row in rows:

                        def at(e):
                            return next(
                                np.array(v["mean_p"])
                                for v in groups[seed, branch, e]
                                if v["target_k"] == row["target_k"]
                            )

                        slope = (at(h) - at(-h)) / (2 * h * 1e10 * epsilon_0)
                        value = float(slope @ p["field_direction"])
                        row.setdefault("field_checks", []).append(
                            dict(
                                step_v_a=h,
                                chi_axis_fd=value,
                                difference=value - row["chi_axis"],
                            )
                        )
        scans.append(dict(replica=seed, branch=branch, field_v_a=field, **summary))
    zero = [s for s in scans if not s["field_v_a"]]
    reasons = sorted({reason for s in zero for reason in s["reasons"]})
    if not zero:
        reasons.append("zero_field_missing")
    if len(p["polar_seeds"]) < 2:
        reasons.append("replica_check_missing")
    estimates = []
    for branch in ("heating", "cooling"):
        temp = [
            s["peaks"][0]["temperature_k"]
            for s in zero
            if s["branch"] == branch and len(s["peaks"]) == 1
        ]
        estimates.append(
            dict(
                branch=branch,
                peak_temperatures_k=temp,
                replica_sd_k=float(np.std(temp, ddof=1)) if len(temp) > 1 else None,
            )
        )
    peaks = {t for r in estimates for t in r["peak_temperatures_k"]}
    if len(peaks) > 1:
        reasons.append("branch_or_replica_disagreement")
    return dict(
        scans=scans,
        zero_field_peaks=estimates,
        phase_threshold=p["phase_threshold"],
        curie_temperature_k=(
            next(iter(peaks)) if not reasons and len(peaks) == 1 else None
        ),
        scope="finite cell only, no thermodynamic extrapolation",
        reasons=reasons,
        units=dict(p="C/m2", temperature="K", chi="dimensionless", electric="eV/cell"),
    )
