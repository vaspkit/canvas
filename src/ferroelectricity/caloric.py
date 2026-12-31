"""Mass-specific Maxwell integration and isolated field switching diagnostics."""

import numpy as np
from scipy.constants import atomic_mass, elementary_charge
from scipy.integrate import solve_ivp

from canvas.md.thermo import (
    AVOGADRO,
    compute_heat_capacity_cp,
    compute_heat_capacity_cv,
)

from .field_grid import production


def integrate(temps, fields, derivative, capacity, start, *, _si_scale=1e10):
    """Integrate each valid field interval without temperature extrapolation."""
    t = np.asarray(temps, float)
    g = np.asarray(derivative, float)
    heat = np.asarray(capacity, float)
    if g.shape != (len(fields), len(t)) or heat.shape != g.shape:
        raise ValueError("Mismatched thermal grid")
    if not t[0] <= start <= t[-1]:
        raise ValueError("Adiabatic start outside temperature grid")
    entropy = np.zeros_like(t)
    current = float(start)
    path = [dict(field_v_a=fields[0], temperature_k=current)]
    reason = None
    for j, (a, b) in enumerate(zip(fields, fields[1:])):
        de = (b - a) * _si_scale
        if not de:
            continue
        if not np.isfinite(g[j : j + 2]).all():
            reason = "incomplete_derivative"
            break
        entropy += 0.5 * de * (g[j] + g[j + 1])
        if reason:
            continue
        if not np.isfinite(heat[j : j + 2]).all() or np.any(heat[j : j + 2] <= 0):
            reason = "missing_or_nonpositive_heat_capacity"
            continue

        def rhs(u, y):
            def interpolate(table):
                return np.interp(y[0], t, (1 - u) * table[j] + u * table[j + 1])

            return [-de * y[0] * interpolate(g) / interpolate(heat)]

        def lower(u, y):
            return y[0] - t[0]

        def upper(u, y):
            return t[-1] - y[0]

        lower.terminal = upper.terminal = True
        lower.direction = upper.direction = -1
        if rhs(0, [current])[0] == 0 and rhs(1, [current])[0] == 0:
            path.append(dict(field_v_a=b, temperature_k=current))
            continue
        result = solve_ivp(
            rhs,
            (0, 1),
            [current],
            events=(lower, upper),
            rtol=1e-10,
            atol=1e-11,
            max_step=0.1,
        )
        if not result.success:
            raise ValueError(result.message)
        current = float(result.y[0, -1])
        path.append(
            dict(field_v_a=float(a + result.t[-1] * (b - a)), temperature_k=current)
        )
        if result.status == 1 and result.t[-1] < 1:
            reason = "temperature_outside_grid"
    return dict(
        delta_s=entropy.tolist() if reason != "incomplete_derivative" else None,
        delta_t=current - start if reason is None else None,
        path=path,
        reason=reason,
    )


def _slopes(t, moment, width):
    """Local least squares with a one-sided window at the grid edges."""
    out = np.empty_like(moment)
    windows = []
    for i in range(len(t)):
        k = max(0, min(i - width // 2, len(t) - width))
        segment = slice(k, k + width)
        x = t[segment] - t[segment].mean()
        out[:, i] = moment[:, segment] @ x / (x @ x)
        windows.append(t[segment].tolist())
    return out, windows


def _heat(hist, t, mass, natoms, constant_pressure):
    # Existing MD functions return J/(mol of atoms K).
    if np.isnan(hist).any():
        return np.nan
    estimator = (
        compute_heat_capacity_cp if constant_pressure else compute_heat_capacity_cv
    )
    return estimator(hist, t, natoms) * natoms / (AVOGADRO * mass)


def _direct(grid, p):
    """Audit explicit field work and subtract matched fixed-field temperature drift."""
    out = []
    hold = p["ec_hold_steps"]
    fields = p["field_values"]
    ends = (fields[0], fields[-1])
    expected = {
        (r, a, b, n)
        for r in p["polar_seeds"]
        for a in ends
        for b in ends
        for n in p["ec_ramp_steps"]
    }
    for item in grid["direct"]:
        rows = item["trace"]
        steps = item["steps"]
        key = (item["replica"], item["start"], item["end"], steps)
        if (
            key not in expected
            or len(rows) != 2 * hold + steps + 1
            or item["target_k"] != p["ec_start_k"]
        ):
            raise ValueError("Unexpected or duplicate direct switching trace")
        expected.remove(key)
        t = np.array([r["temperature_k"] for r in rows])
        times = np.arange(len(rows)) * p["polar_timestep"]
        ramp = np.clip((np.arange(len(rows)) - hold) / steps, 0.0, 1.0)
        span = item["end"] - item["start"]
        energies = np.array([r["energy_ev"] for r in rows])
        work = np.array([r["work_ev"] for r in rows])
        drift = energies - energies[0] - work
        if (
            np.any(t < 0)
            or not np.allclose(times, [r["time_fs"] for r in rows], rtol=0, atol=1e-9)
            or not np.allclose(
                item["start"] + span * ramp,
                [r["field_v_a"] for r in rows],
                rtol=0,
                atol=1e-14,
            )
            or not np.allclose(drift, [r["drift_ev"] for r in rows], rtol=0, atol=1e-12)
            or (not span and np.any(work))
        ):
            raise ValueError("Inconsistent field, time or work in direct protocol")
        window = hold // 2
        before = t[hold + 1 - window : hold + 1].mean()
        after = t[-window:].mean()
        out.append(
            dict(
                replica=key[0],
                start=key[1],
                end=key[2],
                steps=steps,
                rate_v_a_fs=span / (steps * p["polar_timestep"]),
                initial_k=float(before),
                final_k=float(after),
                delta_t=float(after - before),
                end_drift_k=float(after - t[-hold:-window].mean()),
                work_ev=float(work[-1]),
                max_drift_ev=float(np.max(abs(drift))),
                temperature_k=t.tolist(),
                time_fs=times.tolist(),
            )
        )
    if expected:
        raise ValueError("Missing direct ramp or matched control")
    for r in out:
        if r["start"] != r["end"]:
            control = next(
                q
                for q in out
                if q["replica"] == r["replica"]
                and q["steps"] == r["steps"]
                and q["start"] == q["end"] == r["start"]
            )
            r["control_corrected_k"] = r["delta_t"] - control["delta_t"]
    return out


def electrocaloric(grid, p):
    """Fit mass dipoles from independent starts, retaining block uncertainty."""
    mass = sum(grid["masses_amu"]) * atomic_mass
    natoms = len(grid["elements"])
    pressure = p["polar_ensemble"] == "npt_mtk"
    fields = p["field_values"]
    temps = p["polar_temperatures"]
    seeds = p["polar_seeds"]
    t = np.array(temps, float)
    start = p["ec_start_k"]
    axis = np.array(p["field_direction"])
    points = {(r["field_v_a"], r["target_k"], r["replica"]): r for r in grid["runs"]}
    # Never bridge a missing field column or integrate across a branch switch.
    stop = None
    sign = None
    for i, e in enumerate(fields):
        if any((e, temp, s) not in points for temp in temps for s in seeds):
            stop = "incomplete_field_grid"
        else:
            for temp in temps:
                for s in seeds:
                    for frame in production(points[e, temp, s], p):
                        current = np.sign(axis @ np.asarray(frame["dipole_e_a"]))
                        if sign is None:
                            sign = current
                        if current == 0 or current != sign:
                            stop = "polarization_reversal"
        if stop:
            if i < 2:
                raise ValueError(f"{stop}: no complete reversible interval")
            fields = fields[:i]
            break
    series = []
    for e in fields:
        cols = []
        for temp in temps:
            ensemble = []
            for s in seeds:
                run = points[e, temp, s]
                rows = []
                for frame in production(run, p):
                    m = (
                        np.dot(axis, frame["dipole_e_a"])
                        * elementary_charge
                        * 1e-10
                        / mass
                    )
                    if (
                        frame.get("electric_ev") is None
                        or frame.get("kinetic_ev") is None
                    ):
                        rows.append([m, np.nan])
                        continue
                    h = frame["electric_ev"] + frame["kinetic_ev"]
                    if pressure:
                        h += (
                            p["polar_pressure"]
                            * np.linalg.det(frame["cell_a"])
                            * 1.0e-21
                            / elementary_charge
                        )
                    rows.append([m, h])
                ensemble.append(rows)
            cols.append(ensemble)
        series.append(cols)
    values = np.asarray(series)

    def evaluate(samples):
        mag = samples[..., 0].mean(axis=(2, 3))
        heat = np.array(
            [
                [
                    _heat(series[..., 1].ravel(), T, mass, natoms, pressure)
                    for T, series in zip(t, row)
                ]
                for row in samples
            ]
        )
        derivative, windows = _slopes(t, mag, 3)
        result = integrate(t, fields, derivative, heat, start)
        return dict(
            mass_dipole=mag.tolist(),
            heat_capacity=heat.tolist(),
            windows_k=windows,
            derivative=derivative.tolist(),
            **result,
        )

    result = evaluate(values)
    g = np.array(result["derivative"])
    heat = np.array(result["heat_capacity"])
    if len(t) >= 5:
        five, w = _slopes(t, np.asarray(result["mass_dipole"]), 5)
        result["five_point"] = dict(
            windows_k=w,
            derivative=five.tolist(),
            **integrate(t, fields, five, heat, start),
        )
    if len(fields) >= 3:
        indices = sorted(set(range(0, len(fields), 2)) | {len(fields) - 1})
        coarse = [fields[i] for i in indices]
        result["coarse_field"] = dict(
            fields_v_a=coarse, **integrate(t, coarse, g[indices], heat[indices], start)
        )
    block = p["polar_block"]
    blocks = values.shape[3] // block
    draws = []
    if blocks >= 2 and block >= 2:
        rng = np.random.default_rng(0)
        for _ in range(p["ec_bootstrap"]):
            # Pair fields by stream. Resample replicas and time blocks together.
            sampled = np.empty_like(values[:, :, :, : blocks * block])
            for i in range(len(t)):
                for j, r in enumerate(rng.integers(len(seeds), size=len(seeds))):
                    idx = rng.integers(blocks, size=blocks)[
                        :, None
                    ] * block + np.arange(block)
                    sampled[:, i, j] = values[:, i, r][:, idx.ravel()]
            draws.append(evaluate(sampled))
    errors = {}
    for key in ("mass_dipole", "heat_capacity", "derivative", "delta_s", "delta_t"):
        accepted = [
            d[key] for d in draws if d[key] is not None and np.isfinite(d[key]).all()
        ]
        errors[key] = dict(
            valid=len(accepted),
            se=np.std(accepted, axis=0, ddof=1).tolist() if len(accepted) > 1 else None,
        )
    result.update(
        direct=_direct(grid, p),
        mass_kg=mass,
        heat_source="Var(U_E+K+pV)" if pressure else "Var(U_E+K)",
        bootstrap=dict(
            requested=p["ec_bootstrap"],
            draws=len(draws),
            blocks=blocks,
            block_size=block,
            unused_tail=values.shape[3] % block,
            errors=errors,
        ),
        units=dict(
            mass_dipole="C m/kg",
            heat_capacity="J/kg/K",
            derivative="C m/kg/K",
            field="V/angstrom",
            delta_s="J/kg/K",
            delta_t="K",
            work="eV/cell",
        ),
    )
    if not np.isfinite(heat).all():
        result["heat_capacity"] = [
            [float(x) if np.isfinite(x) else None for x in row] for row in heat
        ]
    if stop:
        result["partial"] = dict(
            fields_v_a=fields, delta_s=result["delta_s"], delta_t=result["delta_t"]
        )
        result.update(delta_s=None, delta_t=None, reason=stop)
    return result


def mechanical_caloric(temperature_k, load_pa, loading, unloading, heat_j_kg_k,
                       start_k, *, control, tolerance, reference_density=None):
    """Integrate a reversible uniaxial strain or hydrostatic specific-volume grid."""
    t, load, y, reverse, heat = [np.asarray(x,float) for x in (
        temperature_k, load_pa, loading, unloading, heat_j_kg_k)]
    if (t.ndim != 1 or len(t) < 3 or load.ndim != 1 or len(load)<2 or np.any(np.diff(t)<=0)
            or np.any(t<=0) or np.any(np.diff(load)<=0) or y.shape != (len(load), len(t))
            or heat.shape != y.shape or reverse.shape != y.shape or np.any(heat<=0)
            or not all(np.isfinite(x).all() for x in (t,load,y,reverse,heat))
            or tolerance < 0 or not np.isfinite(tolerance)):
        raise ValueError("Match finite increasing axes, positive heat and paired branches.")
    mismatch = abs(y-reverse).max(axis=1)
    if (mismatch>tolerance).any():
        raise ValueError("Restrict to the reversible loading and unloading interval.")
    if control == "pressure":
        if np.any(y<=0):
            raise ValueError("Positive specific volumes in m³/kg required.")
        conjugate = -y
    elif control == "tension":
        if reference_density is None or not np.isfinite(reference_density) or reference_density<=0:
            raise ValueError("Specify reference mass density for engineering stress.")
        conjugate = y/reference_density
    else:
        raise ValueError("Choose tension or pressure.")
    out = integrate(t, load, np.gradient(conjugate,t,axis=1,edge_order=2), heat, start_k,
                    _si_scale=1.)
    for step in out["path"]:
        step["load_pa"] = step.pop("field_v_a")
    out.update(control=control, branch_mismatch=mismatch, entropy_unit="J/(kg K)")
    return out
