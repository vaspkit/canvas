"""Lower convex envelope in atomic fractions using linear programming."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.phase.schema import resolve_phase_params


def phase_diagram(phases, pressure_gpa=0.0):
    """Return lowest elemental references and decomposition fractions by atom."""
    resolve_phase_params(dict(phases=phases, pressure_gpa=pressure_gpa))
    elements = sorted(set().union(*(r["composition"] for r in phases)))
    counts = np.array(
        [[r["composition"].get(e, 0) for e in elements] for r in phases], float
    )
    n = counts.sum(axis=1)
    x = counts / n[:, None]
    h = (
        np.array(
            [
                r["energy_ev"]
                + pressure_gpa * r.get("volume_a3", 0) / EV_PER_ANGSTROM_CUBED_TO_GPA
                for r in phases
            ]
        )
        / n
    )
    mu = np.array([h[col == 1].min() for col in x.T])
    formation = h - x @ mu
    rows = []
    for i, r in enumerate(phases):
        solution = linprog(
            formation,
            A_eq=x.T,
            b_eq=x[i],
            bounds=(0, None),
            method="highs",
            options={
                "dual_feasibility_tolerance": 1e-9,
                "primal_feasibility_tolerance": 1e-9,
            },
        )
        if not solution.success or not np.allclose(
            x.T @ solution.x, x[i], rtol=0, atol=1e-8
        ):
            raise RuntimeError(f"Could not balance {r['name']}: {solution.message}")
        gap = float(formation[i] - solution.fun)
        if gap < -1e-8:
            raise RuntimeError("Negative hull distance outside solver tolerance.")
        weights = {
            phases[j]["name"]: float(v) for j, v in enumerate(solution.x) if v > 1e-10
        }
        rows.append(
            dict(
                name=r["name"],
                composition=r["composition"],
                fractions=x[i].tolist(),
                enthalpy_ev_atom=float(h[i]),
                formation_ev_atom=float(formation[i]),
                above_hull_ev_atom=max(0.0, gap),
                on_hull=bool(gap <= 1.0e-8),
                decomposition=weights,
                formula_units={
                    phases[j]["name"]: float(v * n[i] / n[j])
                    for j, v in enumerate(solution.x)
                    if v > 1e-10
                },
            )
        )
    return dict(
        elements=elements,
        reference_ev_atom=dict(zip(elements, mu.tolist())),
        pressure_gpa=pressure_gpa,
        phases=rows,
        stable_count=sum(r["on_hull"] for r in rows),
    )


def run_phase(params):
    """Write the phase table and a binary or ternary diagram."""
    from canvas.io.values import parse_bool as _parse_bool

    p = resolve_phase_params(params)
    if p["solution_ev_atom"]:
        from canvas.phase.solution import solution_diagram
        from canvas.workflow.artifacts import atomic_write

        data = solution_diagram(p)
        atomic_write(f"{p['output_prefix']}_phase.json", data)
        print("Critical temperature (K):", data["critical_temperature_k"])
        return data
    if p["thermal_phases"]:
        from canvas.phase.equilibrium import thermal_diagram
        from canvas.workflow.artifacts import atomic_write

        data = thermal_diagram(p)
        atomic_write(f"{p['output_prefix']}_phase.json", data)
        print(f"Analyzed {len(data['grid'])} equilibrium points.")
        return data
    data = phase_diagram(p["phases"], p["pressure_gpa"])
    data["metastable_limit_ev_atom"] = p["metastable_limit_ev_atom"]
    data["metastable"] = [
        r["name"]
        for r in data["phases"]
        if not r["on_hull"] and r["above_hull_ev_atom"] <= p["metastable_limit_ev_atom"]
    ]
    if p["pressure_grid_gpa"]:
        data["fixed_volume_pressure_series"] = [
            phase_diagram(p["phases"], pressure) for pressure in p["pressure_grid_gpa"]
        ]
        data["fixed_volume_crossings"] = crossings(
            p["phases"], [p["pressure_gpa"], *p["pressure_grid_gpa"]]
        )
    prefix = Path(p["output_prefix"])
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}_phase.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    elements = data["elements"]
    print("Phase     Formation (eV/atom)   Above hull (meV/atom)")
    for row in data["phases"]:
        print(
            f"{row['name']:16} {row['formation_ev_atom']:12.6f} "
            f"{1000 * row['above_hull_ev_atom']:14.6f}"
        )
    if len(elements) in (2, 3) and _parse_bool(
        params.get("auto_plot", True), "auto_plot"
    ):
        import matplotlib.pyplot as plt
        from canvas.io.plot_runtime import save_plot

        fig, ax = plt.subplots(layout="constrained")
        rows = data["phases"]
        stable = np.array([r["on_hull"] for r in rows])
        x = np.array([r["fractions"] for r in rows])
        if len(elements) == 2:
            a = x[:, 1]
            b = np.array([r["formation_ev_atom"] for r in rows])
            ids = np.flatnonzero(stable)
            ids = ids[np.argsort(a[ids])]
            ax.plot(a[ids], b[ids], "-o", label="On hull")
            ax.scatter(a[~stable], b[~stable], marker="x", label="Above hull")
            ax.set(
                xlabel=f"Atomic fraction of {elements[1]}",
                ylabel="Formation enthalpy (eV/atom)",
            )
            ax.legend()
        else:
            a = x[:, 1] + 0.5 * x[:, 2]
            b = x[:, 2] * np.sqrt(3) / 2
            ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="gray")
            points = ax.scatter(a, b, c=[r["above_hull_ev_atom"] for r in rows])
            fig.colorbar(points, ax=ax, label="Above hull (eV/atom)")
            ax.set_aspect("equal")
            ax.axis("off")
        for i, r in enumerate(rows):
            if stable[i]:
                ax.annotate(
                    r["name"], (a[i], b[i]), xytext=(3, 5), textcoords="offset points"
                )
        save_plot(fig, f"{prefix}_phase.pdf")
        plt.close(fig)
    return data


def crossings(phases, grid):
    """Find same-composition static H crossings on the sampled lower envelope."""
    from itertools import combinations

    if min(grid) == max(grid):
        return []
    result = []
    for a, b in combinations(phases, 2):
        na, nb = (sum(v["composition"].values()) for v in (a, b))
        if any(
            a["composition"].get(k, 0) * nb != b["composition"].get(k, 0) * na
            for k in set(a["composition"]) | set(b["composition"])
        ):
            continue
        dv = a["volume_a3"] / na - b["volume_a3"] / nb
        if not dv:
            continue
        pressure = (
            (b["energy_ev"] / nb - a["energy_ev"] / na)
            * EV_PER_ANGSTROM_CUBED_TO_GPA
            / dv
        )
        if min(grid) <= pressure <= max(grid):
            stable = {
                r["name"]
                for r in phase_diagram(phases, pressure)["phases"]
                if r["on_hull"]
            }
            if {a["name"], b["name"]} <= stable:
                result.append(
                    dict(pressure_gpa=pressure, phases=[a["name"], b["name"]])
                )
    return sorted(result, key=lambda row: row["pressure_gpa"])
