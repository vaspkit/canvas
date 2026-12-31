"""Zero-temperature equilibrium profile along one fixed host tie line."""

from canvas.battery.schema import resolve_battery_params
from canvas.battery.transport import transport_series
from canvas.constants import ATOMIC_MASS_MAP, AVOGADRO_CONSTANT, ELEMENTARY_CHARGE_SI
from canvas.io.plot_runtime import save_plot
from canvas.io.values import parse_bool as _parse_bool
from canvas.workflow.artifacts import atomic_write


def _slope(a, b):
    return (b["energy_ev"] - a["energy_ev"]) / (b["x"] - a["x"])


def insertion_profile(params):
    """Select the lower energy envelope and integrate charge per fixed mass."""
    p = resolve_battery_params(params)
    best = {}
    for r in p["insertion_states"]:
        if r["x"] not in best or r["energy_ev"] < best[r["x"]]["energy_ev"]:
            best[r["x"]] = r
    if not best:
        raise ValueError("Supply insertion_states.")
    hull = []
    for x in sorted(best):
        r = best[x]
        while len(hull) > 1 and _slope(hull[-2], hull[-1]) >= _slope(hull[-1], r):
            hull.pop()
        hull.append(r)
    ion = p["working_ion"]
    z = p["electrons_per_ion"]
    mass = p["host_mass_g_mol"]
    if p["mass_basis"] == "loaded":
        mass += hull[-1]["x"] * ATOMIC_MASS_MAP[ion]
    per_ion = z * ELEMENTARY_CHARGE_SI * AVOGADRO_CONSTANT / (3.6 * mass)
    steps = []
    for a, b in zip(hull, hull[1:]):
        delta = _slope(a, b) - p["metal_energy_ev"]
        step = dict(
            x_start=a["x"],
            x_end=b["x"],
            insertion_ev_ion=delta,
            voltage_v=-delta / z,
            capacity_start_mah_g=per_ion * a["x"],
            capacity_end_mah_g=per_ion * b["x"],
        )
        if "volume_a3" in b:
            step["expansion_percent"] = 100 * (
                b["volume_a3"] / hull[0]["volume_a3"] - 1
            )
        steps.append(step)
    return dict(
        mass_basis=p["mass_basis"],
        mass_g_mol=mass,
        steps=steps,
        metal_energy_ev=p["metal_energy_ev"],
        stable_vertices=hull,
        average_voltage_v=(p["metal_energy_ev"] - _slope(hull[0], hull[-1])) / z,
        capacity_mah_g=steps[-1]["capacity_end_mah_g"],
    )


def run_battery(params):
    """Publish a JSON record and optional voltage staircase."""
    p = resolve_battery_params(params)
    data = dict(working_ion=p["working_ion"], electrons_per_ion=p["electrons_per_ion"])
    if p["insertion_states"]:
        data.update(insertion_profile(p))
    if p["transport_points"]:
        data["transport"] = transport_series(p)
    prefix = p["output_prefix"]
    atomic_write(f"{prefix}_battery.json", data)
    if "steps" in data:
        print(
            f"Average voltage {data['average_voltage_v']:.6g} V, capacity {data['capacity_mah_g']:.6g} mAh/g ({p['mass_basis']})"
        )
        if _parse_bool(params.get("auto_plot", True), "auto_plot"):
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(layout="constrained")
            for r in data["steps"]:
                ax.plot(
                    [r["capacity_start_mah_g"], r["capacity_end_mah_g"]],
                    [r["voltage_v"]] * 2,
                    color="C0",
                )
            ax.set_xlabel("Specific capacity (mAh/g)")
            ax.set_ylabel(f"Voltage vs {p['working_ion']} metal (V)")
            save_plot(fig, f"{prefix}_voltage.pdf")
            plt.close(fig)
    print(f"Battery results saved to {prefix}_battery.json")
    return data
