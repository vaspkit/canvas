"""Separate response figures for each temperature or field observable."""

import numpy as np

from .bias_plot import figure


def plot_grid(result, prefix, config):
    """Plot raw diagnostics without interpolating transition temperatures."""
    protocol = result["protocol"]

    def plot(key, x, y):
        return figure(prefix, key, config, x, y)

    if result["fe_mode"] == "phase_transition":
        scans = result["scans"]

        def label(s):
            return f'{s["branch"]}, {s["field_v_a"]*1000:g} mV/Å, {s["replica"]}'

        for key, title in (
            ("order", "Mean |P| (C/m²)"),
            ("lattice", "c / a"),
            ("susceptibility", "Projected susceptibility"),
            ("electric_energy", "Electric enthalpy (eV/cell)"),
        ):
            with plot(key, "Temperature (K)", title) as ax:
                name = {
                    "order": "mean_abs_p",
                    "lattice": "c_over_a",
                    "susceptibility": "chi_axis",
                    "electric_energy": "mean_electric_ev",
                }[key]
                for s in scans:
                    ax.plot(
                        [r["target_k"] for r in s["points"]],
                        [r[name] for r in s["points"]],
                        marker="o",
                        ms=3,
                        label=label(s),
                    )
        with plot("distribution", "Temperature (K)", "Projected P (C/m²)") as ax:
            for s in scans:
                tx = []
                values = []
                for point in s["points"]:
                    tx.extend([point["target_k"]] * point["frames"])
                    values.extend(
                        np.asarray(point["distribution_p"])
                        @ protocol["field_direction"]
                    )
                ax.scatter(tx, values, s=9, label=label(s))
        with plot("intervals", "Temperature (K)", "Thermal scan") as ax:
            for i, s in enumerate(scans):
                for peak in s["peaks"]:
                    ax.plot(peak["bracket_k"], [i, i], ls=":", color="0.5")
                    ax.plot(peak["temperature_k"], i, "o", ms=3, color="0.35")
                for change in s["changes"]:
                    ax.plot(change["interval_k"], [i, i], lw=2, marker="|")
                if not s["peaks"] and not s["changes"]:
                    ax.text(
                        0.5,
                        i,
                        "Unresolved",
                        ha="center",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                    )
            ax.set_xlim(
                min(protocol["polar_temperatures"]), max(protocol["polar_temperatures"])
            )
            ax.set_ylim(-0.6, len(scans) - 0.4)
            ax.set_yticks(range(len(scans)), [label(s) for s in scans])
            ax.set_title(
                " × ".join(map(str, protocol["polar_supercell"]))
                + "   ·   peaks and changes"
            )
        return
    t = protocol["polar_temperatures"]
    for key, y in (
        ("mass_dipole", "Mass dipole (C m/kg)"),
        ("derivative", "Pyroelectric response (C m/kg/K)"),
        ("heat_capacity", "Specific heat (J/kg/K)"),
    ):
        with plot(key, "Temperature (K)", y) as ax:
            for field, values in zip(protocol["field_values"], result[key]):
                ax.plot(t, values, marker="o", ms=3, label=f"{field*1000:g} mV/Å")
    with plot("entropy", "Temperature (K)", "Δs (J/kg/K)") as ax:
        if result["delta_s"] is not None:
            ax.plot(t, result["delta_s"], marker="o", ms=3)
        else:
            ax.text(0.5, 0.5, result["reason"], ha="center", transform=ax.transAxes)
    with plot("adiabatic", "Field (mV/Å)", "ΔT (K)") as ax:
        ax.plot(
            [r["field_v_a"] * 1000 for r in result["path"]],
            [r["temperature_k"] - protocol["ec_start_k"] for r in result["path"]],
            marker="o",
            ms=3,
        )
        if result["reason"]:
            ax.set_title(result["reason"].replace("_", " "))
    if result["direct"]:
        with plot("switch_temperature", "Time (fs)", "Temperature (K)") as ax:
            seen = set()
            for row in result["direct"]:
                key = (row["start"], row["end"], row["steps"])
                control = row["start"] == row["end"]
                label = f"{key[0]*1000:g} → {key[1]*1000:g} mV/Å ({key[2]} steps)"
                ax.plot(
                    row["time_fs"],
                    row["temperature_k"],
                    ls="--" if control else "-",
                    label=label if key not in seen else None,
                )
                seen.add(key)
