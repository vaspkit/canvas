"""One figure per observable for field relaxation and sliding CI-NEB."""

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_runtime import save_plot


@contextmanager
def figure(prefix, suffix, config, xlabel, ylabel):
    """Keep line, map and export settings under the common plot configuration."""
    fig, ax = plt.subplots()
    try:
        yield ax
        ax.set(xlabel=xlabel, ylabel=ylabel)
        for spine in ax.spines.values():
            spine.set_visible(True)
        if config["show_legend"] and ax.get_legend_handles_labels()[0]:
            ax.legend()
        save_plot(fig, f"{prefix}_ferroelectricity_{suffix}.pdf", plot_config=config)
    finally:
        plt.close(fig)


def plot_bias(data, prefix, config):
    """Use signed applied fields and each band's own reaction coordinate."""
    x = np.asarray(data["field_values_v_a"]) * 1e3
    xlabel = "Applied field (mV/Å)"
    rows = data["states"]
    if data["fe_mode"] == "hysteresis":
        report = data["loop"]
        axis = np.asarray(data["field_direction"])
        projection = np.array(report["projected_p"])
        strain = np.array([axis @ row["strain"] @ axis for row in rows])
        energy = np.array([row["energy_ev"] for row in rows])
        for key, values, label in (
            ("energy", 1000 * (energy - energy[0]), "Δ electric enthalpy (meV/cell)"),
            ("strain", strain * 100, "Longitudinal strain (%)"),
            ("polarization", projection, f"P ∥ field axis ({data['polarization_unit']})"),
        ):
            with figure(prefix, key, config, xlabel, label) as ax:
                for i, branch in enumerate(report["branches"]):
                    bounds = [branch["start"], *branch["jump_indices"], branch["end"] + 1]
                    color = config["line_colors"][i % len(config["line_colors"])]
                    for part, (a, b) in enumerate(zip(bounds, bounds[1:])):
                        ax.plot(
                            x[a:b], values[a:b], "o-", ms=3, color=color,
                            label=f"{i + 1} {branch['sweep']}" if part == 0 else None,
                        )
                    limits = branch["ec_interval_v_a"]
                    if key == "polarization" and limits and limits[0] != limits[1]:
                        ax.axvspan(*np.multiply(limits, 1000), alpha=0.12)
                ax.axhline(0, color="0.5", lw=0.6, ls="--")
        return
    if data["fe_mode"] == "field_scan":
        energy = np.array([s["energy_ev"] for s in rows])
        scale, unit = {1: (1e19, "10⁻¹⁹ C"), 2: (1e12, "pC/m"), 3: (1, "C/m²")}[
            data["dimension"]
        ]
        polar = scale * np.array([s["polarization"] for s in rows])
        strain = 100 * np.array([s["strain"] for s in rows])
        with figure(
            prefix, "energy", config, xlabel, "Δ electric enthalpy (meV/cell)"
        ) as ax:
            ax.plot(x, (energy - energy[0]) * 1000, "o-", ms=3)
        with figure(
            prefix, "polarization", config, xlabel, f"Polarization ({unit})"
        ) as ax:
            for axis, values in zip("xyz", polar.T):
                ax.plot(x, values, "o-", ms=3, label=axis)
        with figure(
            prefix, "strain", config, xlabel, "Green–Lagrange strain (%)"
        ) as ax:
            for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
                if i == j or np.any(abs(strain[:, i, j]) > 1e-10):
                    ax.plot(x, strain[:, i, j], "o-", ms=3, label="xyz"[i] + "xyz"[j])
        return

    micro = max(max(r["forward_mev_cell"], r["reverse_mev_cell"]) for r in rows) < 0.1
    scale, energy_unit = (1000, "μeV") if micro else (1, "meV")
    for key, suffix, unit in (
        (
            "delta_energy_mev_cell",
            "energy",
            f"Δ electric enthalpy ({energy_unit}/cell)",
        ),
        ("polarization_pc_m", "polarization", "Sheet polarization (pC/m)"),
        ("spacing_a", "spacing", "Layer centroid separation (Å)"),
    ):
        with figure(prefix, suffix, config, "Path length (Å)", unit) as ax:
            for i, (field, row) in enumerate(zip(x, rows)):
                style = ("o-", "s--", "^-.")[i % 3]
                label = f"{field:g} mV/Å"
                coord = row["reaction_coordinate_a"]
                if key == "polarization_pc_m":
                    for a, series in zip("xyz", np.asarray(row[key]).T):
                        ax.plot(coord, series, style, ms=3, label=f"{a}, {label}")
                else:
                    values = np.array(row[key]) * (scale if suffix == "energy" else 1)
                    ax.plot(coord, values, style, ms=3, label=label)
    with figure(
        prefix, "barriers", config, xlabel, f"CI-NEB barrier ({energy_unit}/cell)"
    ) as ax:
        for key, label in (
            ("forward_mev_cell", "Forward"),
            ("reverse_mev_cell", "Reverse"),
        ):
            ax.ticklabel_format(useOffset=False, axis="y")
            ax.plot(x, [scale * r[key] for r in rows], "o-", ms=3, label=label)
    registry_maps(data, prefix, config)


def registry_maps(data, prefix, config):
    """Overlay relaxed registry on the rigid, zero-field reference surfaces."""
    from canvas.gsfe.stress import fft_interpolate_2d

    basis = np.asarray(data["basis_a"])
    paths = np.asarray([s["registry_fractional"] for s in data["states"]])
    low = np.minimum(0, np.floor(paths.min(axis=(0, 1)) + 1e-8))
    high = np.maximum(1, np.ceil(paths.max(axis=(0, 1)) - 1e-8))
    tiles = (high - low).astype(int)
    if np.max(tiles) > 4:
        raise ValueError("Sliding path spans more than four registry periods")
    uv = np.stack(
        np.meshgrid(
            *[np.linspace(a, b, 144 * n + 1) for a, b, n in zip(low, high, tiles)],
            indexing="ij",
        ),
        axis=-1,
    )
    cart = uv @ basis
    for key, suffix, label in (
        ("gamma_mj_m2", "registry_energy", "Rigid γ at zero field (mJ/m²)"),
        ("pz_pc_m", "registry_pz", "Rigid Pz at zero field (pC/m)"),
    ):
        grid = fft_interpolate_2d(np.asarray(data[key]), 144, 144)
        values = np.pad(np.tile(grid, tiles), ((0, 1), (0, 1)), mode="wrap")
        with figure(prefix, suffix, config, "Sliding x (Å)", "Sliding y (Å)") as ax:
            levels = (
                config["contour_levels"]
                if config.sources["contour_levels"] != "builtin"
                else 80
            )
            mesh = ax.contourf(
                cart[..., 0],
                cart[..., 1],
                values,
                levels=levels,
                cmap=config["color_map"],
            )
            # Avoid white seams between neighboring polygon edges in PDF readers.
            if hasattr(mesh, "set_edgecolor"):
                mesh.set_edgecolor("face")
            if config["display_colorbar"]:
                ax.figure.colorbar(
                    mesh,
                    ax=ax,
                    label=label,
                    shrink=config["colorbar_shrink"],
                    orientation=config["colorbar_orientation"],
                )
            ax.set_aspect("equal")
            edge = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) @ basis
            ax.plot(*edge.T, color="0.2", lw=0.9)
            for i, (field, path) in enumerate(zip(data["field_values_v_a"], paths)):
                xy = path @ basis
                ax.plot(
                    *xy.T,
                    "o-" if i == 0 else "o--",
                    color="black" if i == 0 else "#f6bd4f",
                    lw=2 if i == 0 else 1,
                    ms=4 if i == 0 else 2,
                    label=f"{field*1000:g} mV/Å",
                )
            for name, point in zip(("−", "+"), xy[[0, -1]]):
                ax.annotate(
                    name,
                    point,
                    xytext=(2, 6),
                    textcoords="offset points",
                    bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none"),
                )
