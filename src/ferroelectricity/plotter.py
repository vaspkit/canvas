"""Separate energy, polarization and fitted double-well figures."""

import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_runtime import save_plot


def plot_path(result, prefix, config):
    """Connect sampled points without fitting a barrier."""
    if result.get("fe_mode") in ("domain_wall", "wall_migration"):
        return plot_walls(result, prefix, config)
    if result.get("fe_mode") in ("phase_transition", "electrocaloric"):
        from .grid_plot import plot_grid

        return plot_grid(result, prefix, config)
    if result.get("fe_mode") in ("temperature_scan", "local_polarization"):
        from .space_plot import plot_sampling

        return plot_sampling(result, prefix, config)
    if result.get("fe_mode") in ("field_scan", "sliding", "hysteresis"):
        from canvas.ferroelectricity.bias_plot import plot_bias

        return plot_bias(result, prefix, config)
    series = [("delta_energy_mev_cell", "energy", "ΔE (meV/cell)")]
    if "delta_p_c_m2" in result:
        series.append(("delta_p_c_m2", "polarization", "ΔP (C/m²)"))
    if "reaction_coordinate_a" in result:
        x, xlabel = result["reaction_coordinate_a"], "Path length (Å)"
    else:
        x, xlabel = result["amplitude"], "Distortion amplitude λ"
    if "landau" in result:
        fit = result["landau"]
        fig, ax = plt.subplots()
        try:
            ax.plot(
                fit["signed_p_c_m2"],
                result["delta_energy_mev_cell"],
                "o",
                ms=3,
                label="Sampled",
            )
            ax.plot(fit["signed_p_c_m2"], fit["fit_mev_cell"], label="Landau")
            ax.set(xlabel="Signed ΔP (C/m²)", ylabel="ΔE (meV/cell)")
            ax.legend()
            save_plot(fig, f"{prefix}_ferroelectricity_landau.pdf", plot_config=config)
        finally:
            plt.close(fig)
    for key, suffix, label in series:
        fig, ax = plt.subplots()
        try:
            lines = ax.plot(x, np.asarray(result[key]))
            ax.set(xlabel=xlabel, ylabel=label)
            if len(lines) == 3:
                ax.legend(lines, ("x", "y", "z"))
            save_plot(
                fig, f"{prefix}_ferroelectricity_{suffix}.pdf", plot_config=config
            )
        finally:
            plt.close(fig)


def plot_walls(result, prefix, config):
    """Show domain profiles, signed excess, barrier and individual wall travel."""
    from .bias_plot import figure

    cases = sorted(result["cases"], key=lambda r: r["nominal_spacing_a"])
    with figure(
        prefix,
        "wall_profile",
        config,
        "Layer coordinate (Å)",
        "Tangential polarization (C/m²)",
    ) as ax:
        for row in cases:
            ax.plot(
                row["layer_distance_a"],
                row["projected_p_c_m2"],
                "o-",
                ms=3,
                label=f'{row["layers_per_domain"]} layers per domain',
            )
        ax.axhline(0, color="0.45", lw=0.7, ls=":")
    if result["status"] == "built":
        return
    with figure(
        prefix,
        "wall_energy",
        config,
        "Nominal wall separation (Å)",
        "Mean wall energy (mJ/m²)",
    ) as ax:
        ax.plot(
            [r["nominal_spacing_a"] for r in cases],
            [r["mean_mj_m2"] for r in cases],
            "o-",
            ms=3,
        )
    if "migration" in result:
        band = result["migration"]
        x = band["reaction_coordinate_a"]
        with figure(
            prefix, "wall_path", config, "Path length (Å)", "Energy change (meV/cell)"
        ) as ax:
            energy = np.asarray(band["energy_ev"])
            ax.plot(x, 1000 * (energy - energy[0]), "o-", ms=3)
        with figure(
            prefix, "wall_centers", config, "Path length (Å)", "Wall travel (Å)"
        ) as ax:
            for k, travel in enumerate(np.asarray(band["travel_a"]).T):
                ax.plot(x, travel, "o-", ms=3, label=f"Wall {k+1}")
