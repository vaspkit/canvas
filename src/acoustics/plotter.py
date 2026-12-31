"""Direction-resolved sound speeds and specific acoustic impedance."""

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_acoustics(result, *, output_prefix="canvas", plot_config=None,
                   **settings):
    """Cuts are categorical. Do not connect eigenvalue ranks through crossings."""
    from matplotlib import pyplot as plt

    rows = result["cuts"]
    x = list(range(1, len(rows) + 1))
    fig, (speed, impedance) = plt.subplots(1, 2, layout="constrained")
    try:
        property_axes("velocity", speed)
        property_axes("impedance", impedance)
        for k in range(3):
            label = f"Mode {k + 1}"
            speed.plot(x, [r["open_speed_m_s"][k] for r in rows],
                       "o", label=f"{label} open")
            speed.plot(x, [r["fixed_e_speed_m_s"][k] for r in rows],
                       "+", label=f"{label} fixed E")
            impedance.plot(x, [r["impedance_kg_m2_s"][k] for r in rows],
                           "o", label=label)
        speed.set_ylabel("Speed (m/s)")
        impedance.set_ylabel(r"$\rho v$ (kg m$^{-2}$ s$^{-1}$)")
        for ax in (speed, impedance):
            ax.set_xlabel("Cut index")
            if len(x) <= 10:
                ax.set_xticks(x)
            ax.legend()
        save_plot(fig, f"{output_prefix}_acoustics.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
