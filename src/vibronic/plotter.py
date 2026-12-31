"""Configuration-coordinate curves and resolved emission lines."""

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_vibronic(result, *, output_prefix="canvas", plot_config=None, **settings):
    """Retain the omitted probability. Do not normalize the positive lines."""
    from matplotlib import pyplot as plt

    fig, (energy, lines) = plt.subplots(1, 2, layout="constrained")
    try:
        property_axes("configuration", energy)
        property_axes("emission", lines)
        x = result["coordinate_fraction"]
        energy.plot(x, result["ground_ev"], label="Ground")
        energy.plot(x, result["excited_ev"], label="Excited")
        energy.legend()
        energy.set(xlabel="Path fraction", ylabel="Energy (eV)")
        lines.plot(result["photon_ev"], result["weights"], "o")
        lines.set(xlabel="Photon energy (eV)", ylabel="Emission probability")
        save_plot(fig, f"{output_prefix}_vibronic.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
