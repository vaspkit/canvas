"""Render the saved microkinetics table using shared plot configuration."""
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_microkinetics(result, *, output_prefix="canvas", plot_config=None, **settings):
    """Render named properties and return their actual output paths."""
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, layout="constrained")
    try:
        t = result["times_s"]
        property_axes("coverage", left)
        property_axes("net_flux", right)
        for name, values in zip(result["species"],np.asarray(result["site_fractions"]).T):
            left.plot(t,values,"o-",label=name)
        for i, values in enumerate(np.asarray(result["net_s"]).T):
            right.plot(t,values,"o-",label=f"Step {i+1}")
        left.set(xlabel="Time (s)",ylabel="Site fraction",ylim=(-.03,1.03))
        right.set(xlabel="Time (s)",ylabel="Net flux per site (1/s)")
        for axis in (left, right):
            if 1 <= len(axis.lines) <= 10:
                axis.legend()
        save_plot(fig,f"{output_prefix}_microkinetics.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
