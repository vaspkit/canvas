"""Render occupancy and inventory from saved numerical results."""
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_hydrogen(result, *, output_prefix="canvas", plot_config=None, **settings):
    """Export separate property figures by default and return the actual paths."""
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, layout="constrained")
    try:
        classes = range(len(result["fractions"]))
        for ax, name, key, label in [
                (left, "occupancy", "fractions", "H site fraction"),
                (right, "inventory", "amounts", "H atoms")]:
            property_axes(name, ax)
            ax.plot(classes, [row[0] for row in result[key]], "o")
            ax.set(xlabel="Site class, 0 = bulk", ylabel=label)
            if len(classes) <= 12:
                ax.set_xticks(classes)
        left.set_ylim(-.03, 1.03)
        save_plot(fig, f"{output_prefix}_hydrogen.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
