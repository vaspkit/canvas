"""Render profiles and closure from saved numerical results."""
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_dislocation(result, *, output_prefix="canvas", plot_config=None, **settings):
    """Export separate property figures by default and return the actual paths."""
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, layout="constrained")
    try:
        property_axes("profiles", left)
        sizes = result["sizes_a"]
        for size, row in zip(sizes, result["profiles_ev_a"]):
            left.plot(result["path_a"], row, "o-", label=f"{size:g} Å")
        left.set(xlabel="Glide displacement (Å)", ylabel="Energy change per line length (eV/Å)")
        left.legend(title="Transverse size")
        property_axes("closure", right)
        right.plot(sizes, result["endpoint_errors_ev_a"], "o")
        right.set(xlabel="Transverse size (Å)", ylabel="Endpoint mismatch (eV/Å)")
        save_plot(fig, f"{output_prefix}_dislocation.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
