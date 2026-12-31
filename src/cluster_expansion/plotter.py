"""Render coefficients and cross_validation from saved numerical results."""
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_cluster_expansion(result, reference_ev_atom, *, output_prefix="canvas", plot_config=None, **settings):
    """Export separate property figures by default and return the actual paths."""
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, layout="constrained")
    try:
        property_axes("coefficients", left)
        coeff = result["coefficients_ev_atom"]
        left.plot(range(len(coeff)), coeff, "o")
        left.set(xlabel="Basis index", ylabel="Coefficient (eV/atom)")
        if len(coeff) <= 9:
            left.set_xticks(range(len(coeff)))
        property_axes("cross_validation", right)
        held = result["held_out_ev_atom"]
        right.plot(reference_ev_atom, held, "o", label="Held out")
        bounds = [min(min(reference_ev_atom), min(held)), max(max(reference_ev_atom), max(held))]
        right.plot(bounds, bounds, "--", color="0.5", label="Identity")
        right.set(xlabel="Reference energy (eV/atom)", ylabel="Predicted energy (eV/atom)")
        right.legend()
        save_plot(fig, f"{output_prefix}_cluster_expansion.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
