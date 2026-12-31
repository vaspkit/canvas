"""Signed two-mode sections from the original frozen displacement grid."""

import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_mode_coupling(result, *, output_prefix="canvas", plot_config=None,
                       **settings):
    """Show each strain separately. The energy zero is local to each scan."""
    from matplotlib import pyplot as plt

    q1, q2 = np.asarray(result["amplitudes"]).T
    scans = result["scans"]
    fig, axes = plt.subplots(len(scans), 1, squeeze=False, layout="constrained")
    try:
        for index, (ax, scan) in enumerate(zip(axes[:, 0], scans)):
            property_axes(f"energy_{index + 1}", ax)
            delta = np.asarray(scan["energy_change_ev"])
            for value in np.unique(q2):
                keep = q2 == value
                ax.plot(q1[keep], delta[keep], label=fr"$Q_2={value:g}$")
            ax.set(xlabel=r"$Q_1$ ($\sqrt{\mathrm{u}}$ Å)",
                   ylabel=r"$E-E(0,0)$ (eV/cell)",
                   title=f"Strain {index + 1}")
            ax.legend()
        save_plot(fig, f"{output_prefix}_mode_coupling.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
