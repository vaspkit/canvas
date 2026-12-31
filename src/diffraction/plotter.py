"""One stick per merged powder reflection."""

from canvas.io.plot_runtime import save_plot


def plot_powder(result, path, config):
    """Plot the kinematic intensities without line broadening."""
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    try:
        peaks = result["peaks"]
        ax.vlines([r["two_theta_deg"] for r in peaks], 0.,
                  [r["relative_intensity"] for r in peaks], color="#1B5289")
        ax.set(xlabel="2θ (degrees)", ylabel="Relative intensity (%)",
               xlim=(0., result["two_theta_max_deg"]), ylim=(0., 105.))
        return save_plot(fig, path, plot_config=config)
    finally:
        plt.close(fig)
