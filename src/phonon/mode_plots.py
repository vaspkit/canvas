"""Separate mode maps and volume profiles using the shared plot configuration."""

import numpy as np

from canvas.io.plot_runtime import add_colorbar, configured_plot, save_plot


@configured_plot
def band_map(
    result, values, label, filename, limits=None, unfolded=False, unstable_below=None
):
    """Color a band path, leaving undefined mode observables uncolored."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    freq = result.bands if hasattr(result, "bands") else result.freqs
    x = np.broadcast_to(result.q_path_dist[:, None], freq.shape)
    options = {} if limits is None else dict(vmin=limits[0], vmax=limits[1])
    sizes = 32 * np.maximum(result.weights, 0).ravel() if unfolded else 9
    if unstable_below is None:
        obj = ax.scatter(x, freq, c=values, s=sizes, linewidths=0, **options)
        add_colorbar(fig, obj, ax=ax, label=label)
    else:
        unstable = freq < unstable_below
        ax.scatter(x, freq, s=6, color="0.7")
        ax.scatter(x[unstable], freq[unstable], s=12, color="tab:red")
        ax.axhline(unstable_below, ls="--", color="0.4")
    ax.set_xticks(result.q_ticks, result.q_labels)
    ax.set_ylabel("Frequency (THz)")
    save_plot(fig, filename)
    plt.close(fig)


@configured_plot
def histogram(edges, density, filename):
    """Draw a signed mode-weighted mesh histogram."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ax.stairs(density, edges)
    ax.set(xlabel="Frequency (THz)", ylabel="Grüneisen-weighted DOS (1/THz)")
    save_plot(fig, filename)
    plt.close(fig)


@configured_plot
def soft_volumes(volumes, traces, filename):
    """Plot the three matched frequencies for each tracked mode."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(volumes, traces.T, ".-", alpha=0.55)
    ax.axhline(0, color="grey", ls="--")
    ax.set(xlabel="Volume (Å³/cell)", ylabel="Signed frequency (THz)")
    save_plot(fig, filename)
    plt.close(fig)


@configured_plot
def spectrum_plots(data, prefix):
    """Plot sampled q points without implying continuous mode connections."""
    import matplotlib.pyplot as plt

    points = np.arange(1, len(data["q_fractional"]) + 1)
    temps = data["temperatures"]
    for key, axis, ylabel, xlabel in [
        ("sed", "frequency_thz", "Kinetic SED (eV/THz)", "Frequency (THz)"),
        ("dynamic", "scattering_thz", "S(q, f) (ps)", "Frequency (THz)"),
        ("intermediate", "lag_ps", "Re F(q, t)", "Lag (ps)"),
    ]:
        fig, axes = plt.subplots(
            len(temps), squeeze=False, layout="constrained", figsize=(7, 3 * len(temps))
        )
        for t, ax in enumerate(axes[:, 0]):
            ax.plot(data[axis], data[key][t].real.T, label=[f"q{i}" for i in points])
            ax.set(title=f"{temps[t]:g} K", ylabel=ylabel, xlabel=xlabel)
            if len(points) <= 8:
                ax.legend(ncol=min(4, len(points)))
        save_plot(fig, prefix + key + ".pdf")
        plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    x = np.broadcast_to(points[:, None], data["harmonic_thz"].shape)
    ax.scatter(
        x,
        data["harmonic_thz"],
        facecolors="none",
        edgecolors="0.4",
        s=64,
        label="Harmonic",
    )
    for t, temp in enumerate(temps):
        for key, marker, label in [("tdep_thz", "+", "TDEP"), ("md_thz", ".", "MD")]:
            if np.isfinite(data[key][t]).any():
                ax.scatter(
                    x,
                    data[key][t],
                    marker=marker,
                    color=f"C{t % 10}",
                    label=f"{label} {temp:g} K",
                )
    if len(points) <= 20:
        ax.set_xticks(points)
    ax.set(xlabel="Sampled q index", ylabel="Frequency (THz)")
    ax.legend()
    save_plot(fig, prefix + "dispersion.pdf")
    plt.close(fig)


@configured_plot
def response_plots(data, prefix, sigma):
    """Apply normalized Gaussian broadening to discrete positive-frequency lines."""
    import matplotlib.pyplot as plt

    for key, label in (
        ("ir", "IR strength"),
        ("raman", "Raman Stokes"),
        ("ins", "Neutron loss"),
        ("ixs", "X-ray loss"),
    ):
        if key not in data:
            continue
        optical = key in ("ir", "raman")
        freq = np.atleast_2d(data["gamma_thz" if optical else "scattering_thz"])
        # FWHM = sqrt(8 ln 2) sigma. Keep INS and IXS broadening unchanged.
        width = (data["optical_fwhm_thz"] / np.sqrt(8 * np.log(2))
                 if optical and "optical_fwhm_thz" in data else sigma)
        grid = np.linspace(0, max(freq.max(), 0) + 5 * width, 4096)
        fig, ax = plt.subplots(layout="constrained")
        try:
            for i, (modes, weights) in enumerate(zip(freq, np.atleast_2d(data[key]))):
                curve = np.zeros_like(grid)
                for f, intensity in zip(modes, weights):
                    if intensity:
                        curve += intensity * np.exp(-0.5 * ((grid - f) / width) ** 2)
                ax.plot(grid, curve / (np.sqrt(2 * np.pi) * width), label=f"Q{i + 1}")
            if 1 < len(freq) <= 10:
                ax.legend()
            ax.set(
                xlabel="Frequency (THz)",
                ylabel=f"{label} (relative units/THz)",
                title=f"{data['temperature_k']:g} K",
            )
            save_plot(fig, prefix + key + ".pdf")
        finally:
            plt.close(fig)
        polarized = data.get("polarized_" + key)
        if polarized is None:
            continue
        group_f = np.asarray(data["optical_group_thz"])
        if not group_f.size:
            continue
        for index, (temp, group) in enumerate(
                zip(data["optical_temperatures"], polarized), 1):
            fig, ax = plt.subplots(layout="constrained")
            try:
                for pair, line in enumerate(group.T, 1):
                    density = np.zeros_like(grid)
                    for center, weight in zip(group_f, line):
                        density += weight*np.exp(-.5*((grid-center)/width)**2)
                    ax.plot(grid, density/(np.sqrt(2*np.pi)*width), label=f"P{pair}")
                if len(group.T) <= 10:
                    ax.legend()
                ax.set(xlabel="Frequency (THz)", ylabel=f"{label} (relative units/THz)",
                       title=f"Polarized {key.upper()} at {temp:g} K")
                save_plot(fig, prefix + f"polarized_{key}_{index}.pdf")
            finally:
                plt.close(fig)
