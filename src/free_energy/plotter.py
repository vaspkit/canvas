"""Independent PMF, contour and heat map exports with shared CANVAS settings."""

import numpy as np

from canvas.io.plot_config import colorbar_options, contour_options, load_plot_config
from canvas.io.plot_runtime import save_plot


def plot_profile(data, prefix):
    """Draw the measured support without filling unsampled cells."""
    import matplotlib.pyplot as plt

    config = load_plot_config()
    units = {
        "distance": " (Å)",
        "com_distance": " (Å)",
        "angle": " (rad)",
        "dihedral": " (rad)",
    }
    labels = [
        spec["kind"].replace("_", " ").capitalize() + units.get(spec["kind"], "")
        for spec in data.get("collective_variables", [])
    ] or ["CV 1", "CV 2"]
    free = np.asarray(data["pmf_ev"], dtype=float)
    edges = data["bin_edges"]
    if free.ndim == 1:
        x = np.asarray(edges)
        fig, ax = plt.subplots(layout="constrained")
        ax.plot((x[:-1] + x[1:]) / 2, free, "o-")
        ax.set(xlabel=labels[0], ylabel="Relative free energy (eV)")
        save_plot(fig, f"{prefix}_pmf.pdf", plot_config=config)
        plt.close(fig)
        return
    x, y = map(np.asarray, edges)
    for name in ("heatmap", "contour"):
        fig, ax = plt.subplots(layout="constrained")
        opts = contour_options(config)
        if name == "heatmap":
            opts.pop("levels")
            obj = ax.pcolormesh(x, y, free.T, **opts)
        else:
            if min(free.shape) < 2 or not np.isfinite(free).any():
                plt.close(fig)
                continue
            obj = ax.contourf(
                (x[:-1] + x[1:]) / 2,
                (y[:-1] + y[1:]) / 2,
                free.T,
                corner_mask=False,
                **opts,
            )
        if config["display_colorbar"]:
            fig.colorbar(
                obj,
                ax=ax,
                label="Relative free energy (eV)",
                **colorbar_options(config),
            )
        ax.set(xlabel=labels[0], ylabel=labels[1])
        save_plot(fig, f"{prefix}_{name}.pdf", plot_config=config)
        plt.close(fig)


def plot_windows(data, prefix, *, settings=None):
    """Render WHAM sample counts and shared occupied bins, without smoothing."""
    import matplotlib.pyplot as plt

    config = load_plot_config(settings)
    paths = []
    for key, label in (("window_counts", "Samples"),
                       ("shared_bins", "Shared occupied bins")):
        values = np.asarray(data[key])
        fig, ax = plt.subplots(layout="constrained")
        try:
            if key == "window_counts" and np.isscalar(data["bin_edges"][0]):
                edges = np.asarray(data["bin_edges"])
                for i, counts in enumerate(values, 1):
                    ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(counts, 2),
                            label=f"Window {i}")
                ax.legend()
                ax.set(xlabel="Coordinate", ylabel=label)
            else:
                image = ax.pcolormesh(values, cmap=config["color_map"])
                ax.set(ylabel="Window index (zero-based)",
                       xlabel="Flat bin index" if key == "window_counts" else "Window index")
                if config["display_colorbar"]:
                    fig.colorbar(image, ax=ax, label=label, **colorbar_options(config))
            paths.append(save_plot(fig, f"{prefix}_{key}.pdf", plot_config=config))
        finally:
            plt.close(fig)
    return paths


def plot_ti_convergence(params, prefix, *, settings=None):
    """Integrate cumulative means over λ for each common sample count.

    All windows must use ordered production data (eV). Compare matched
    prefixes only. Successive points are correlated, not independent runs.
    """
    import matplotlib.pyplot as plt
    from scipy.integrate import trapezoid

    from .engine import estimate

    if params.get("estimator") != "ti":
        raise ValueError("Supply thermodynamic integration inputs")
    base = estimate(dict(params, bootstrap_replicates=0))
    series = params["derivatives_ev"]
    count = min(map(len, series))
    if count < 2:
        raise ValueError("At least two samples per window are required")
    n = np.arange(1, count+1)
    means = np.cumsum([row[:count] for row in series], axis=1, dtype=float)/n
    delta = trapezoid(means, base["lambda_grid"], axis=0)
    fig, ax = plt.subplots(layout="constrained")
    try:
        ax.plot(n, delta)
        ax.set(xlabel="Samples per window", ylabel="Free energy difference (eV)")
        return save_plot(fig, f"{prefix}_ti_convergence.pdf",
                         plot_config=load_plot_config(settings))
    finally:
        plt.close(fig)
