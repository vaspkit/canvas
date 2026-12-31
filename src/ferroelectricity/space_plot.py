"""Dedicated P-T, local vector and profile plots under the common presets."""

import numpy as np

from .bias_plot import figure


def plot_sampling(result, prefix, config):
    """Keep replica boundaries and unclassified domains visible."""

    def plot(key, x, y):
        return figure(prefix, key, config, x, y)

    if result["fe_mode"] == "temperature_scan":
        with plot("polar_time", "Time (fs)", "Projected P (C/m²)") as ax:
            for run in result["replicas"]:
                rows = [r for r in result["samples"] if r["run"] == run["run"]]
                ax.plot(
                    [r["time_fs"] for r in rows],
                    [r["signed"] for r in rows],
                    label=f'{run["target_k"]:g} K / {run["run"]+1}',
                )
        temps = [r["target_k"] for r in result["temperatures"]]
        with plot("polar_temperature", "Temperature (K)", "Polarization (C/m²)") as ax:
            for key, name in (
                ("signed", "Signed"),
                ("mean_magnitude", "Mean magnitude"),
            ):
                ax.plot(
                    temps,
                    [r[key] for r in result["temperatures"]],
                    marker="o",
                    ms=3,
                    label=name,
                )
        with plot(
            "pyroelectric", "Temperature (K)", "Pyroelectric coefficient (C/m²/K)"
        ) as ax:
            rows = result["pyroelectric"]
            # Endpoints can reuse an interior fit. Draw each window only once.
            fits = {
                tuple(r["fits"][0]["window_k"]): r["fits"][0] for r in rows if r["fits"]
            }
            if fits:
                ax.axhline(0.0, ls=":", color="0.5", lw=0.7)
                for i, (window, fit) in enumerate(fits.items()):
                    mid = np.mean(window)
                    slope = fit["slope"]
                    (line,) = ax.plot(
                        [window[0], window[-1]],
                        [slope, slope],
                        label="Fit window" if not i else None,
                    )
                    color = line.get_color()
                    ax.plot(mid, slope, marker="o", ms=3, color=color)
                    if fit["ci95"] is not None:
                        ax.plot(
                            [mid, mid],
                            fit["ci95"],
                            color=color,
                            marker="_",
                            label="95% CI" if not i else None,
                        )
            else:
                ax.text(
                    0.5, 0.5, rows[0]["reason"], ha="center", transform=ax.transAxes
                )
        return
    row = result["samples"][-1]
    unit = result["units"]["vector"]
    centers = np.array(row["centers_a"])
    vectors = np.asarray(row["vectors"])
    x, y = row["plot_axes"]

    def label(k):
        return f'{"xyz"[k]} (Å)'

    with plot("vectors", label(x), label(y)) as ax:
        ax.quiver(
            centers[:, x],
            centers[:, y],
            vectors[:, x],
            vectors[:, y],
            angles="xy",
            scale_units="xy",
            scale=max(np.max(abs(vectors)), 1e-12) / 1.5,
            pivot="mid",
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f'{row["quantity"]} ({unit}), final frame')
    with plot("domains", label(x), label(y)) as ax:
        for k in sorted(set(row["labels"])):
            mask = np.asarray(row["labels"]) == k
            ax.scatter(
                centers[mask, x],
                centers[mask, y],
                s=16,
                marker="s",
                label=f"Domain {k}" if k else "Unclassified",
            )
        ax.set_aspect("equal", adjustable="datalim")
    with plot(
        "wall_profile", "Normal distance (Å)", f'Projected {row["quantity"]} ({unit})'
    ) as ax:
        ax.plot(row["distance_a"], row["profile"], marker="o", ms=3)
        for wall in row["walls"]:
            ax.axvline(wall["center_a"], ls="--", lw=0.7, color="0.45")
