"""Plot measured points, signed matrices and angular data without recomputation."""

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from canvas.io.plot_runtime import save_plot

from .schema import plot_names


@contextmanager
def _axes(prefix, name, cfg, projection=None):
    fig = plt.figure()
    try:
        ax = fig.add_subplot(projection=projection)
        yield ax
        if not projection:
            for spine in ax.spines.values():
                spine.set_visible(True)
        if cfg["show_legend"] and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, ncol=2)
        save_plot(fig, f"{prefix}_piezoelectricity_{name}.pdf", plot_config=cfg)
    finally:
        plt.close(fig)


def _scale(ax, image, label, cfg):
    if cfg["display_colorbar"]:
        ax.figure.colorbar(
            image,
            ax=ax,
            label=label,
            shrink=cfg["colorbar_shrink"],
            orientation=cfg["colorbar_orientation"],
        )


def _samples(ax, data, name):
    mode = data["ion_boundary"]
    kind = "stress" if name == "stress" else data["convention"]
    key = "c" if kind == "stress" else f"e_{mode}_{kind}"
    units = data["units"]
    labels = data["voigt"] if kind == "stress" else "xyz"
    for j, direction in enumerate(data["sampled"]):
        rows = [s for s in data["samples"] if s["direction"] == direction]
        values = np.array([r[mode][kind] for r in rows]) - data["reference"][kind]
        strain = np.array([r["strain"] for r in rows])
        slope = (
            np.asarray(data["differences"][0]["measured"][key])[:, j]
            if key in data["differences"][0]["measured"]
            else np.linalg.lstsq(strain[:, None], values, rcond=None)[0][0]
        )
        index = np.argmax(abs(slope))
        if data.get("reason") == "check_branch_continuity":
            ax.plot(
                100 * strain,
                values[:, index],
                "o",
                ms=3,
                label=f"{labels[index]} ← {direction}",
            )
            continue
        (line,) = ax.plot(
            100 * strain, strain * slope[index], label=f"{labels[index]} ← {direction}"
        )
        ax.plot(
            np.r_[100 * strain, 0],
            np.r_[values[:, index], 0],
            "o",
            ms=3,
            color=line.get_color(),
        )
    label = f"Δ stress ({units['c']})" if kind == "stress" else f"Δ P ({units['e']})"
    ax.set(xlabel="Engineering strain (%)", ylabel=label)


def _angular(ax, data, name, cfg):
    table = data["directions"]
    grid = np.array(table["grid"]).reshape(*table["shape"], 6)
    d = grid[..., -1]
    if name == "sections" or data["dimension"] == 2:
        angle = grid[0, :, 0]
        if name == "sections":
            mid = len(grid) // 2
            for label, offset in (("xz", 0), ("yz", mid)):
                section = np.r_[d[:, offset], d[-2::-1, offset + 2 * mid]]
                ax.plot(angle, section, label=label + " from z")
            ax.plot(angle, d[mid], label="xy from x")
        else:
            ax.plot(angle, d[0])
        ax.set(xlabel="Angle (degrees)", ylabel="Signed effective d (pC/N)")
        ax.axhline(0, lw=0.6, color="0.4")
        return
    x, y, z = np.moveaxis(grid[..., 2:5] * abs(d[..., None]), -1, 0)
    limit = max(float(abs(d).max()), 1e-15)
    colors = ScalarMappable(norm=Normalize(-limit, limit), cmap=cfg["color_map"])
    ax.plot_surface(
        x,
        y,
        z,
        facecolors=colors.to_rgba(d),
        shade=False,
        rstride=1,
        cstride=1,
        rasterized=True,
    )
    ax.set_box_aspect((1, 1, 1))
    ax.set(
        xlabel="x",
        ylabel="y",
        zlabel="z",
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        zlim=(-limit, limit),
    )
    _scale(ax, colors, "Signed effective d (pC/N)", cfg)


def plot_response(data, prefix, config):
    """Regenerate one figure per available property directly from the JSON."""
    units = data["units"]
    labels = dict(
        stiffness=units["c"],
        compliance=units["s"],
        d_pc_n=units["d"],
        converse_pm_v="pm/V",
        g_v_m_n=units["g"],
        h_v_m=units["h"],
        k="1",
    )
    for name in plot_names(dict(data["conditions"], pbc_dimension=data["dimension"])):
        if name in ("polarization", "stress"):
            if not data["differences"]:
                continue
            with _axes(prefix, name, config) as ax:
                _samples(ax, data, name)
        elif name in ("direction", "sections"):
            if "directions" in data:
                kind = "3d" if name == "direction" and data["dimension"] == 3 else None
                with _axes(prefix, name, config, kind) as ax:
                    _angular(ax, data, name, config)
        elif data.get(name) is not None:
            a = np.asarray(data[name])
            v = data["voigt"]
            y = v if name in ("stiffness", "compliance") else list("xyz")
            with _axes(prefix, name, config) as ax:
                limit = max(float(abs(a).max()), 1e-30)
                image = ax.imshow(a, cmap=config["color_map"], vmin=-limit, vmax=limit)
                ax.set_xticks(range(len(v)), v)
                ax.set_yticks(range(len(y)), y)
                ax.set_title(name.replace("_", " "))
                _scale(ax, image, labels.get(name, units["e"]), config)
