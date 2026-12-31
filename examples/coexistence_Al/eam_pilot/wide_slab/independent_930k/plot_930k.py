"""Render matched-age temperature and phase traces from archived tables."""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root, property_name):
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.axvspan(50, 100, color="#edf4f8", zorder=-2)
    ax.axvline(50, color="#64748b", lw=.8, ls="--")
    for case, label, color, style in (
        (root / "archived-930K", "Archived preparation", "#0072b2", "--"),
        (root, "Independent preparation", "#d55e00", "-"),
    ):
        if property_name == "temperature_5ps":
            _, values = np.loadtxt(case / "thermal.dat", usecols=(0, 1),
                                   unpack=True)
            ax.plot(np.arange(2.5, 100, 5), values[1:].reshape(-1, 50).mean(1),
                    color=color, ls=style, marker="o", ms=3.2, label=label)
        else:
            t, fraction = np.loadtxt(case / "phase.dat", usecols=(0, 1),
                                     unpack=True)
            ax.plot(t, fraction * 100, color=color, ls=style, lw=1.05,
                    label=label)
    label = ("5 ps mean temperature (K)" if property_name == "temperature_5ps"
             else "Solid-like atoms (%)")
    ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 10), ylabel=label,
           xlabel="Time since NPH release (ps)")
    ax.grid(axis="y", color="#d8dee6", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2,
              frameon=False)
    fig.savefig(root / f"{property_name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    for name in ("temperature_5ps", "phase"):
        plot(Path(sys.argv[1]), name)
