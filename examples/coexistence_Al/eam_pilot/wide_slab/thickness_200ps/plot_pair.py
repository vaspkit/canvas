"""Render the matched-size temperature and solid fraction trajectories."""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = (("thin", "6 × 6 × 20", "#0072b2", "--"),
          ("thick", "6 × 6 × 30", "#d55e00", "-"))


def plot(root, metric):
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.axvspan(100, 200, color="#edf4f8", zorder=-2)
    ax.axvline(100, color="#64748b", lw=.8)
    ax.axvline(150, color="#64748b", lw=.8, ls="--")
    for name, label, color, style in LABELS:
        case = root / name
        if metric == "temperature_5ps":
            _, temperature = np.loadtxt(case / "thermal_0_200ps.dat",
                                        usecols=(0, 1), unpack=True)
            ax.plot(np.arange(2.5, 200, 5), temperature[1:].reshape(-1, 50).mean(1),
                    color=color, ls=style, marker="o", ms=2.9, label=label)
        else:
            time, fraction = np.loadtxt(case / "phase_0_200ps.dat",
                                        usecols=(0, 1), unpack=True)
            ax.plot(time, 100 * fraction, color=color, ls=style, lw=.95, label=label)
    ax.set(xlim=(0, 200), xticks=np.arange(0, 201, 25),
           xlabel="Time since NPH release (ps)",
           ylabel=("5 ps mean temperature (K)" if metric == "temperature_5ps"
                   else "Solid-like atoms (%)"))
    ax.grid(axis="y", color="#d8dee6", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    fig.savefig(root / f"{metric}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    for name in ("temperature_5ps", "phase"):
        plot(Path(sys.argv[1]), name)
