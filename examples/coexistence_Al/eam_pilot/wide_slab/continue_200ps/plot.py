"""Draw separate vector figures from the saved EAM-Al diagnostics."""

import json
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(root, summary, quantity):
    """Plot one quantity, distinguishing the archived and new intervals."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.axvspan(100, 200, color="#edf4f8", zorder=-2)
    ax.axvline(100, color="#64748b", lw=.8)
    ax.axvline(150, color="#64748b", lw=.8, ls="--")
    for (branch, data), color, marker in zip(
        summary["branches"].items(), ("#0072b2", "#d55e00", "#009e73"), "os^"
    ):
        label = f"{branch[:-1]} K release"
        if quantity == "temperature_5ps":
            values = data["temperature_blocks_5ps_K"]
            ax.plot(np.arange(2.5, 200, 5), values, color=color,
                    marker=marker, lw=1.2, ms=3.4, label=label)
        else:
            time, fraction = np.loadtxt(root / branch / "phase.dat",
                                        usecols=(0, 1), unpack=True)
            ax.plot(time, 100 * fraction, color=color, lw=.9, label=label)
    ylabel = ("5 ps mean temperature (K)" if quantity == "temperature_5ps"
              else "Solid-like atoms (%)")
    ax.set(xlim=(0, 200), xticks=np.arange(0, 201, 25), ylabel=ylabel,
           xlabel="Time since NPH release (ps)")
    ax.grid(axis="y", color="#d8dee6", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3,
              frameon=False)
    fig.savefig(root / f"{quantity}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    output = Path(sys.argv[1])
    summary = json.loads((output / "summary.json").read_text())
    for quantity in ("temperature_5ps", "phase"):
        draw(output, summary, quantity)
