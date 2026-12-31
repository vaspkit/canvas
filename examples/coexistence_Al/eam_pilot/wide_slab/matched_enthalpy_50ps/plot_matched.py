"""Plot the matched-age Al temperature and phase fractions."""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = (
    ("thin", "Archived thin", "#0072b2", "--"),
    ("thick", "Archived thick", "#d55e00", "-."),
    ("matched", "Matched-enthalpy thin", "#008565", "-"),
)


def plot(root, field):
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.axvspan(25, 50, color="#edf4f8", zorder=-2)
    ax.axvline(25, color="#64748b", lw=.8)
    for name, label, color, style in SERIES:
        if field == "temperature":
            temp = np.loadtxt(root / name / "thermal.dat", usecols=1)
            x = np.arange(1.25, 50, 2.5)
            y = temp[1:].reshape(-1, 25).mean(1)
        else:
            x, fraction = np.loadtxt(root / name / "phase.dat", usecols=(0, 1),
                                     unpack=True)
            y = 100 * fraction
        ax.plot(x, y, color=color, label=label, ls=style, lw=1.1)
    ax.set(xlabel="Time since NPH release (ps)", xlim=(0, 50),
           ylabel="2.5 ps mean temperature (K)" if field == "temperature"
           else "Solid-like atoms (%)")
    ax.grid(axis="y", color="#d8dee6", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3,
              frameon=False, fontsize=9)
    fig.savefig(root / f"{field}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    for name in ("temperature", "phase"):
        plot(Path(sys.argv[1]), name)
