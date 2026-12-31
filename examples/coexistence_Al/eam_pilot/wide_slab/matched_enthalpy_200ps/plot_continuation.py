"""Plot age-matched archived and enthalpy-matched continuation trajectories."""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = (
    ("thin", "Archived thin", "#0072b2", "--"),
    ("thick", "Archived thick", "#d55e00", "-."),
    ("matched", "Enthalpy-matched thin", "#008565", "-"),
)


def plot(out, archive, field):
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.axvspan(100, 200, color="#edf4f8", zorder=-2)
    ax.axvline(100, color="#64748b", lw=.8)
    ax.axvline(150, color="#64748b", lw=.8, ls="--")
    for name, label, color, style in COLORS:
        case = out / "50-200ps" if name == "matched" else archive / name
        if field == "temperature":
            temperature = np.loadtxt(case / "thermal_0_200ps.dat", usecols=1)
            x, y = np.arange(2.5, 200, 5), temperature[1:].reshape(-1, 50).mean(1)
        else:
            x, fraction = np.loadtxt(case / "phase_0_200ps.dat", usecols=(0, 1),
                                     unpack=True)
            y = 100 * fraction
        ax.plot(x, y, color=color, label=label, ls=style, lw=1.12)
    ax.set(xlabel="Time since NPH release (ps)", xlim=(0, 200),
           ylabel="5 ps mean temperature (K)" if field == "temperature"
           else "Solid-like atoms (%)")
    ax.set_xticks(np.arange(0, 201, 25))
    ax.grid(axis="y", color="#d8dee6", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3,
              frameon=False, fontsize=8.8)
    fig.savefig(out / f"{field}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    for name in ("temperature", "phase"):
        plot(Path(sys.argv[1]), Path(sys.argv[2]), name)
