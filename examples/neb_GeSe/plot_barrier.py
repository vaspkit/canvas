"""Plot a completed zero-pressure GeSe band without reloading the model."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


def main():
    here = Path(__file__).resolve().parent
    reference = json.loads((here / "reference.json").read_text())
    dft = reference["barrier_meV_per_cell"]
    report = Path("gese_mep.dat").read_text()
    if "Status: CONVERGED" not in report:
        raise ValueError("Use a converged SSNEB calculation.")
    # At zero pressure H = E. The cell table preserves full precision.
    s, _, h = np.loadtxt("gese_cell.dat", usecols=(0, 1, 2), unpack=True)
    x = s / s[-1]
    y = (h - h[0]) * 1000
    peak = y.argmax()
    grid = np.linspace(0, 1, 501)
    ink, blue, orange = "#172f46", "#126591", "#ba4b19"
    with plt.rc_context({"font.size": 11, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": ink,
                         "xtick.color": ink, "ytick.color": ink,
                         "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        fig.subplots_adjust(left=.12, right=.97, bottom=.16, top=.82)
        fig.text(.12, .922, "Monolayer GeSe", fontsize=18, weight="bold")
        fig.text(.12, .862, "90° ferroelastic switching  /  Zero in-plane stress",
                 fontsize=12)
        ax.set(xlim=(-.035, 1.035), ylim=(-4, 71),
               xlabel=r"Normalized path coordinate  $s/s_{\mathrm{final}}$",
               ylabel="Relative energy (meV per four-atom cell)")
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.set_yticks(np.arange(0, 70, 10))
        ax.tick_params(direction="in", top=True, right=True, pad=7)
        ax.grid(axis="y", color="#e2e9ee", lw=.7)
        ax.axhline(dft, color=orange, ls=(0, (5, 3)), lw=1.4)
        ax.text(.005, dft+2.1, f"DFT barrier  {dft:.2f}", color=orange)
        # Shape-preserving interpolation is a guide only. Use the discrete peak.
        ax.plot(grid, PchipInterpolator(x, y)(grid), color=blue, lw=2.2)
        ax.scatter(x, y, color=blue, edgecolors="white", s=58, zorder=3)
        ax.text(x[peak], y[peak]+3.3, f"MACE-MH-1  {y[peak]:.2f} meV",
                ha="center", weight="bold", color=blue)
        ax.text(.015, 4.5, "Initial")
        ax.text(.985, 4.5, "Final", ha="right")
        for suffix in ("pdf", "png"):
            fig.savefig(f"barrier.{suffix}", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
