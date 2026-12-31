"""Plot all-origin MSDs up to 6 ps without rerunning dynamics."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def curves(path):
    """Return per-axis tracer and collective MSDs in square angstroms."""
    with np.load(path) as data:
        x = data["positions_A"]
        names = data["species"]
        t = np.arange(301) * data["interval_fs"] / 1000
    y = []
    for lag in range(1, len(t)):
        delta = x[lag:] - x[:-lag]
        if "Ag" in names:
            q = np.where(names == "Ag", 1., -1.)
            moment = np.einsum("i,tij->tj", q, delta)
            y.append([(moment**2).sum(axis=1).mean()])
        else:
            li = delta[:, names == "Li"] - delta[:, names == "N"].mean(1, keepdims=True)
            y.append([(li[:, :, :2]**2).mean(), (li[:, :, 2]**2).mean()])
    return t, np.vstack([np.zeros(len(y[0])), y])


root = Path(__file__).resolve().parent
for name, labels, ylabel in [
    ("AgI", ["39541", "39542", "39543"], r"Charge MSD ($e^2$ Å$^2$)"),
    ("Li3N", [r"Li, $xy$ per axis", r"Li, $z$"], r"Tracer MSD (Å$^2$)"),
]:
    fig, ax = plt.subplots(figsize=(6.2, 3.35), layout="constrained")
    for i in (range(3) if name == "AgI" else [2]):
        time, values = curves(root / f"{name}_{i}.npz")
        ax.plot(time, values, lw=1.7)
    ax.set(xlabel="Lag time (ps)", ylabel=ylabel, xlim=(0, 6), ylim=(0, None))
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.legend(labels, frameon=False, loc="upper left")
    for suffix in ("png", "pdf"):
        fig.savefig(f"{name}.{suffix}", dpi=200)
    plt.close(fig)
