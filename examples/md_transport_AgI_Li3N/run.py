"""Replay production coordinates without force evaluations or a model file."""
import csv
from pathlib import Path

import numpy as np
from canvas.md.transport import compute_ionic_conductivity, diffusion_tensor


def analyze(path, writer):
    """Use inclusive lag bounds with unwrapped Cartesian coordinates in Å."""
    with np.load(path) as data:
        x = data["positions_A"]
        cell = data["cell_A"]
        species = data["species"]
        target = float(data["target_K"])
        dt = float(data["interval_fs"])
    cells = np.broadcast_to(cell, (len(x), 3, 3))
    if "Li" in species:
        mobile = species == "Li"
        # Li-only current relative to the nitrogen framework in Li23N8.
        x -= x[:, ~mobile].mean(axis=1, keepdims=True)
        charges = mobile.astype(float)
    else:
        mobile = species == "Ag"
        charges = np.where(mobile, 1., -1.)
    for window in [(50, 150), (100, 300)]:
        tensor = diffusion_tensor(x[:, mobile], dt, 3, window, len(x)//2 + 1)
        for axes in [(0, 1, 2), (0, 1), (2,)]:
            result = compute_ionic_conductivity(
                x, cells, charges, target, dt, dim=len(axes), axes=axes,
                fit_lags=window, max_lag=300,
            )
            # Average over the selected diagonal components of D.
            d = tensor["tensor_cm2_s"].diagonal()[list(axes)].mean()
            writer.writerow([
                path.stem, target, "".join("xyz"[k] for k in axes),
                window[0]*dt/1000, window[1]*dt/1000, d,
                result["sigma_ne_s_m"], result["sigma_charge_s_m"],
                result["haven_ratio_ne_over_charge"],
                result["diagnostics"]["status"],
            ])


if __name__ == "__main__":
    with open("transport.csv", "w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["case", "target_K", "axis", "start_ps", "end_ps",
                        "D_cm2_s", "NE_S_m", "sigma_S_m", "H", "status"])
        for name in ("AgI", "Li3N"):
            for i in range(3):
                analyze(Path(__file__).with_name(f"{name}_{i}.npz"), table)
