"""Fit the liquid Ar MSD from four independent temperature runs."""

from pathlib import Path

import numpy as np

from canvas.md import MDResult


def main():
    """Write temperature and apparent tracer diffusivity in cm²/s."""
    root = Path(__file__).resolve().parent
    temperatures = (100, 115, 130, 145)
    rows = []
    for temperature in temperatures:
        path = root / f"ar-{temperature}" / "sample_trajectory.extxyz"
        trajectory = MDResult.from_extxyz(path, timestep_fs=50)
        time, msd = trajectory.calculate_msd("Ar", method="fft")
        selected = (time >= 4.0) & (time <= 16.0)
        slope = np.polyfit(time[selected], msd[selected], 1)[0]
        if slope <= 0:
            raise ValueError(f"Nonpositive MSD slope at {temperature} K")
        rows.append((temperature, slope * 1e-4 / 6))
    np.savetxt(root / "diffusion.dat", rows, fmt=["%.0f", "%.16e"],
               header="temperature_K D_cm2_s")


if __name__ == "__main__":
    main()
