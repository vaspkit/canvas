# Multi-temperature diffusion in liquid argon

The diffusion.dat input was built from four fixed-volume NVT runs at 100, 115,
130 and 145 K using WSL2 jobs 1877_2 through 1877_5. To regenerate it, run each
ar-*/task.json from its temperature directory and then run python
collect_diffusion.py here. The collector uses the 4–16 ps MSD fit.

Run from this example directory.

```sh
canvas --run task.json
```

Read result.json for the apparent activation energy of 0.00869 eV and R²=0.816.
The four raw trajectories are available compressed in the evidence archive. The
short-run fit is sensitive to the MSD window.

See the [tutorial](../../manual/tutorials/md_archive_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/md_arrhenius_Ar/receipt.json`).
