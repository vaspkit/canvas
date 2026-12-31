# Four-well periodic LJ cage

Copy this directory to a fresh working directory. Choose one command.

```sh
canvas task.in
canvas --run task.json
python run.py
```

Four fixed Ar sites surround one mobile site in a periodic 10 Å cube.
The Lennard–Jones parameters are synthetic. The example tests search
coverage and winding at 600 K. It makes no prediction for real argon.

Inspect `results/akmc_report.json` and `results/akmc_catalog.json`. In the
reference run, the mobile site starts near (5.474, 5.474, 5) Å. The four
basins each have two central exits near 0.09465 eV and two periodic exits
near 0.42062 eV. A pair of periodic exits can reach the same wrapped basin
through different saddle images. Compare `image_shift` and
`saddle_displacement_A` before merging paths. For the sampled initial
basin the total rate is about 1.0216e13 s⁻¹ with Vineyard prefactors.

Inspect `results/checkpoint.json.akmc/searches/s0/0/directions.json`
and `tilt-3/branches.json` in that attempt directory. The axial releases
stop near a stationary point with two negative modes. At 7° and 3.5°
the tilted releases recover a connection at both offsets. At smaller
angles, outcomes can depend on the optimizer stopping criterion.
The 24 jumps provide a catalog regression only. They are insufficient
for a transport coefficient. Independent searches can differ by platform.

See [AKMC controls](../../src/akmc/README.md#multi-direction-descent)
and the EON comparison (local archive `benchmark/akmc-validation/eon-r3/REPORT.md`).
