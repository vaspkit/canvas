# Converging an FCC Ar displacement

Copy this directory to a clean folder and choose one of these equivalent
commands in the copy with CANVAS installed.

```bash
python run.py
canvas --run task.in
canvas --run task.json
```

The shifted LJ parameters and the compact cell are a numerical fixture.
The task holds the 2 × 2 × 2 supercell fixed and measures the maximum
signed phonon frequency (THz). The single name in `scan_values` selects
the trial ladder. It leaves `relative_tolerance=0.01` and `stable_steps=2`
unchanged. The whole-spectrum check also tests the other modes.

| Displacement (Å) | Maximum frequency (THz) |
| ---: | ---: |
| 0.0200 | 27.948431 |
| 0.0100 | 27.867061 |
| 0.0050 | 27.846701 |
| 0.0025 | 27.841610 |

The first accepted window starts at 0.0100 Å. The fifth candidate is
unscheduled because `stop_when_stable` is true. Read `ar_convergence.json`
for the axis checks, effective settings and cache flags. Inspect
`ar_recommended.in` before copying any settings. The supercell size
has not been certified. An independent supercell scan of this fixture
failed the spectral test.

With `derivative_method=auto` this LJ backend uses autodiff. The step is
then inactive. The new report explicitly returns no recommendation. Use a
fresh prefix for each experiment to avoid confusing earlier exports with
the current run. See [convergence](../../src/convergence/README.md).
