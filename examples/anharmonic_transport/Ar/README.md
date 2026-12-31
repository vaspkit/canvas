# Fixed-cell Ar transport and TDEP

This example tests displacement reduction, acoustic and permutation
constraints and a finite-temperature IFC2 fit. It uses one fcc Ar atom
in the primitive [POSCAR](POSCAR), a conventional lattice constant of
5.30 Å and the CANVAS Lennard-Jones calculator with $\epsilon=0.01032$
eV, $\sigma=3.405$ Å and force cutoff 4.5 Å. No external model is needed.

## Run and read the results

Use the CANVAS Python environment. Make a fresh copy of this directory
for each command to keep output and checkpoint names distinct.

```sh
canvas --run INPUT.in
```

[INPUT.in](INPUT.in) and [task.json](task.json) calculate harmonic and
cubic force constants by 0.0025 Å central displacements on a 3×3×3
supercell. The displacement pair cutoff is 4 Å. The conductivity uses
a 3×3×3 Gamma mesh, Gaussian broadening of 0.08 THz and RTA at 300 K.
The fixed cell and high temperature serve as a numerical test only.
Do not interpret the output as a prediction of a stable Ar solid at 300 K.

The report (local archive `benchmark/transport_20261212/final/routes/ar/python/sample_report.txt`)
records 65 force calls including eight probes, 4 external q representatives
and 24 internal triplet representatives in total. The
conductivity file (local archive `benchmark/transport_20261212/final/routes/ar/python/sample_conductivity.dat`)
gives $\kappa_{xx}=5.8587921$ W/(m K). The
scattering file (local archive `benchmark/transport_20261212/final/routes/ar/python/sample_scattering.dat`)
lists the modal data. Converge the supercell, step, pair coverage, q mesh
and broadening before interpreting material properties.

For a finite-temperature fit, run `canvas --run TDEP.in` with
[TDEP.in](TDEP.in). This uses ten stochastic configurations at 8 K,
seed 18, a compact space-group projection and coupled pair and
translation constraints. The last point of the
short path (local archive `benchmark/transport_20261212/final/routes/tdep/python/sample_phonon_band.dat`)
has frequencies 1.354396, 1.354396 and 1.986267 THz. `fc.npz` contains
the fitted IFC2. Check fit rank and increase the sample count for
convergence. An unstable reference cannot define canonical sampling.
The examples disable automatic figures. Set `auto_plot=.TRUE.` in
`[PLOT]` for the corresponding property PDFs.

## Verified entry points

| Route | Transport | TDEP | Invocation or reproducible request |
| --- | --- | --- | --- |
| INI | Pass | Pass | `canvas --run INPUT.in` or `canvas --run TDEP.in` |
| Direct CLI | Pass | Pass | Transport flags (local archive `benchmark/transport_20261212/final/routes/ar/cli/command.json`) and fit flags (local archive `benchmark/transport_20261212/final/routes/tdep/cli/command.json`) |
| JSON | Pass | Pass | `canvas --run task.json` or use the TDEP JSON (local archive `benchmark/transport_20261212/final/routes/tdep/json/task.json`) |
| MCP | Pass | Pass | Transport request (local archive `benchmark/transport_20261212/final/routes/ar/mcp/command.json`) and fit request (local archive `benchmark/transport_20261212/final/routes/tdep/mcp/command.json`) |
| Python | Pass | Pass | [Python example](../README.md) and `python_run` in [routes.py](../routes.py) |

Use the local Python environment and working directory in place of the
saved paths. The interface comparisons (local archive `benchmark/transport_20261212/final/routes.csv`)
verify equivalent results for the same settings. The separate
scientific comparison (local archive `benchmark/transport_20261212/README.md`)
uses independent Phonopy and phono3py force constants as well as a
same-input transport control. The independent TDEP symmetry check uses
16 snapshots to isolate the projection.
