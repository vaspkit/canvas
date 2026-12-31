# Temperature-dependent polarization in PbTiO3

Install CANVAS with its MACE-Field dependencies. Place the trusted
`MACEField-MH-1.model` in the repository's `models/` directory.
From the repository root, run

```bash
cd examples/temperature_scan_PbTiO3
canvas task.in
```

The JSON and Python equivalents are `canvas --run task.json` and
`python run.py` from this directory. Choose one entry point per run.
The CPU example uses the pt_head checkpoint in float64, with no training.
Read `sample_ferroelectricity.json` and the three PDFs next to it.

This fixed-cell NVT example starts from the five-atom polar POSCAR of
[the field loop](../hysteresis_PbTiO3/POSCAR) at 100, 150 and 200 K.
Each target has three independent starts. The integration step is 0.50 fs.
Of seven frames per start (steps 0–6), only steps 2–6 enter the means.
The last production frame remains in the mean but is outside the two
complete blocks of two. The signed z means are approximately 0.87329, 0.87371 and 0.87657
C/m² in temperature order. See the polar_time and polar_temperature plots.

The reversible-branch flag is enabled solely to exercise slope estimation.
One 100–200 K fit is shared by the three temperatures. Its interval
includes zero. Three femtoseconds cannot establish thermal equilibrium,
reversibility, a transition temperature or a material coefficient.
Use longer equilibration, independent production blocks, more temperatures,
larger cells and a separately validated model before physical interpretation.
For a restart use `canvas task.in --resume` with the same input and model.

After the online run, the following two commands need no model.

```bash
canvas --run offline.json
canvas --run local.json
```

The first reads `sample_polar.extxyz` and reproduces the global statistics
in `offline_ferroelectricity.json`. The second combines those positions
with `reference.vasp` and `BORN` to produce `local_ferroelectricity.json`.
The reference charges use the same checkpoint at the ideal geometry,
with the site mean subtracted to enforce neutrality. The five-site cell
cannot resolve spatial walls. For that test use
[the eight-cell example](../local_polarization_PbTiO3/README.md).
If the trajectory is missing, complete the online run first or supply a
compatible ExtXYZ with dipoles and source metadata.

See the [equations and input contract](../../src/ferroelectricity/README.md)
and the recorded validation (local archive `benchmark/validation_runs/polar_md_m6kUN2ca/REPORT.md`).
