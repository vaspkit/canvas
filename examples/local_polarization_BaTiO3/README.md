# Periodic double domain in BaTiO3

Install CANVAS with its MACE-Field dependencies. Place the trusted
`MACEField-MH-1.model` in the repository's `models/` directory.
From the repository root, run

```bash
cd examples/local_polarization_BaTiO3
canvas task.in
```

The JSON and Python equivalents are `canvas --run task.json` and
`python run.py` from this directory. Choose one entry point per run.
The CPU example uses the pt_head checkpoint in float64, with no training.
Read `sample_ferroelectricity.json` and the three PDFs next to it.

The 40-atom POSCAR repeats an ideal tetragonal five-site reference eight
times along a. Each repeat has the frozen displacements from
[the field loop](../hysteresis_BaTiO3/POSCAR) with signs ++----++.
This constructed test pattern has two interfaces. No wall relaxation
or equilibrium calculation was performed.

The reference model supplies site-resolved Born tensors. In the first
sample inspect `vectors` in C/m² and compare `labels` to
`[1, 1, 2, 2, 2, 2, 1, 1]`. The edge regions belong to one connected
domain. Both domains occupy half the volume. The plateau magnitude
is about 0.22086 C/m². The profile crosses zero at 5.91 and 21.91 Å,
measured from the first reference Ti plane. The wall profile is too
coarse for a 10–90% width. A null width is expected.

Use the vectors, domains and wall_profile plots together. The full
model and the linear partition need not agree. Check `residual` before
using a linear estimate at larger distortions. If the site map fails,
check atom counts and axis order against `reference.vasp` and
`polar_supercell`. Do not change the domain threshold to fix site matching.

See the [equations and input contract](../../src/ferroelectricity/README.md)
and the recorded validation (local archive `benchmark/validation_runs/polar_md_m6kUN2ca/REPORT.md`).
