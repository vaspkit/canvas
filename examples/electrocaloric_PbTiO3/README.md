# PbTiO3 | Indirect and direct electrocaloric response

Run from the CANVAS checkout with the installed Python package.

```bash
cd examples/electrocaloric_PbTiO3
canvas task.in
```

The input is a five-atom tetragonal cell. Leave `POSCAR`, `grid.json`,
`PLOT.in` and the request in this folder. Paired constant-field traces are included in the same archive.
The default calculation analyzes saved MACE-Field frames without loading
a model. Look for `sample_ferroelectricity.json` and six separate PDF
figures. The expected status is `diagnostic`.

## Read the result

The field increases along z from zero to 0.0001 V/Å (1.00 MV/m).
The three temperatures are 100, 150 and 200 K. Each temperature has
two seeds and eight retained frames per seed at 0.50 fs intervals.
`reversible_branch` is an assumption for this demonstration. Equilibrium
and reversibility have not been established.

At a 150 K start the mass-specific entropy change is
-1.77e-03 J/(kg K). The indirect temperature change is
1.21e-02 K with a block resampling standard error of
0.71 K. The three-point fit uses the same slope at every
temperature. A flat entropy curve here reflects the fit window.

Compare the 2- and 4-step field ramps with their fixed-field controls.
For the four-step switch-on protocol, the matched changes are

| Seed | Initial kinetic T (K) | Uncorrected ΔT (K) | Control-corrected ΔT (K) |
|---:|---:|---:|---:|
| 11 | 1851.41 | 399.69 | -9.05e-02 |
| 22 | 1874.33 | 212.91 | -9.62e-02 |

The initial temperature and subsequent drift expose incomplete
thermalization. These transients dominate the small field signal.
Inspect `direct`, `bootstrap` and `path` before drawing any conclusion.
Use relaxed starting structures, longer independent equilibrations,
longer holds and more temperature points for a material study.

## Other entry points for the same data

Choose one invocation per working copy. For JSON use
`canvas --run task.json`. For the Python API use `python run.py`.
The direct CLI equivalent is

```bash
canvas --task ferroelectricity \
  --system.input-structure POSCAR \
  --system.lattice-dim 3D \
  --system.output-prefix sample \
  --ferroelectricity.polar-temperatures '[100.0, 150.0, 200.0]' \
  --ferroelectricity.polar-seeds '[11, 22]' \
  --ferroelectricity.polar-steps 9 \
  --ferroelectricity.polar-equil 2 \
  --ferroelectricity.polar-block 2 \
  --ferroelectricity.polar-timestep 0.5 \
  --ferroelectricity.field-values '[0.0, 5e-05, 0.0001]' \
  --ferroelectricity.fe-mode electrocaloric \
  --ferroelectricity.ec-ramp-steps '[2, 4]' \
  --ferroelectricity.ec-hold-steps 4 \
  --ferroelectricity.reversible-branch true \
  --ferroelectricity.ec-bootstrap 100 \
  --ferroelectricity.ec-start-k 150.0 \
  --ferroelectricity.polar-grid-file grid.json \
  --execution.cpu-threads 1
```

For MCP start the stdio server from this example folder with
`canvas --mcp --root . --allow-execute --allow-operation ferroelectricity`.
Call `execute_request` with the parsed contents of `task.json` as
`request` and a fresh `request_id`. The regression runner (local archive `benchmark/polar/README.md`)
includes a complete stdio call in an isolated folder.

## Fresh MD

Install the trusted `../../models/MACEField-MH-1.model` checkpoint
(`pt_head`, CPU, float64). Use `canvas --run sample.json` to generate
`live_polar_grid.json` and `live_ferroelectricity.json`. The saved
grid is separate. A protocol mismatch means a sampling parameter or the
structure has changed. Restore the paired inputs or acquire a new grid.

See the [method and units](../../src/ferroelectricity/README.md) and
verification report (local archive `benchmark/validation_runs/phase_ec_rkHTJT0g/REPORT.md`).
