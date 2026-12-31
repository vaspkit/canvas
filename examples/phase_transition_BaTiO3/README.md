# BaTiO3 | Heating and cooling at fixed field

Run from the CANVAS checkout with the installed Python package.

```bash
cd examples/phase_transition_BaTiO3
canvas task.in
```

The input is a five-atom tetragonal cell. Leave `POSCAR`, `grid.json`,
`PLOT.in` and the request in this folder. The BORN file and reference.vasp define the local ABO3 partition and charges.
The default calculation analyzes saved MACE-Field frames without loading
a model. Look for `sample_ferroelectricity.json` and six separate PDF
figures. The expected status is `diagnostic`.

## Read the result

Each branch visits 250, 400, 550 K in ascending or descending order.
At each field (−0.0002, 0 and +0.0002 V/Å) and temperature, the
0.50 fs Bussi trajectory retains steps 2–5. The two histories start
independently. The zero-field results below are sorted by set point.

| Target (K) | Heating Pz (C/m²) | Cooling Pz (C/m²) | Heating kinetic T (K) | Cooling kinetic T (K) |
|---:|---:|---:|---:|---:|
| 250.00 | 0.23 | 0.31 | 245.67 | 361.95 |
| 400.00 | 0.25 | 0.28 | 223.32 | 418.90 |
| 550.00 | 0.28 | 0.24 | 198.75 | 387.55 |

Inspect `scans[].points` for the polarization distribution, domain
fractions and susceptibility. The cell is fixed, so c/a is constant.
There is no resolved loss of polar order. The very short trajectories
do not track the set points. Expect `curie_temperature_k` to be null.
Use `suggested_intervals_k` only to plan further sampling. Equilibrate
both histories first and check independent seeds and cell sizes.

## Other entry points for the same data

Choose one invocation per working copy. For JSON use
`canvas --run task.json`. For the Python API use `python run.py`.
The direct CLI equivalent is

```bash
canvas --task ferroelectricity \
  --system.input-structure POSCAR \
  --system.lattice-dim 3D \
  --system.output-prefix sample \
  --ferroelectricity.polar-temperatures '[250.0, 400.0, 550.0]' \
  --ferroelectricity.polar-seeds '[11]' \
  --ferroelectricity.polar-steps 5 \
  --ferroelectricity.polar-equil 2 \
  --ferroelectricity.polar-block 2 \
  --ferroelectricity.polar-timestep 0.5 \
  --ferroelectricity.field-values '[-0.0002, 0.0, 0.0002]' \
  --ferroelectricity.fe-mode phase_transition \
  --ferroelectricity.polar-reference reference.vasp \
  --ferroelectricity.born-file BORN \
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

### Run both modes from the same BaTiO3 structure

In `examples/phase_transition_BaTiO3/` use
`canvas --run workflow.json`. The [workflow](workflow.json)
shares one POSCAR and reads separate thermal histories from this
directory and its `electrocaloric_BaTiO3` sibling. Keep both folders.
Inspect `joint/workflow_state.json` for the two result files.
