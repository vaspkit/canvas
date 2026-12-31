# BaTiO3 — quasistatic field loop

Start with the supplied five-atom polar cell. At ±0.03 V/Å the fixed-cell
sweep stays on one branch. The two measured zero-field polarizations are about
+0.27 C/m². Inspect `loop.branches` even when the cycle closes. To test
history dependence use a new prefix, `field_max = 0.05`, `half_steps = 8`,
`field_refinements = 3` and `warmup_cycles = 1`. Compare against 16 intervals.
Retain jump brackets without inferring a bulk coercive field.

## Run

Install CANVAS and MACE-Field with the trusted `pt_head` checkpoint in
`models/MACEField-MH-1.model`. From the checkout, choose **one** invocation.
Use a fresh directory or a different output prefix for another run.

```bash
cd examples/hysteresis_BaTiO3
canvas task.in
# Equivalent JSON request
canvas --run task.json
# Python API
python run.py
# Direct CLI
canvas --task ferroelectricity \
  --system.input-structure POSCAR \
  --system.lattice-dim 3D \
  --system.output-prefix batio3 \
  --potential.potential-type mace_field \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.dataset-type pt_head \
  --potential.tensor-dtype float64 \
  --potential.compute-device cpu \
  --ferroelectricity.fe-mode hysteresis \
  --ferroelectricity.field-direction '[0, 0, 1]' \
  --ferroelectricity.field-max 0.03 \
  --ferroelectricity.half-steps 4 \
  --ferroelectricity.field-cycles 1 \
  --ferroelectricity.warmup-cycles 0 \
  --ferroelectricity.field-refinements 2 \
  --ferroelectricity.field-relax positions \
  --ferroelectricity.switch-force-tol 0.0001 \
  --ferroelectricity.switch-steps 250
# Real MCP client in a dedicated directory on a supported Linux host
python ../../benchmark/polar/execute.py ./mcp-check hysteresis_BaTiO3 mcp
```

Run `canvas --run workflow.json` to pass the two opposite soft-mode structures
to separate field loops. The sign of an eigenvector is arbitrary. Check
the actual initial polarization of each branch.

For the switching example, run `canvas --run poled.json` from the same directory.
This uses a distinct output prefix. Inspect cycle 2 of `poled_ferroelectricity.json`.
With the supplied head the two jump magnitudes lie between 27.34 and
28.13 mV/Å. Neither branch qualifies as saturated under the plateau test.
The first cycle depends on the input distortion and is excluded from the area.

## Check

Open `batio3_ferroelectricity.json` first. Compare the signed
observations in `batio3_loop.dat` with the separate
figures configured by `PLOT.in`. The quoted numbers describe this checkpoint
and this input only. See the [algorithm and units](../../src/ferroelectricity/README.md).
The fixed cell permits transverse atomic displacements. A force-converged
state with zero transverse polarization can still be a saddle. See the
paired stability check (local archive `benchmark/validation_runs/p12-p13-2lMA0th4/REPORT.md`)
before interpreting a loop as switching between stable states.
