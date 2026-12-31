# PbTiO3 — quasistatic field loop

The initially polar five-atom cell stays on the positive branch on this grid.
Both zero-field points are close to +0.74 C/m². Repeat with `field_relax =
both` and `half_steps = 8` under a new prefix. Compare the zero-field states
and the longitudinal strain under both constraints.

## Run

Install CANVAS and MACE-Field with the trusted `pt_head` checkpoint in
`models/MACEField-MH-1.model`. From the checkout, choose **one** invocation.
Use a fresh directory or a different output prefix for another run.

```bash
cd examples/hysteresis_PbTiO3
canvas task.in
# Equivalent JSON request
canvas --run task.json
# Python API
python run.py
# Direct CLI
canvas --task ferroelectricity \
  --system.input-structure POSCAR \
  --system.lattice-dim 3D \
  --system.output-prefix pbtio3 \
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
python ../../benchmark/polar/execute.py ./mcp-check hysteresis_PbTiO3 mcp
```

## Check

Open `pbtio3_ferroelectricity.json` first. Compare the signed
observations in `pbtio3_loop.dat` with the separate
figures configured by `PLOT.in`. The quoted numbers describe this checkpoint
and this input only. See the [algorithm and units](../../src/ferroelectricity/README.md).
