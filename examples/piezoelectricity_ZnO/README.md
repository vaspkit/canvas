# ZnO — static piezoelectricity

In this wurtzite orientation d33 is about 3.30 pC/N and d15 about −6.87 pC/N.
Check the zero-stress inverse-field slopes against these values and inspect
`converse_error_pm_v`. For an independent sampling check disable
`symmetry_reduce` in a fresh directory. This uses all six strain columns,
including pure shear.

## Run

Install CANVAS and MACE-Field with the trusted `pt_head` checkpoint in
`models/MACEField-MH-1.model`. From the checkout, choose **one** invocation.
Use a fresh directory or a different output prefix for another run.

```bash
cd examples/piezoelectricity_ZnO
canvas task.in
# Equivalent JSON request
canvas --run task.json
# Python API
python run.py
# Direct CLI
canvas --task piezoelectricity \
  --system.input-structure POSCAR \
  --system.lattice-dim 3D \
  --system.output-prefix zno \
  --potential.potential-type mace_field \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.dataset-type pt_head \
  --potential.tensor-dtype float64 \
  --potential.compute-device cpu \
  --piezoelectricity.auto-relax true \
  --piezoelectricity.strain-amplitude 0.005 \
  --piezoelectricity.strain-points 5 \
  --piezoelectricity.symmetry-reduce true \
  --piezoelectricity.force-tol 1e-06 \
  --piezoelectricity.stress-tol 0.0001 \
  --piezoelectricity.verify-response true \
  --piezoelectricity.calculate-converse true \
  --piezoelectricity.calculate-dielectric true
# Real MCP client in a dedicated directory on a supported Linux host
python ../../benchmark/polar/execute.py ./mcp-check piezoelectricity_ZnO mcp
```

Run `canvas --run workflow.json` to pass a zero-field relaxed structure to
the response task. Inspect the inherited reference stress.

## Check

Open `zno_piezoelectricity.json` first. Compare the signed
observations in `zno_piezoelectricity_samples.dat` with the separate
figures configured by `PLOT.in`. The quoted numbers describe this checkpoint
and this input only. See the [algorithm and units](../../src/piezoelectricity/README.md).
