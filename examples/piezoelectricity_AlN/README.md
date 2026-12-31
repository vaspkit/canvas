# AlN — static piezoelectricity

This wurtzite case also computes the static dielectric response and the
converse effect. The c axis is z. Inspect d33 (about 1.38 pC/N), d31, the two
equivalent shear entries and the residual forces of the independent field
relaxations. Keep the field sign and the polar axis unchanged when comparing
runs.

## Run

Install CANVAS and MACE-Field with the trusted `pt_head` checkpoint in
`models/MACEField-MH-1.model`. From the checkout, choose **one** invocation.
Use a fresh directory or a different output prefix for another run.

```bash
cd examples/piezoelectricity_AlN
canvas task.in
# Equivalent JSON request
canvas --run task.json
# Python API
python run.py
# Direct CLI
canvas --task piezoelectricity \
  --system.input-structure POSCAR \
  --system.lattice-dim 3D \
  --system.output-prefix aln \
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
python ../../benchmark/polar/execute.py ./mcp-check piezoelectricity_AlN mcp
```

## Check

Open `aln_piezoelectricity.json` first. Compare the signed
observations in `aln_piezoelectricity_samples.dat` with the separate
figures configured by `PLOT.in`. The quoted numbers describe this checkpoint
and this input only. See the [algorithm and units](../../src/piezoelectricity/README.md).
