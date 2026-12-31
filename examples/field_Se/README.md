# Helical Se chain under axial bias

From `examples/field_Se`, run `canvas task.in` with the
[trusted field checkpoint](../../src/potentials/README.md#electric-fields) at
`../../models/MACEField-MH-1.model`. Keep the `pt_head` head and double precision.

The field sequence is in V/Å. Each state starts from the preceding relaxed
geometry. Read `se_ferroelectricity.json` for the individual steps and
`se_field.extxyz` for the corresponding final frames. Changing
`field_direction` rotates the applied Cartesian field, not the crystal.

Only x is periodic. Verify the relaxed repeat near 4.97 Å and axial residual below 0.001 nN. The open box stays fixed. The response is a dipole per length in C. A field step can meet the force criterion at its initial geometry.

The example uses the [field and sliding settings](../../src/ferroelectricity/README.md).
Edit `PLOT.in` for plotting defaults. Use a fresh example directory per invocation.

```bash
canvas --run task.json
python run.py
canvas --task ferroelectricity --system.lattice-dim 1D \
  --system.input-structure initial.POSCAR --system.output-prefix se \
  --potential.potential-type mace_field --potential.dataset-type pt_head \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 --ferroelectricity.fe-mode field_scan \
  --ferroelectricity.field-direction '[1,0,0]' --ferroelectricity.field-values '[-0.002,0,0.002]' \
  --ferroelectricity.field-relax both \
  --ferroelectricity.switch-force-tol 0.001 --ferroelectricity.switch-steps 250
```

For MCP, place the inputs and model in an execution-enabled workspace,
set `potential.potential_file` to `MACEField-MH-1.model`, and use the full
JSON object as `request` in `execute_request` with a fresh `request_id`.
The bias benchmark (local archive `benchmark/ferroelectricity/README.md`) automates this check.
