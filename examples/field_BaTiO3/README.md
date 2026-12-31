# BaTiO₃ with a free lattice

From `examples/field_BaTiO3`, run `canvas task.in` with the
[trusted field checkpoint](../../src/potentials/README.md#electric-fields) at
`../../models/MACEField-MH-1.model`. Keep the `pt_head` head and double precision.

The field sequence is in V/Å. Each state starts from the preceding relaxed
geometry. Read `batio3_ferroelectricity.json` for the individual steps and
`batio3_field.extxyz` for the corresponding final frames. Changing
`field_direction` rotates the applied Cartesian field, not the crystal.

At +1 mV/Å the cell relaxes from 64.64 to 67.99 Å³. Check Pz near 0.37532 C/m² and residual stress below 0.01 GPa. Compare with [fixed lattice](../field_BaTiO3_fixed/README.md). The three fields probe one local branch, not a hysteresis cycle.

The example uses the [field and sliding settings](../../src/ferroelectricity/README.md).
Edit `PLOT.in` for plotting defaults. Use a fresh example directory per invocation.

```bash
canvas --run task.json
python run.py
canvas --task ferroelectricity --system.lattice-dim 3D \
  --system.input-structure initial.POSCAR --system.output-prefix batio3 \
  --potential.potential-type mace_field --potential.dataset-type pt_head \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 --ferroelectricity.fe-mode field_scan \
  --ferroelectricity.field-direction '[0,0,1]' --ferroelectricity.field-values '[0.001,0,-0.001]' \
  --ferroelectricity.field-relax both \
  --ferroelectricity.switch-force-tol 0.001 --ferroelectricity.switch-steps 250
```

For MCP, place the inputs and model in an execution-enabled workspace,
set `potential.potential_file` to `MACEField-MH-1.model`, and use the full
JSON object as `request` in `execute_request` with a fresh `request_id`.
The bias benchmark (local archive `benchmark/ferroelectricity/README.md`) automates this check.
