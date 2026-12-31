# MoS₂ sliding reversal

From `examples/switching_MoS2`, run `canvas task.in` with the
[trusted field checkpoint](../../src/potentials/README.md#electric-fields) at
`../../models/MACEField-MH-1.model`. Keep the `pt_head` head and double precision.

The original AA geometry and `surface.json` are paired. Rebuild the latter
from [gsfe_MoS2_polar](../gsfe_MoS2_polar/README.md) by copying
`mos2_gsfe_polarization.json` after the zero-field rigid run. Changing either
the geometry or checkpoint requires a new grid. A mismatch stops the run.

Check the signs of the relaxed Pz endpoints, the climbing image index and
the endpoint and saddle spectra in `mos2_ferroelectricity.json`. Read the
`_ci_path.extxyz` files in order. The two maps use a rigid background and
a relaxed path. Read barrier heights from the CI-NEB profile.

Check a zero-field barrier near 6.65 meV per six-atom cell. The centroid spacing increases from 6.28 to 6.39 Å at the saddle. At +0.10 mV/Å the forward barrier is slightly lower than the reverse barrier. The three interior images are a smoke test for this model.

The example uses the [field and sliding settings](../../src/ferroelectricity/README.md).
Edit `PLOT.in` for plotting defaults. Use a fresh example directory per invocation.

```bash
canvas --run task.json
python run.py
canvas --task ferroelectricity --system.lattice-dim 2D \
  --system.input-structure initial.POSCAR --system.output-prefix mos2 \
  --potential.potential-type mace_field --potential.dataset-type pt_head \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 --ferroelectricity.fe-mode sliding \
  --ferroelectricity.field-direction '[0,0,1]' --ferroelectricity.field-values '[0,0.0001]' \
  --ferroelectricity.slide-surface surface.json --ferroelectricity.switch-images 3 \
  --ferroelectricity.switch-force-tol 0.0001 --ferroelectricity.switch-steps 250
```

For MCP, place the inputs and model in an execution-enabled workspace,
set `potential.potential_file` to `MACEField-MH-1.model`, and use the full
JSON object as `request` in `execute_request` with a fresh `request_id`.
The bias benchmark (local archive `benchmark/ferroelectricity/README.md`) automates this check.
