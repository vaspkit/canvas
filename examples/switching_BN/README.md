# h-BN sliding reversal

From `examples/switching_BN`, run `canvas task.in` with the
[trusted field checkpoint](../../src/potentials/README.md#electric-fields) at
`../../models/MACEField-MH-1.model`. Keep the `pt_head` head and double precision.

The original AA geometry and `surface.json` are paired. Rebuild the latter
from [gsfe_BN_polar](../gsfe_BN_polar/README.md) by copying
`bn_gsfe_polarization.json` after the zero-field rigid run. Changing either
the geometry or checkpoint requires a new grid. A mismatch stops the run.

Check the signs of the relaxed Pz endpoints, the climbing image index and
the endpoint and saddle spectra in `bn_ferroelectricity.json`. Read the
`_ci_path.extxyz` files in order. The two maps use a rigid background and
a relaxed path. Read barrier heights from the CI-NEB profile.

At zero field the endpoints move from 3.33 to about 5.79 Å separation and the saddle is near 5.85 Å. The very small model barrier (1.44 μeV per cell) is sensitive to force tolerance and the interaction cutoff. Preserve the 1e-6 eV/Å tolerance. This is a numerical stress test, not a physical h-BN barrier estimate.

The example uses the [field and sliding settings](../../src/ferroelectricity/README.md).
Edit `PLOT.in` for plotting defaults. Use a fresh example directory per invocation.

```bash
canvas --run task.json
python run.py
canvas --task ferroelectricity --system.lattice-dim 2D \
  --system.input-structure initial.POSCAR --system.output-prefix bn \
  --potential.potential-type mace_field --potential.dataset-type pt_head \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 --ferroelectricity.fe-mode sliding \
  --ferroelectricity.field-direction '[0,0,1]' --ferroelectricity.field-values '[0,0.0001]' \
  --ferroelectricity.slide-surface surface.json --ferroelectricity.switch-images 3 \
  --ferroelectricity.switch-force-tol 0.000001 --ferroelectricity.switch-steps 250
```

For MCP, place the inputs and model in an execution-enabled workspace,
set `potential.potential_file` to `MACEField-MH-1.model`, and use the full
JSON object as `request` in `execute_request` with a fresh `request_id`.
The bias benchmark (local archive `benchmark/ferroelectricity/README.md`) automates this check.
