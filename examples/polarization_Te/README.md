# Polarization change of a single helical Te chain

Use the [field environment and checkpoint](../../src/potentials/README.md#electric-fields)
with the `pt_head` head in float64. From the repository root run

```bash
cd examples/polarization_Te
canvas task.in
```

The model isolates one three-atom Te helix with a 5.93 Å repeat along x.
The target displaces the first atom by +0.04 Å along x. The y and z axes
are open. Normalize the cell dipole change by the periodic length.
These are idealized small cells at zero applied field. The comparisons
test the implementation with a fixed model and geometry. They do not
establish equilibrium geometry, accuracy against experiment or bistability.

Inspect `te_polarization.json` and the separate charge and polarization PDFs.
The expected transverse $\Delta P_z$ is about −1.59 × 10⁻²² C
in `delta_p_c`. Check all Cartesian components, including those perpendicular
to the periodic axis.
The `verification.checks` section compares field and displacement
derivatives to central differences. Keep double precision. See the
[normalization and units](../../src/polarization/README.md).

## Equivalent inputs

Use a fresh copy of the directory for each command. Keep the model at the
relative path shown below. The Python example calls the native API directly.

```bash
canvas --run task.json
python run.py
canvas --task polarization --system.lattice-dim 1D \
  --system.input-structure polar.vasp --system.output-prefix te \
  --potential.potential-type mace_field --potential.dataset-type pt_head \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 \
  --polarization.polar-reference reference.vasp --polarization.response-mode verify
```

For MCP copy the inputs and the checkpoint into an authorized workspace.
Set `potential.potential_file` to `MACEField-MH-1.model` in that workspace.
Pass the complete deck to `execute_request` as `request` with a new
`request_id`. The sliding benchmark (local archive `benchmark/ferroelectricity/README.md`)
checks all five calls.
