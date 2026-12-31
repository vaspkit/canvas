# Polarization change of a bilayer h-BN

Use the [field environment and checkpoint](../../src/potentials/README.md#electric-fields)
with the `pt_head` head in float64. From the repository root run

```bash
cd examples/polarization_BN
canvas task.in
```

The parallel sheets have an in-plane lattice parameter of 2.504 Å,
a plane separation of 3.33 Å and an open z axis. The upper layer shifts by (1/3, 2/3) from AA.
The 24 Å box height does not enter the polarization normalization.
These are idealized small cells at zero applied field. The comparisons
test the implementation with a fixed model and geometry. They do not
establish equilibrium geometry, accuracy against experiment or bistability.

Inspect `bn_polarization.json` and the separate charge and polarization PDFs.
For these fixed registries expect $\Delta P_z$ near 0.136 pC/m in
`delta_p_pc_m`. Compare it with the same shift of the [full map](../gsfe_BN_polar/README.md).
The `verification.checks` section compares field and displacement
derivatives to central differences. Keep double precision. See the
[normalization and units](../../src/polarization/README.md).

## Equivalent inputs

Use a fresh copy of the directory for each command. Keep the model at the
relative path shown below. The Python example calls the native API directly.

```bash
canvas --run task.json
python run.py
canvas --task polarization --system.lattice-dim 2D \
  --system.input-structure polar.vasp --system.output-prefix bn \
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

Run `canvas --run workflow.json` to compare this pair against a 3 × 3
surface in one workflow. The two nodes use the same AA reference.
Compare the pair with entry 5 of the exported surface, counting from zero.
