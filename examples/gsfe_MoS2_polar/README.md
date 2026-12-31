# Sliding energy and polarization of a bilayer MoS₂

Use the [field environment and checkpoint](../../src/potentials/README.md#electric-fields)
with the `pt_head` head in float64. From the repository root run

```bash
cd examples/gsfe_MoS2_polar
canvas task.in
```

The parallel sheets have an in-plane lattice parameter of 3.16 Å,
a Mo-plane separation of 6.20 Å and an open z axis. The upper layer slides over the lower one from AA.
The 24 Å box height does not enter the polarization normalization.
These are idealized small cells at zero applied field. The comparisons
test the implementation with a fixed model and geometry. They do not
establish equilibrium geometry, accuracy against experiment or bistability.

Read `mos2_gsfe_polarization.json` next to the raw GSFE grid. On this
3 × 3 rigid grid the sampled energy range is about 196.86 mJ/m². The two
opposite shifts (1/3, 2/3) and (2/3, 1/3) have $P_z$ near +1.564 and
−1.564 pC/m. The first shift matches the target of the
[paired calculation](../polarization_MoS2/README.md). Compare
`delta_p_pc_m` at grid index 5 (zero based) with the paired result.

`PLOT.in` sets the colormap and resolution. View `mos2_gsfe.pdf`, the
separate `_px.pdf`, `_py.pdf`, `_pz.pdf` maps and `mos2_gsfe_p_vector.pdf`.
The last plot uses sampled in-plane arrows and a signed normal component.
The interpolant refines the display only. A surface span does not establish
a switching barrier. See the [GSFE contract](../../src/gsfe/README.md).

## Equivalent inputs

Use a fresh copy of the directory for each command. Keep the model at the
relative path shown below. The Python example calls the native API directly.

```bash
canvas --run task.json
python run.py
canvas --task gsfe --system.lattice-dim 2D \
  --system.input-structure initial.POSCAR --system.output-prefix mos2 \
  --potential.potential-type mace_field --potential.dataset-type pt_head \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.tensor-dtype float64 \
  --gsfe.grid-mesh '[3,3]' --gsfe.relax-mode rigid \
  --gsfe.calibrate-aa false --gsfe.calc-polarization true \
  --gsfe.calc-shear-stress false --gsfe.plot-tile '[1,1]'
```

For MCP copy the inputs and the checkpoint into an authorized workspace.
Set `potential.potential_file` to `MACEField-MH-1.model` in that workspace.
Pass the complete deck to `execute_request` as `request` with a new
`request_id`. The sliding benchmark (local archive `benchmark/ferroelectricity/README.md`)
checks all five calls.
