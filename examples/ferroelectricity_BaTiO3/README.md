# BaTiO3 polar distortion scan

Run in this directory. The input is a prescribed five-atom tetragonal distortion
with lattice lengths 4.00, 4.00 and 4.04 Å. The reference has the same lattice.
Keep the two VASP-format files in the same atom order.

```bash
canvas task.in
# Equivalent JSON
canvas --run task.json
# Equivalent direct CLI
canvas --task ferroelectricity --input-structure polar.vasp \
  --polar-reference reference.vasp --output-prefix bto \
  --potential-type mace_field --potential-file ../../models/MACEField-MH-1.model \
  --dataset-type pt_head --tensor-dtype float64
```

These commands require the [field environment](../../src/potentials/README.md#electric-fields).
Run one command at a time. Each writes `bto_ferroelectricity.json`.
The two PDFs show ΔE and ΔP. At λ = 1 expect about −24.79 meV/cell and +0.215 C/m² along z.

```python
from canvas import MACEFieldPotential, Structure, run_ferroelectricity

model = MACEFieldPotential("../../models/MACEField-MH-1.model", dataset_type="pt_head")
result = run_ferroelectricity(
    Structure.from_file("polar.vasp", backend=None), model,
    {"polar_reference": "reference.vasp", "output_prefix": "bto"},
)
print(result["delta_p_c_m2"])
```

For MCP copy the inputs and checkpoint under the workspace root and update
`potential_file` to the workspace-local path. Pass the JSON object as
`request` to `execute_request` with the example directory as `workdir`.

## Existing native MACE installation

```bash
canvas --run mace.in
# Equivalent JSON
canvas --run mace.json
```

Use `../../models/mace-mh-1.model` with `omat_pbe`.
This produces an energy-only path in `mechanical_ferroelectricity.json`. To estimate ΔP as well, add `born_file = ../polarization_BaTiO3/BORN` under `[ferroelectricity]`.

[Method and limitations](../../src/ferroelectricity/README.md)

## Modes and interpretation

Run each command here with the same trusted model. Each named calculation
also includes an equivalent deck in the other input format.

| Command | Observation |
| --- | --- |
| `canvas --run soft_mode.in` | The selected A2u instability has magnitude 7.60 THz. Inspect the two output structures. |
| `canvas --run landau.json` | The projected sixth-order fit gives a depth of 27.86 meV/cell and an amplitude of 0.26 C/m². |
| `canvas --run workflow.json` | The positive and negative structure ports feed separate polarization calculations. Check opposite signs. |
| `canvas --run switching.json` | Negative control. The band rises 28.24 meV/cell but both endpoints have two imaginary modes and the center has three. |

The negative control must report `first_order_path_at_gamma=false` and withhold
the labeled barriers. Use the [strained example](../ferroelectricity_BaTiO3_strained)
for a path with stable endpoints and a first-order saddle.

### Serial inheritance

Use `canvas --run serial_scan.json` to forward the unmodified input after
a scan, or `canvas --run serial_soft_mode.json` to pass the positive amplitude
to polarization. The latter produces ΔPz near −0.19 C/m². A positive amplitude
follows the sign convention of the selected eigenvector and can produce
a negative z component. Prefer the explicit workflow ports to branch.
