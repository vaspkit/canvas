# BaTiO3 bulk electric polarization

Run in this directory. The input is a prescribed five-atom tetragonal distortion
with lattice lengths 4.00, 4.00 and 4.04 Å. The reference has the same lattice.
Keep the two VASP-format files in the same atom order.

```bash
canvas task.in
# Equivalent JSON
canvas --run task.json
# Equivalent direct CLI
canvas --task polarization --input-structure polar.vasp \
  --polar-reference reference.vasp --output-prefix bto \
  --potential-type mace_field --potential-file ../../models/MACEField-MH-1.model \
  --dataset-type pt_head --tensor-dtype float64
```

These commands require the [field environment](../../src/potentials/README.md#electric-fields).
Run one command at a time. Each writes `bto_polarization.json`.
Expect ΔPz near +0.215 C/m². The dielectric response is electronic only.

```python
from canvas import MACEFieldPotential, Structure, run_polarization

model = MACEFieldPotential("../../models/MACEField-MH-1.model", dataset_type="pt_head")
result = run_polarization(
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
canvas --run born.in
# Equivalent JSON
canvas --run born.json
```

Use `../../models/mace-mh-1.model` with `omat_pbe`.
The supplied BORN tensors come from the reference VASP DFPT calculation (Ba_sv, Ti_pv, O, PBE, 520 eV, 4×4×4 Γ mesh). The dielectric off-diagonal noise was set to zero. Expect +0.290 C/m² in `linear_polarization.json` using the projected Born charges.

[Method and limitations](../../src/polarization/README.md)

## Tensor checks and optical modes

Run `canvas --run verify.in` to compare four independent derivatives.
Use `canvas --run lattice.json` to compute the Γ modes and directional limit.
`canvas --run full.json` combines both. Each mode also has the other input format.
Check the response JSON and the generated full BORN file. Two negative
optical frequencies near −5.91 THz preclude a stable static tensor in
this fixed geometry. Compare [relaxed ZnO](../polarization_ZnO) for a
positive optical spectrum.
