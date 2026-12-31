# Coherent reversal in a compressed BaTiO3 cell

Place the trusted [field checkpoint](../../src/potentials/README.md#electric-fields)
in the repository models directory. Run one alternative in this folder.

```bash
canvas --run switching.in
canvas --run switching.json
canvas --task ferroelectricity --fe-mode switching --switch-images 3 \
  --input-structure polar.vasp --polar-reference reference.vasp \
  --potential-type mace_field --potential-file ../../models/MACEField-MH-1.model \
  --dataset-type pt_head --tensor-dtype float64 --output-prefix BaTiO3_switching
```

```python
from canvas import MACEFieldPotential, Structure, run_ferroelectricity

model = MACEFieldPotential("../../models/MACEField-MH-1.model", dataset_type="pt_head")
result = run_ferroelectricity(
    Structure.from_file("polar.vasp", backend=None), model,
    dict(polar_reference="reference.vasp", fe_mode="switching",
         switch_images=3, output_prefix="BaTiO3_switching"),
)
print(result["first_order_path_at_gamma"], result.get("forward_mev_cell"))
```

For MCP use the same JSON as the request in `execute_request` with the model
and both structures staged inside the authorized workspace.

The cell uses a prescribed in-plane lattice of 3.85 Å and c of 4.15 Å.
This imposed strain isolates one negative mode at the center. The cell is
held fixed for the endpoint optimizations and all three interior images.
In `BaTiO3_switching_ferroelectricity.json`, check the three Γ spectra and
`tangent_curvature_thz2`. The example has two local minima and one
imaginary frequency of magnitude 9.24 THz at the climbing image.
The symmetric path gives 84.60 meV/cell and a half-switch of 0.35 C/m².
These are model predictions for this strain and cell. The uncompressed
[comparison path](../ferroelectricity_BaTiO3) fails the curvature test.
