# Uniform field relaxation of BaTiO3

Use the [MACE-Field checkpoint](../../src/potentials/README.md#electric-fields).
Both runs start from the same five-atom distortion. Compare fixed lattice
and simultaneous ion and cell relaxation at a Cartesian field of
0.001 V/Å along z. Run in separate working copies for independent logs.

```bash
canvas --run positions.in
canvas --run both.json
```

Each deck also has an equivalent version in the other format.
Inspect the final forces and stress in the respective relaxation reports.
At fixed cell the volume stays at 64.64 Å³. The zero applied mechanical
pressure run reaches 67.99 Å³. A stationary result at one field cannot
establish hysteresis, domain switching or equilibrium phase stability.
