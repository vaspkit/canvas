# Solid Ar thermodynamic integration

The 4-atom fcc input and analytic Lennard-Jones potential reproduce the 5 K
Frenkel–Ladd example in examples/atomistic/ti. The calculation samples three
coupling strengths and anchors one atom to remove translation.

Run from this example directory.

```sh
canvas task.in
```

Read result_atomistic.json. The trapezoid integral is −0.19861613 eV per cell.
Including the pinned reference and the anchor correction gives −0.18967932 eV
per cell.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/atomistic_Ar/receipt.json`).
