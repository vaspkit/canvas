# Ar force, stress and NVE validation

Use the supplied Ar structure and analytic Lennard-Jones potential. The
calculation checks analytic derivatives against central differences and compares
NVE at 1 and 0.5 fs over the same length of physical time.

Run from this example directory.

```sh
canvas task.in
```

Read out/validation_summary.json. The largest force error is 1.04e-9 eV/Å. The
ratio of the two maximum energy deviations is approximately four.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/validation_Ar/receipt.json`).

For an isolated example that prepares a label queue without new simulation
data, see [EOS and elastic targets](targets/README.md).
