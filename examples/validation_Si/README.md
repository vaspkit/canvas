# Compare two silicon potentials

Use POSCAR, Si.sw, Si.tersoff and refs.json together. The primary Stillinger–Weber and comparison Tersoff energies are normalized per atom and compared separately with the corresponding archived LAMMPS references.

## Run

From the checkout root, copy the inputs to a fresh directory. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/validation_Si/. "$work/"
cd "$work"
canvas --run task.json --validate-only
canvas --run task.json
```

## Interpret and check

Read out/properties.dat and out/validation_report.txt. Expected energies are −4.292094576853361 and −4.597731419006661 eV/atom respectively. Check the absolute difference against 1e-9 eV/atom. If it fails verify the element order and parameter files. Force and symmetry checks are disabled. Timings do not measure model accuracy.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).
