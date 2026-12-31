# Exercise a small silicon NEP fit

Use a Torch-enabled CPU installation. Keep train.extxyz and validation.extxyz separate and reserve test.extxyz for independent assessment. The SNES optimizer uses four individuals, two generations and seed 42. Stress training is disabled.

## Run

From the checkout root, copy the inputs to a fresh directory. Stop after validation if simulation or training is outside the budget. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/train_nep_Si/. "$work/"
cd "$work"
canvas --run task.json --validate-only
canvas --run task.json
```

## Interpret and check

Inspect out/ for the model and validation history. Compare predictions against held-out energies in eV/atom and forces in eV/Å with the same reference convention. resume.json extends the run to four generations using the original checkpoint. If restart fails, check the model settings and data hashes. Two generations cannot establish transferability.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).
