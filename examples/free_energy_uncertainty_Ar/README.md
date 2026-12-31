# Estimate uncertainty in an Ar free-energy cycle

Sum the signed edge means in cycle_series_ev. Use blocks of ten samples, 100 bootstrap draws and seed 13 to estimate sampling error.

## Run

From the checkout root, copy the inputs to a fresh directory. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/free_energy_uncertainty_Ar/. "$work/"
cd "$work"
canvas --run task.json --validate-only
canvas --run task.json
```

## Interpret and check

In result_free_energy.json check closure_ev against the sum of edge means. The stored series give 6.12481e-5 eV with a reported standard error of 1.22722e-5 eV. Check autocorrelation and block-size sensitivity before interpreting this mismatch. Six blocks per edge do not establish convergence.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).
