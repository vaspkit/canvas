# Reconstruct an Ar free-energy surface

Use the 160 stored two-coordinate observations at 30 K. The histogram divides bin probability by bin area before taking −kBT ln ρ. This matters because the bins have unequal widths.

## Run

From the checkout root, copy the inputs to a fresh directory. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/free_energy_fes_Ar/. "$work/"
cd "$work"
canvas --run task.json --validate-only
canvas --run task.json
```

## Interpret and check

Open result_free_energy.json and result_heatmap.pdf. The finite minimum is zero eV at zero-based bin [5, 4]. Independently histogram cv_samples on bin_edges and check that the total probability is one. Empty bins are unknown, not zero-energy states. Extend the grid if samples fall outside it.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).
