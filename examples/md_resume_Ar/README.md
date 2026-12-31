# Verify a Langevin MD restart

Use initial.POSCAR and PLOT.json. Integrate at 30 K with a 0.5 fs step, seed 7, and a checkpoint every three steps. A restart must recover the integrator state and random stream.

## Run

From the checkout root, copy the inputs to a fresh directory. Stop after validation if simulation or training is outside the budget. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/md_resume_Ar/. "$work/"
cd "$work"
canvas --run task.json --validate-only
canvas --run task.json
```

## Interpret and check

After step six keep checkpoint.json and run `canvas --run resume.json --resume` in the same scratch directory. In a separate fresh copy run `canvas --run full.json`. Compare step 12 positions (Å), velocities and energies (eV) and check that no frame is duplicated. If provenance differs, restore the matching input and checkpoint. This is a continuity test only.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).
