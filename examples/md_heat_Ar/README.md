# Inspect a short argon heat-current correlation

Use initial.POSCAR, the supplied LJ potential and the 30 K initialization. Green–Kubo integration uses the heat-current autocorrelation. The NVE run uses a 1 fs step, 64 total steps, 16 equilibration steps and a maximum lag of 12.

## Run

From the checkout root, copy the inputs to a fresh directory. Stop after validation if simulation or training is outside the budget. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/md_heat_Ar/. "$work/"
cd "$work"
canvas --run task.json --validate-only
canvas --run task.json
```

## Interpret and check

Inspect the result-prefixed heat-current and conductivity outputs. Check lag spacing, units (W m⁻¹ K⁻¹) and the running integral against a direct correlation of the same samples. Extend the production window and use independent replicas if there is no plateau. This short example tests output, not bulk conductivity.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).

## Paired drives and reversed baths

In the same fresh copy, run either or both short tests.

```sh
canvas --run hnemd.json
canvas --run nemd.json
```

- `hnemd_atomistic.json` contains two field magnitudes and both signs per
  magnitude. Integrate `paired_interaction_w_m_k_thz` by multiplying its
  bin sum by `bin_width_thz` from either spectrum. This is the interaction
  part of the longitudinal response.
- `nemd_atomistic.json` uses a 40-atom periodic chain of ten FCC conventional
  cells along z. The hot and cold planes are half a box apart. Two equal
  paths share the flux. The recorded bins follow one path. Ar is uniform,
  so the midpoint is a test dividing surface with no material boundary.
  Do not infer a physical boundary resistance or rectification.

Both use two equilibration steps and 32 production steps at 0.5 fs.
Expect `unresolved`. For physical estimates increase the length, time,
lateral size and number of independent replicas. See the
[protocols](../../src/atomistic/README.md#driven-heat-transport).
