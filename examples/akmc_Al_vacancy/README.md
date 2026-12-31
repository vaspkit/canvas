# A constrained vacancy jump in periodic Al

Use CANVAS with MACE and place the existing `mace-mh-1.model` under
`../../models/` relative to this example. Keep that layout when copying.
The `omat_pbe` head runs on CPU with double precision. The cell has three
Al atoms and one vacant FCC site. The first two atoms are fixed. The
last atom is mobile in three dimensions.

Start from `initial.extxyz` in a fresh directory with **one** command.

```sh
python run.py
canvas task.in
canvas --run task.json
```

Compare the selected atom's *unwrapped* displacement and its saddle against
the [fixed-cell CI-NEB reference](../neb_Al_vacancy/README.md) before
comparing barriers. For the same hop the CI-NEB barrier is 0.9256739181 eV.
An independent AKMC search probe with seed 5 found 0.9256739172 eV and
a residual force of 7.47 × 10⁻⁵ eV/Å. A discrepancy greater than 0.001 eV
for that channel warrants checking the cell, constraints, endpoint images
and potential head. No final structure is used during discovery.

The regression seed 11416 was selected to perturb the mobile atom into
the same quadrant twice for a short rediscovery check. The 0.6 Å initial
perturbation and 0.12 Å step cap limit the search cost. For exploratory
work use independent seeds, more search attempts and longer repeat windows.
Inspect `results/akmc_report.json`, `results/akmc_catalog.json` and
`results/akmc_events.dat` for the actual outcome. A paused search has no
fabricated step. To extend its search budget, increase `max_searches` and
run `canvas --run task.json --resume` without moving the journal.

The single-vacancy displacement here is the negative net atomic displacement.
The constant 10¹³ Hz prefactor is illustrative. One jump in this tiny frozen
cell cannot determine a diffusion coefficient or dilute-limit transport.
