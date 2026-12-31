# A vacancy in a frozen FCC Lennard-Jones lattice

The cell contains 2 × 2 × 2 conventional FCC cells with lattice constant
1.58 Å. The site at the origin is vacant. Of 31 Ar-labeled atoms only the
nearest neighbor at (0, 0.79, 0.79) Å can move. The model uses ε = 0.2 eV,
σ = 1 Å and a 1.50 Å cutoff below half the box length. The short cutoff
keeps each pair in the single-image regime. All values are synthetic.

Use one of the following commands in a fresh copy.

```sh
python run.py
canvas task.in
canvas --run task.json
```

The first two blind searches for regression seed 930 approach a saddle near
(0, 0.395, 0.395) Å. Their common constrained barrier is about 2.19654 eV.
Check the directed edges in `results/akmc_catalog.json`. Repeated hits
should count once in the total rate. The recorded jump in
`results/akmc_trajectory.extxyz` includes the full unwrapped displacement
and preserves the fixed atoms. With `single_vacancy = true` the corresponding
vacancy displacement has the opposite sign.

The short search checks event identity and image handling at modest cost.
A single jump leaves transport at `insufficient_sampling`. Independent
seeds and larger budgets would be needed to assess missing channels.
Neither the barrier nor the absolute residence time is a prediction for
experimental argon.
