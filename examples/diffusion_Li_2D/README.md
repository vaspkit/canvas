# Two-dimensional Li hopping network

Use a writable copy and run one of the following equivalent commands.

```sh
canvas task.in
canvas --run task.json
python run.py
```

The model has one site per 2 × 3 Å² periodic cell, four directed hops,
and charge +e. Each direction has rate 10¹² s⁻¹. For independent Poisson
jumps the reference tensor has Dxx = 4 × 10⁻⁸ and Dyy = 9 × 10⁻⁸ m²/s.
The finite 500-event estimate fluctuates. This artificial model has no
experimental comparator. See tests/test_rd_sheet.py for a rotated slab.

Inspect transport in canvas_network.json. The in-plane sheet conductance
is e²D/(A kBT) in S. Vacuum does not enter A. To also obtain S/m set
effective_thickness_angstrom to a physically justified positive thickness
under diffusion. Do not use the vacuum spacing.

In a fresh copy of `task.json`, add `"master_equation": true` under
`diffusion` and run `canvas --run task.json`. The deterministic result
`master_equation.tensor_m2_s` has diagonal entries 4e-8, 9e-8 and 0.
The rank of `components[0]` is 2. Inspect the finite-walk estimate
separately because its statistical uncertainty remains.
