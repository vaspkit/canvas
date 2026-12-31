# Rigid Cu(001) cleavage

Use the supplied Cu cell to open the cleavage plane in 0.05 Å steps. The
included CuNi.eam.alloy is the [LAMMPS Cu–Ni EAM table](https://github.com/lammp
s/lammps/blob/stable_29Aug2024/potentials/CuNi.eam.alloy).

Run from this example directory.

```sh
canvas task.in
```

Read result_fracture.json for the peak traction of 20.41532 GPa and work of
4.00754523 J/m². Both were compared with the same cleavage calculation in
LAMMPS.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/fracture_Cu/receipt.json`).
