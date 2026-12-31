# fcc Al surface energies

The Wulff calculation uses 12-layer slabs cut from the included fcc Al cell. The
supplied Al_zhou.eam.alloy is the [LAMMPS Al EAM table](https://github.com/lammp
s/lammps/blob/stable_29Aug2024/potentials/Al_zhou.eam.alloy).

Run from this example directory.

```sh
canvas task.in
```

Read result_surface.json. The {111}, {110} and {100} energies are 0.830677,
0.953784 and 0.864781 J/m². Each agrees with a LAMMPS calculation using the same
potential and slabs.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/surface_Al/receipt.json`).
