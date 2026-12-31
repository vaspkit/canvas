# Cu/Ni work of adhesion

Use the two supplied oriented slabs and a normal gap of 1.95 Å. The deck scans
four in-plane registrations at this fixed gap. The included CuNi.eam.alloy is
the [LAMMPS Cu–Ni EAM table](https://github.com/lammps/lammps/blob/stable_29Aug2
024/potentials/CuNi.eam.alloy).

Run from this example directory.

```sh
canvas task.in
```

Read result_interface.json. The unshifted adhesion work is 5.00755773 J/m²,
within 5e-7 J/m² of the matching LAMMPS value.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/interface_CuNi/receipt.json`).
