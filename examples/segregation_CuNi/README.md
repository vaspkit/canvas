# Ni segregation at a Cu Σ5 grain boundary

Replace Cu with Ni at each of 18 specified sites in the supplied 160-atom
boundary. Coordinates are fixed. Site 31 is the bulk reference. The included
CuNi.eam.alloy is the [LAMMPS Cu–Ni EAM table](https://github.com/lammps/lammps/
blob/stable_29Aug2024/potentials/CuNi.eam.alloy).

Run from this example directory.

```sh
canvas task.in
```

Read result_segregation.json for differences from the bulk reference site. Site
1 gives +0.18719554 eV. All 18 energies match the fixed-geometry LAMMPS values
within 1e-8 eV.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/segregation_CuNi/receipt.json`).
