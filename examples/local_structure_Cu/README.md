# Local strain at a Cu Σ5 grain boundary

The 160-atom reference comes from the bundled Cu Σ5 boundary used in the
segregation example. POSCAR preserves the fractional coordinates while
increasing the third lattice vector by 1%. The analysis uses native CNA and
atomic strain without OVITO.

Run from this example directory.

```sh
canvas task.in
```

Read result_local_structure.json. The strain component Ezz is 0.01005 at each
site. CNA identifies 120 FCC sites and 40 other sites.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/local_structure_Cu/receipt.json`).
