# Analysis of an archived silicon OSZICAR

The 100-step Si OSZICAR and VASPKIT 720 reference come from the [CANVAS–VASPKIT
MD parity archive](../../benchmark/md_vaspkit_parity/README.md). Keep the 3 fs
spacing and 20-frame block length.

Run from this example directory.

```sh
canvas --run task.json
```

Compare result.json with reference.json. Mean temperature is 2027.93 K and the
total-energy slope is 0.10010810 eV/ps.

See the [tutorial](../../manual/tutorials/md_archive_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/md_quality_Si/receipt.json`).
