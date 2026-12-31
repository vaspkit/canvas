# Intermittent hydrogen-bond correlation in liquid water

The water AIMD archive comes from the [CANVAS–VASPKIT MD parity
archive](../../benchmark/md_vaspkit_parity/README.md). This XDATCAR retains
every twentieth frame of the 1 fs archive with matching atom order. Reference
values were extracted from VASPKIT 729 for the same thinning, O1–H17 pair and
selections.

Run from this example directory.

```sh
canvas --run task.json
```

Compare the 101 correlation values and origin counts in result.json with
reference.dat. At 20 fs the correlation is 0.82389937.

See the [tutorial](../../manual/tutorials/md_archive_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/md_hbond_H2O/receipt.json`).
