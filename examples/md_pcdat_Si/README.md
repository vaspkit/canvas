# Radial distribution from an archived silicon PCDAT

The PCDAT and the VASPKIT 726 reference come from the [CANVAS–VASPKIT MD parity
archive](../../benchmark/md_vaspkit_parity/README.md). The files can be read
offline without a VASP executable.

Run from this example directory.

```sh
canvas --run task.json
```

Compare result.json with reference.dat. The first dataset contains 256 distances
and RDF values. The peak is at 2.3046875 Å.

See the [tutorial](../../manual/tutorials/md_archive_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/md_pcdat_Si/receipt.json`).
