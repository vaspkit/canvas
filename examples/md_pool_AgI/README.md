# Pooled ionic conductivity of α-AgI

Two 16-atom NVT simulations at 650 K were run as WSL2 jobs 1877_0 and 1877_1.
The saved 301-frame trajectories are bundled. To rerun sampling, use the
respective task.json in agi-29541 and agi-29542. Both use
models/mace_model.model (SHA-256
01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845).

Run from this example directory.

```sh
canvas --run task.json
```

Read result.json. The pooled Einstein and Green–Kubo estimates are 350.78 and
334.05 S/m. Independent direct lag sums agree, with substantial variation
between the two replicas.

See the [tutorial](../../manual/tutorials/md_archive_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/md_pool_AgI/receipt.json`).
