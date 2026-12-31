# adaptive_lj

Bound a 1000 m/s free flight by rejecting the first two trials. The four accepted frames end at 4 fs. Compare an interacting pair separately.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py adaptive_lj
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/adaptive_lj/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/wsl-physics/numerics/collision/metrics.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `positions_a.4.0` | `[4.04, 4, 4]` |
| `time_fs` | `[0, 1, 2, 3, 4]` |
| `trials_rejected` | `2` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
