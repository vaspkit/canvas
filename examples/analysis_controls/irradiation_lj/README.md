# irradiation_lj

Compare two Cartesian kicks at a fixed time after a repulsive-core check. An unresolved threshold remains null.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py irradiation_lj
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/irradiation_lj/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/checks/additional/Ne/scan.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `directions.1.direction` | `[0, 1, 0]` |
| `directions.0.runs.1.residual_pairs` | `0` |
| `calibrated` | `false` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
