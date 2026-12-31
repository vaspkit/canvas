# piston_lj

Drive a rigid lower layer at 800 m/s. Check the prescribed drift and external work. The wave equilibrium test is separate.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py piston_lj
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/piston_lj/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/checks/additional/Ar/metrics.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `positions_a.4.0` | `[4, 4, 4.032]` |
| `energy_error_ev` | `[0, 0, 0, 0, 0]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
