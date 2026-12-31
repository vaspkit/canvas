# shock_balance

Interpolate one descending front per frame and test a known 2000 m/s mechanical jump. The separate archived Al gate failed.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py shock_balance
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/shock_balance/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/shock/al120.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `speed_m_s` | `2000` |
| `candidate` | `true` |
| `front_a` | `[1.5, 2.5, 3.5, 4.5, 5.5, 6.5]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
