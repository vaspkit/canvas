# scan_plan

Check mesh planning on interleaved periodic axes. Keep the explicit mesh and evaluate the separately observed plateau.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py scan_plan
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/records/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/records/scan_plan/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verify/plan.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `stop` | `true` |
| `parameters.qpoint_mesh` | `[10, 1, 10]` |
| `trials.1` | `[6, 1, 6]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
