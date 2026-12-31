# hugoniostat_lj

Project thermal velocities at fixed compressed volume. Test the positive root and the zero endpoint energy residual in eV per atom.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py hugoniostat_lj
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/hugoniostat_lj/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verified/pairs.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `residual_ev` | `[0, 0, 0]` |
| `states.2.2` | `0.011111111111111112` |
| `compressed_on_locus` | `[true, true, true]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
