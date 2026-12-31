# replica_sampling

Swap a flat two-temperature ladder. All proposed exchanges pass. Frozen metadynamics checks use independent seeds.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py replica_sampling
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/replica_sampling/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/wsl-physics/numerics/prod1/metrics.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `samples` | `32` |
| `weight_ess` | `32` |
| `checkpoint.state.accepts` | `[40]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
