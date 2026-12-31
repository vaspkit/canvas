# run_campaign

Count executed, reused and deferred requests with a one-attempt budget. Feed the archive back for recovery.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py run_campaign
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/verified-wsl/revised/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/verified-wsl/revised/run_campaign/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verified/batch.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `attempts` | `1` |
| `jobs.1.status` | `"deferred"` |
| `jobs.2.status` | `"reused"` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
