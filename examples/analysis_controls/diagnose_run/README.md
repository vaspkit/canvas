# diagnose_run

Distinguish a persistent imaginary mode, a sign change and inadequate independent sampling. These flags require follow-up.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py diagnose_run
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/diagnose_run/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/controls/flags.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `issues.0.kind` | `"undersampled"` |
| `issues.1.kind` | `"persistent_imaginary"` |
| `issues.2.kind` | `"unresolved_imaginary"` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
