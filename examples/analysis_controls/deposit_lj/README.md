# deposit_lj

Add two Ar atoms one step apart. The age-dependent counts fall from 2 to 1. Flight paths are included until a separate residence selection.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py deposit_lj
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/deposit_lj/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/checks/additional/Ar/deposit/canvas.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `incident_m2_s` | `1.6666666666666665e+32` |
| `counts` | `[2, 2, 2, 1]` |
| `lateral_msd_a2` | `[0.0, 4e-06, 1.6e-05, 3.6e-05]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
