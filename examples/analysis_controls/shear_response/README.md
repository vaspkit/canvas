# shear_response

Fit signed flow gradients with tensile-positive shear stress. Check a constant viscosity of 0.01 Pa s.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py shear_response
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/verified-wsl/revised/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/verified-wsl/revised/shear_response/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verified/pairs.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `rate_s` | `[-10000000000.0, 20000000000.0, 40000000000.0]` |
| `viscosity_pa_s` | `[0.01, 0.01, 0.01]` |
| `power_exponent` | `1` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
