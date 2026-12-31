# shear_lj

Impose opposite tangential wall velocities. Read wall traction in GPa and unwrapped drift in Å. The demonstration is transient.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py shear_lj
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/shear_lj/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/checks/additional/Ne/metrics.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `positions_a.3.0` | `[3.997, 4.0, 2.0]` |
| `positions_a.3.2` | `[4.003, 4.0, 18.0]` |
| `energy_error_ev` | `[0, 0, 0, 0]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
