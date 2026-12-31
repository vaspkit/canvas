# interface_windows

Fit bulk temperatures on both sides of a 10 K jump. Compare the two choices of bins and restrict the heat current to one path.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py interface_windows
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/first/interface_windows/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verified/pairs.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `fits.0.gradients_k_a` | `[1, 2]` |
| `consistent` | `true` |
| `fits.1.conductance_w_m2_k` | `160217663399.99997` |
| `fits.0.resistance_m2_k_w` | `6.2415090744607635e-12` |
| `fits.0.heat_flux_w_m2` | `1602176633999.9998` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
