# surface_diffusion

Exclude an atom that leaves the surface layer. The short resident track cannot support a diffusion coefficient.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py surface_diffusion
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/advection/surface_diffusion/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verify/layers.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `residents` | `[0]` |
| `diagnostic.msd_a2` | `[0.0, 1.0, 4.0, 9.0]` |
| `diffusion_m2_s` | `null` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
