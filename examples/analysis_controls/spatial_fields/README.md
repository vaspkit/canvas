# spatial_fields

Subtract the mass-weighted flow before binning temperature and stress. The one-particle bin has no thermal degrees of freedom.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py spatial_fields
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/spatial_fields/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verified/pairs.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `bins.0.temperature_k` | `32.07262800031` |
| `bins.1.count` | `0` |
| `bins.2.temperature_k` | `null` |
| `bins.0.finite_lag_m2_s` | `1.6666666666666668e-07` |
| `bins.0.heat_w_m2.0` | `3204353268000000.0` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
