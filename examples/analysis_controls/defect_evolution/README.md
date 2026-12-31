# defect_evolution

Track a vacancy, an excess occupant, line length and an unwrapped boundary crossing. Supply segmented lines in Å.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py defect_evolution
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/wsl/routes1/second/defect_evolution/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/verified/pairs.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `vacancies` | `[0, 1, 0]` |
| `line_length_a` | `[0, 1, 0]` |
| `speed_m_s` | `[40000, 10000]` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
