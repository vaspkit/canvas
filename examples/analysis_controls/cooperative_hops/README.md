# cooperative_hops

Resolve a closed two-particle swap and all pair terms in unwrapped collective motion. Site labels are supplied explicitly.

Use the installed CANVAS wheel with NumPy and SciPy. The [JSON](task.json)
and [INI](task.in) inputs are equivalent. The numerical LJ controls carry
their own parameters. This example needs no external model file.

From this directory run the following commands. The Python helper checks
the reference fields and writes the data to stdout.

```sh
python ../run.py cooperative_hops
canvas --run task.in
canvas --run task.json
```

[Shared CLI, MCP and workflow instructions](../README.md#dynamics-and-campaigns)
include the other routes and output placement. All five entry points
and the workflow passed this input. See the route results (local archive `benchmark/dynamics56-20261229-1921/release-wsl/records/results.json`),
raw values (local archive `benchmark/dynamics56-20261229-1921/release-wsl/records/cooperative_hops/python/case/raw.json`) and additional evidence (local archive `benchmark/dynamics56-20261229-1921/replay/agi.json`).
These numerical controls establish only the stated behavior.

| Result field | Reference |
| --- | --- |
| `simultaneous.0.closed` | `true` |
| `moments.1.self_a2` | `2` |
| `moments.1.collective_a2` | `2` |
| `moments.0.origins` | `2` |

Absolute tolerance 1e-10, relative tolerance 2e-08.
