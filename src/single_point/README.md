# Single-point evaluation

Evaluate energy, forces and available stress without changing geometry.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/single_point_Ar/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/single_point_Ar/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/single_point_Ar
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task single_point --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("single_point", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Single-point evaluation — Fixed geometry, Potential, Model capabilities, Single point, Results](figures/single_point.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Fixed geometry] --> B[Check model] --> C[Evaluate] --> D[Energy and derivatives]
```

</details>

$$
\mathbf F_i=-\nabla_i E,\quad \sigma_{ij}=V^{-1}\partial E/\partial\epsilon_{ij}
$$

Energy is in eV per cell and force in eV/Å. The native tensile-positive stress is in eV/Å³ when available. The shifted LJ pair gives approximately −0.007975989 eV.

Compare central differences at several step sizes away from the cutoff. Isolated systems need no bulk stress.

## Task parameters

This task uses only the shared system, potential and execution options.

Shared controls are listed by `canvas --task single_point --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/17_single_point.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.
