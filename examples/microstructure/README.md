# Cu Σ5 grain orientations and local strain

Copy this directory to a fresh working location. Enter the copy and run

```sh
canvas --run task.in
```

Use an installed CANVAS and the optional OVITO Python package in the same
interpreter. No calculator or MD run is required. The [Cu twist cell](../segregation/Cu_Sigma5.vasp)
is `reference.vasp`. The current `POSCAR` keeps its 160 fractional positions
in order and increases the third cell vector by 1%. Both cells are periodic.

Inspect `cu_local_structure.json`. Expect two 60-site FCC grains and 40
unassigned sites when the minimum size is 20 and orphan adoption is off.
The grain labels can swap. `invalid_fits` should be zero, the zz strain
should be 0.01005 and the nonaffine displacements should be negligible.
Use `cu_local_structure_grain_id.pdf` for populations and
`cu_local_structure_csp_a2.pdf` for centrosymmetry by site. Inspect the
underlying values when zooming into nearly zero residuals.

If OVITO is unavailable, disable `calculate_grains` and `calculate_voronoi`
and keep `calculate_ptm` off. The native calculations remain available.
If the default minimum of 100 excludes the small grains here, restore
`min_grain_size = 20`. Always check the threshold against the physical
grain size and the orientation spread.

## Equivalent entry points

Use separate directories to retain outputs from different invocations.

```sh
canvas --run task.json

canvas --task local_structure \
  --system.input-structure POSCAR --system.pbc-dimension 3 \
  --local_structure.neighbor-cutoff 3.2 --local_structure.neighbor-count 12 \
  --local_structure.neighbor-details true --local_structure.adaptive-cna true \
  --local_structure.calculate-grains true --local_structure.min-grain-size 20 \
  --local_structure.calculate-voronoi true \
  --local_structure.reference-structure reference.vasp \
  --local_structure.auto-plot true --local_structure.output-prefix cu
```

For Python import run

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.local_structure import analyze_structure

params = json.loads(Path("task.json").read_text())["local_structure"]
result = analyze_structure(Structure.from_poscar("POSCAR"), params)
print(result["grains"], result["unassigned"])
```

For MCP launch the stdio server in the copy

```sh
canvas --mcp --root "$PWD" --allow-execute --allow-operation local_structure
```

After initialization, call `execute_request` with the parsed `task.json`
as the `request` argument. The worker must be able to import OVITO in
the installed environment without a shell-specific PYTHONPATH.

See the [methods](../../src/local_structure/README.md) and
paired values (local archive `benchmark/phase6a_20261213/README.md`).
