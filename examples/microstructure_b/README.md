# Cu bicrystal example

Copy this directory to a fresh folder. With CANVAS and OVITO 3.12
available in the same Python environment, run `canvas --run task.in`
there. No potential is needed. The Cu Σ5 bicrystal is stretched by 1%.
Read `cu_local_structure.json` and the separate PDF profiles. Expect
two grains of 60 atoms, 40 unassigned atoms, one connected 160-atom
cluster at 3.2 Å and zero empty or excess sites after affine mapping.
This is a negative control for stacking faults. See the
positive controls (local archive `benchmark/phase6b_20261213/README.md`).

For JSON run `canvas --run task.json`. For Python use

```python
import json
from pathlib import Path
from canvas import Structure
from canvas.local_structure import analyze_structure

params = json.loads(Path("task.json").read_text())["local_structure"]
result = analyze_structure(Structure.from_poscar(), params)
print(result["grain_sizes"], result["wigner_seitz"]["vacancies"])
```

See the recorded CLI flags (local archive `benchmark/phase6b_20261213/routes/cli/command.json`)
and MCP request (local archive `benchmark/phase6b_20261213/routes/mcp/command.json`).
Use your own executable and working directory. An ambiguous WS boundary
requires checking the reference origin and alignment before interpreting defects.
