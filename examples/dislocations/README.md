# BCC iron screw array

Copy this directory to a fresh working folder. Use a CANVAS environment
with OVITO 3.12.0 and run `canvas --run task.in`. The included POSCAR is
the static snapshot. The optional frames.extxyz contains three independent
configurations. No force field is required.

Open `fe_local_structure.json`. Expect four periodic lines in `dxa.lines`,
about 29.74 Å total length and a density near 1.68e17 per square meter.
The trajectory has 0, 4 and 0 lines. See the separate network, length,
density and junction PDFs. Choose the crystal structure BCC for this
example. A chemical symbol such as Fe is invalid for `dxa_lattice`.

For JSON use `canvas --run task.json`. For direct Python use

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.local_structure import analyze_structure

params = json.loads(Path("task.json").read_text())["local_structure"]
result = analyze_structure(Structure.from_poscar(), params)
print(result["dxa"]["family_lengths_a"])
```

The CLI flags (local archive `benchmark/phase6c_20261213/routes/cli/command.json`)
and MCP payload (local archive `benchmark/phase6c_20261213/routes/mcp/command.json`)
use the same deck. Substitute your executable and working directory.
The verification record (local archive `benchmark/phase6c_20261213/README.md`)
describes the imposed displacement and scope.
