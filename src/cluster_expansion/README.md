# Binary pair cluster expansion

Use one fixed binary sublattice and supply its pair orbits explicitly.
Rows are ordered site occupations. The fitted columns are a constant, mean
spin and one mean product per orbit, with multiplicities absorbed into the
coefficients. Use common per-atom energy references. Keep related rows in
one group and map every structure to the parent before fitting.
The example ring has coefficients 0.1, 0.2 and 0.3 eV/atom. Held-out
predictions and feature-range flags depend only on training folds.
No automatic symmetry identification or reconstructed lattices are assumed.

Run from a scratch directory with the installed package and a copy of
[the example](../../examples/cluster_expansion/task.json).

```python
import json
from pathlib import Path
from canvas.cluster_expansion import run_cluster_expansion

params = json.loads(Path("task.json").read_text())["cluster_expansion"]
result = run_cluster_expansion(params)
print(result)
```

The default report is `canvas_cluster_expansion.json`.

### Property figures

Automatic plotting emits `cluster_expansion_coefficients` and
`cluster_expansion_cross_validation` with the requested output prefix and format.
Basis index zero is the intercept. Index one is the point term. Subsequent entries follow the pair-orbit order. The dashed diagonal represents exact prediction.
Set `auto_plot=False` to skip figure generation. Set
`separate_figures=False` for a combined view. Retain a calculation
receipt to replay either plot from its archived samples.
