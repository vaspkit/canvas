# Size checks for dislocation glide paths

Use independently identified, relaxed paths with matching glide coordinates
in Å and equivalent line motion. One line assumes open transverse edges.
Two lines assume a verified neutral periodic dipole. The module cannot
infer the signs from total energies. The example yields 0.04 eV/Å.
An unresolved size or closure check withholds the barrier and stress.
A sampled slope is sensitive to path spacing. No core energy is inferred.

Run from a scratch directory with the installed package and a copy of
[the example](../../examples/dislocation/task.json).

```python
import json
from pathlib import Path
from canvas.dislocation import run_dislocation

params = json.loads(Path("task.json").read_text())["dislocation"]
result = run_dislocation(params)
print(result)
```

The default report is `canvas_dislocation.json`.

### Property figures

Automatic plotting emits `dislocation_profiles` and
`dislocation_closure` with the requested output prefix and format.
The profile plot combines all transverse sizes at the same displacement coordinates. The closure plot reports absolute endpoint mismatch even when the barrier is withheld.
Set `auto_plot=False` to skip figure generation. Set
`separate_figures=False` for a combined view. Retain a calculation
receipt to replay either plot from its archived samples.


## Relax a fixed-field core and measure mobility

For a general installed potential call `canvas.dislocation.core_motion.relax_core`
with a structure, potential and a Boolean mobile-atom mask. The outer atoms remain
fixed. A mixed fractional mask projects motion onto the allowed lattice vectors.
Check core topology and the existing size and endpoint criteria separately.

[glide_mobility](../../examples/analysis_controls/glide_mobility/task.json) fits
unwrapped glide positions in Å at times in ps. Use several signed resolved shears in
MPa and a common steady interval. The fit allows an intercept. Only a positive slope
$M$ defines the drag $b/M$ in Pa s.

Run the [relax_core_lj request](../../examples/analysis_controls/relax_core_lj/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
