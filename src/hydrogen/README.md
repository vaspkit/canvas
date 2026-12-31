# Equilibrium hydrogen trapping

Supply independent site capacities and binding energies relative to one
bulk H reference. Put bulk first and use positive binding for attractive
traps. Set one of `h_total` or `h_mu_ev`. The example conserves two H
atoms across bulk and trap classes. This equilibrium calculation excludes
H–H interactions. Trapping alone cannot diagnose embrittlement.

Run from a scratch directory with the installed package and a copy of
[the example](../../examples/hydrogen/task.json).

```python
import json
from pathlib import Path
from canvas.hydrogen import run_hydrogen

params = json.loads(Path("task.json").read_text())["hydrogen"]
result = run_hydrogen(params)
print(result)
```

The default report is `canvas_hydrogen.json`.

### Thermal ramp

`canvas.hydrogen.desorption.thermal_desorption` takes an increasing
temperature grid, a linear heating rate in K/s, initial mobile and trapped
counts, trap capacities, release and surface escape barriers in eV,
prefactors and per-class recapture frequencies in inverse seconds.
The rate reports atoms per second. An endpoint maximum is not assigned a
peak temperature. A single observed peak cannot identify a trap energy.

### Property figures

Automatic plotting emits `hydrogen_occupancy` and
`hydrogen_inventory` with the requested output prefix and format.
Class zero is bulk. The first panel represents the fraction of each site class that is occupied. The second counts H atoms.
Set `auto_plot=False` to skip figure generation. Set
`separate_figures=False` for a combined view. Retain a calculation
receipt to replay either plot from its archived samples.


## Stress-dependent transport and separation

Use a common host, stress-adjusted dry energies and Cartesian formation-volume
tensors. The insertion and saddle shift is $-\sigma:\Omega$, with positive tensile
stress in GPa and volume in Å³. Supply exactly one of `h_total` and `mu_ev`. The
dilute capture and escape rates use the same saddle and the first joined site. Site
blocking and transient crack growth are outside the model.

Run the [stressed_separation request](../../examples/analysis_controls/stressed_separation/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
