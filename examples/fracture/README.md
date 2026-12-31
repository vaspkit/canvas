# Rigid fracture examples

Use a CANVAS installation containing the fracture task. Set potential_file
to your local CuNi.eam.alloy in the selected manifest and choose a fresh
output_prefix. Each input is available as INI and JSON.

| Input | Geometry |
| --- | --- |
| [Cu001](Cu001.in) | 12-plane FCC Cu cleavage |
| [Ni001](Ni001.json) | 12-plane FCC Ni cleavage |
| [CuNi](CuNi.in) | Coherent Cu/Ni (001) interface |
| [Sigma5](Sigma5.json) | Cu twist boundary with and without Ni at site 71 |
| [NiSigma5](NiSigma5.in) | Ni twist boundary with and without Cu at site 71 |

The bulk cuts use the [Cu](../interface/Cu.vasp) and [Ni](../interface/Ni.vasp)
conventional cells. ExtXYZ files retain their original atom order. The
boundary opens after plane eight. Site numbers refer to these specific
structures. Recheck them if you regenerate or reorder atoms.

~~~bash
python -m canvas.fracture --run Cu001.in
python -m canvas.fracture --run Sigma5.json
~~~

## Reproduce the independent comparison

Run from this folder with ASE, SciPy, CANVAS and the LAMMPS Python module
with its compatible shared library. Use one MPI rank. Set LAMMPS_ROOT to
the directory containing share/lammps/potentials.

~~~bash
model="$LAMMPS_ROOT/share/lammps/potentials/CuNi.eam.alloy"
python compare.py "$model" ../../benchmark/fracture/repeat
~~~

The driver reconstructs all structures from the two conventional cells.
The supplied ExtXYZ files are the serialized examples for the CLI. See
[definitions](../../src/fracture/README.md) and numerical checks (local archive `benchmark/fracture/README.md`).

## Internal relaxation

Run `python -m canvas.fracture --run relaxed.in` or the equivalent
[JSON request](relaxed.json). Both use a deliberately coarse Cu(001)
check with two mobile planes. Change potential_file to match your model.
Use the same model variable as above for the independent checks.

~~~bash
python compare_relaxed.py "$model" repeat_regular Cu001 Ni001 CuNi Sigma5
python compare_relaxed.py "$model" repeat_reverse NiSigma5 --step 1.6
python compare_relaxed.py "$model" repeat_fine Cu001 Ni001 CuNi --step 0.1
~~~

The final command is a sensitivity diagnostic with known failures. The
driver sets the number of mobile planes per side with --mobile (default
one) and holds all other planes. The engine instead takes the number
of fixed outer planes per side. See results (local archive `benchmark/fracture/relaxed/README.md`).

## Adaptive opening

Place a copy of [Cu.vasp](../interface/Cu.vasp) and CuNi.eam.alloy in
the working directory with [adaptive.in](adaptive.in) or
[adaptive.json](adaptive.json). Both requests write the same output stem.
Run them in separate directories to keep both results.

~~~bash
canvas --run adaptive.in
python -m canvas.fracture --run adaptive.json
~~~

Run these checks from the example directory with the model path defined
above. The [interface check](check_interfaces.py) uses the installed
CANVAS package and CLI from the same Python environment and requires
the macOS MCP sandbox. Avoid overriding the installed package with
PYTHONPATH because the sandbox worker uses a clean Python environment.

~~~bash
python check_interfaces.py "$model"
python compare_relaxed.py "$model" accept_fine Cu001 Ni001 CuNi --adaptive --step 0.1
python compare_relaxed.py "$model" accept_half Cu001 CuNi Sigma5 --adaptive --step 0.5
python compare_relaxed.py "$model" accept_reverse NiSigma5 --adaptive --step 0.5
python compare_relaxed.py "$model" accept_wide NiSigma5 --adaptive --step 1.0
python compare_relaxed.py "$model" accept_grips Cu001 Ni001 --adaptive --mobile 5
~~~

See the adaptive validation report (local archive `benchmark/fracture/adaptive/README.md`)
for the distinction between an accepted adaptive grid and a fixed grid.

### Checking nearby states at a surface restart

Run the coarse interface case with the same model as above in a fresh folder.

~~~bash
python compare_relaxed.py "$model" repeat_cuni CuNi --adaptive --step 1.0 --mobile 1
~~~

LAMMPS uses the accepted grip shifts and restart types. At a converged
surface restart, displace its own relaxed mobile atoms by ±0.01 Å along z
from the same center and minimize each seed independently. Retain a converged
candidate if it lowers the energy by more than 1e−8 eV. The search does not
use CANVAS relaxed positions, traction or target gaps. Snapshot checks
separately evaluate the CANVAS coordinates. See the
before and after comparison (local archive `benchmark/regression/cuni_refine/README.md`).
