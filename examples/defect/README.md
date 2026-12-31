# FCC vacancy and pair binding

The two task files use the same four-site Al conventional cell and a 2 × 2 × 2
supercell. Both refer to a local LAMMPS EAM table. Update **potential_file**
in both files if the table is elsewhere. Do not rename a different model to
match the example. Both commands use the installed CANVAS package.

```bash
cd examples/defect
python -m canvas.defect --run task.in
python -m canvas.defect --run task.json
```

Compare the **sample_defects.json** files under
Al/n2 (local archive `benchmark/defect/Al/n2`) in the in and json directories.
There are 32 perfect-cell atoms and 192 unordered nearest-neighbor pairs
in a single orbit. The first row gives the pair formation and binding energies.
The isolated energies give the monovacancy formation energy after subtracting
31/32 of the perfect-cell energy.

## Reproduce the independent comparison

From this directory set LAMMPS_ROOT to the folder containing the lmp executable
and share/lammps/potentials with Al_zhou.eam.alloy and Cu_zhou.eam.alloy.
The reference script creates its own FCC cells. The CANVAS script verifies the
table digests before minimizing and comparing each result. Use a new output
folder to preserve earlier runs.

```bash
out=../../benchmark/defect/repeat
python lammps_reference.py "$LAMMPS_ROOT" "$out"
python run.py "$LAMMPS_ROOT/share/lammps/potentials" "$out"
```

## Reproduce the small vacancy hop

```python
import os
from pathlib import Path

from canvas import DefectEngine, EAMPotential, Structure

model = Path(os.environ["LAMMPS_ROOT"]) / "share/lammps/potentials/Al_zhou.eam.alloy"
result = DefectEngine(
    Structure.from_poscar("POSCAR"), EAMPotential(str(model)),
    defect_type="migration", supercell=[2, 2, 2], image_count=3,
    force_tol=0.0001, neb_force_tol=0.03,
    output_prefix="../../benchmark/defect/repeat/Al/n2/migration/sample",
).run()
print(result.candidates[0]["forward_ev"])
```

Review the [module guide](../../src/defect/README.md) for the workflow,
selection rules and limits and the benchmark (local archive `benchmark/defect/README.md`)
for measured errors.

## Al vacancy walk

Place the LAMMPS file `Al_zhou.eam.alloy` beside the supplied POSCAR
or update the potential path in `migration_kmc.in`. Run
`canvas --run migration_kmc.in`. Check for converged CI-NEB, about
0.334018 eV in either direction, rank 3 in `sample_network.json` and
1001 time records in `sample_kmc_1.dat`. The 10 THz prefactor is an
illustrative assumption. See [kinetics](../../src/defect/README.md).
