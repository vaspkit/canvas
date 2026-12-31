# Cu segregation and binding examples

Use a CANVAS installation containing the segregation task. Set potential_file
in each manifest to your local CuNi.eam.alloy. Use a fresh output_prefix to
retain previous results. Paths resolve from the manifest directory.

```bash
python -m canvas.segregation --run surface.in
python -m canvas.segregation --run bulk.json
```

The [surface example](surface.json) samples one Ni substitution in each
of eight Cu(001) planes. Site 25 in plane four defines zero. Remove the
dopant field to compare vacancies instead. The [bulk example](bulk.in)
holds a vacancy at site 1 and places Ni in four coordination shells.
The single-solute segregation column should be zero to numerical precision
in homogeneous FCC Cu. The separate binding column measures association.

## Free Ni substitution at the Cu Σ5 (001) twist boundary

Use the [160-site POSCAR](Cu_Sigma5.vasp) with [gb_Ni.in](gb_Ni.in) or
[gb_Ni.json](gb_Ni.json). Supply `CuNi.eam.alloy` next to the input or
set `potential_file` to its location. In this directory run either command.

```bash
canvas --run gb_Ni.in
canvas --run gb_Ni.json
```

The cell is fixed and all three components of each atom are free. The
18 samples include reference site 31. For this table site 1 should yield
about −0.01618 eV relative to site 31. Check `sample_segregation.json`
and `sample_segregation_report.txt` in `../../benchmark/segregation/gb_Ni_in/`
or `../../benchmark/segregation/gb_Ni_json/`. A `cutoff_stationary`
entry indicates a one-sided minimum. See the raw force in the report.

To compare only Ni substitution with LAMMPS, run from this example directory.

```bash
model="$LAMMPS_ROOT/share/lammps/potentials/CuNi.eam.alloy"
python compare.py "$model" ../../benchmark/segregation/ni_repeat --gb --free --ni-only
python compare.py "$model" ../../benchmark/segregation/ni_tight --gb --free --ni-only --tight-ni
python compare.py "$model" ../../benchmark/segregation/ni_long --gb --free --ni-only --long
```

The first run uses 500 steps and 1e-4 eV/Å. The second uses 3e-5 eV/Å.
The third keeps 1e-4 eV/Å and allows 2000 steps. These switches belong
to the comparison script. The accepted energy difference is below 1e-6 eV
in all three runs. See the per-site results and solver details (local archive `benchmark/interface_segregation_20261212/README.md`).

## External comparison

Run from this directory with ASE, SciPy and a LAMMPS Python module with
its matching shared library. Supply a new destination for every run.

```bash
model="$LAMMPS_ROOT/share/lammps/potentials/CuNi.eam.alloy"
python compare.py "$model" ../../benchmark/segregation/repeat
python compare.py "$model" ../../benchmark/segregation/free_repeat --gb --free
python compare.py "$model" ../../benchmark/segregation/long_repeat --gb --free --long
```

The first command tests ten cases. The last two are diagnostic free-grain
runs with 500 and 2000 CANVAS steps. They exit nonzero if any case fails.
The script uses [FCC Cu](../interface/Cu.vasp) to build CANVAS cells and
independent ASE coordinates to build LAMMPS cells. It matches sites by
position. See the [module guide](../../src/segregation/README.md) and
comparison records (local archive `benchmark/segregation/README.md`).

To diagnose the three total-energy outliers from the extended free vacancy
run, repeat sites 61, 91 and 3 with reference 31 and a tighter CANVAS
force threshold of 3e-5 eV/Å.

```bash
python compare.py "$model" ../../benchmark/segregation/refine_repeat --gb --free --long --refine --outliers
```

Omit --outliers to repeat all 18 vacancy sites with the tighter threshold.
