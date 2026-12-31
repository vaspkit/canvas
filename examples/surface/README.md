# Surface examples and independent checks

Use an installed CANVAS version with the surface task. From this directory
edit potential_file in both task files if the local LAMMPS table has moved.
The supplied POSCAR is a conventional FCC Al cell at 4.08165490 Å.
The default example evaluates three families with twelve atomic planes each.

```bash
python -m canvas.surface --run task.json --validate-only
python -m canvas.surface --run task.in
python -m canvas.surface --run task.json
```

Open the Al example (local archive `benchmark/surface/Al/in/sample_wulff.pdf`) and
the numerical output (local archive `benchmark/surface/Al/in/sample_surface.json`).
The two requests use separate directories. To calculate a single surface
instead, select surface_type = energy, miller_index = [1, 1, 1] and a new prefix.

## Reproduce the comparison matrix

Use a Python environment with CANVAS, ASE, LAMMPS with its matching shared
library and EAM support, and pymatgen. The latter three packages are required
only for external checks. Set LAMMPS_ROOT to the LAMMPS package directory.
The scripts generate all test structures or read saved comparison energies.
Use a new output directory to preserve previous evidence.

```bash
out=../../benchmark/surface/repeat
python metals.py "$LAMMPS_ROOT/share/lammps/potentials" "$out"
python cuts.py "$out"
python layers.py "$out"
python shape_check.py "$out"
```

- **metals.py** uses Al_zhou.eam.alloy, Cu_zhou.eam.alloy, Ni_u3.eam,
  Au_u3.eam and Fe_mm.eam.fs. It checks all five Wulff calculations and
  Al stress, fixed planes, thickness and vacuum scans.
- **cuts.py** checks Si and NaCl plane cuts with a shared shifted LJ test
  interaction. The NaCl reservoir split is artificial and tests signs.
- **layers.py** builds rigid stacks with known layer assignments and compares
  every energy and traction point. For a shorter run add graphite, hBN or
  MoS2 as the second argument. Its common LJ interaction deliberately ignores
  species. These values are software tests only.
- **reference.py** owns the independent LAMMPS calls and cubic supporting-plane
  enumeration. **shape_check.py** also constructs all five Wulff shapes with
  pymatgen using LAMMPS energies.

See the [module guide](../../src/surface/README.md) and
validation record (local archive `benchmark/surface/README.md`).
