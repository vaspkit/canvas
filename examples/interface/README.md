# Interface examples

Run from this directory after installing CANVAS with the interface task.
Update potential_file in both manifests to point to the same local LAMMPS
CuNi.eam.alloy table. The two requests have separate output stems.

```bash
python -m canvas.interface --run task.in
python -m canvas.interface --run task.json
```

For the relaxed grid, use [relaxed.in](relaxed.in) or
[relaxed.json](relaxed.json) with a local `CuNi.eam.alloy` in this
directory or set `potential_file` to its location. Keep the supplied Cu
and Ni structures. Choose a fresh stem for repeated runs.

```bash
canvas --run relaxed.in
canvas --run relaxed.json
```

The files under `../../benchmark/interface/relaxed_in/` and
`../../benchmark/interface/relaxed_json/` include `sample_interface.json`
and `sample_interface_report.txt`. Expect approximately 5.10785 J/m²
at zero shift and 3.49743 J/m² at (0, 0.5) for the tested table.

To reproduce the external checks, use an environment with ASE and the
LAMMPS Python module and its matching native library. Set LAMMPS_ROOT to
the folder containing share/lammps/potentials. Use a fresh output directory.

```bash
model="$LAMMPS_ROOT/share/lammps/potentials/CuNi.eam.alloy"
python compare.py "$model" ../../benchmark/interface/repeat
python compare.py "$model" ../../benchmark/interface/periodic_repeat periodic_relaxed
python compare.py "$model" ../../benchmark/interface/twist_repeat sigma5_relaxed
python compare.py "$model" ../../benchmark/interface/adhesion_repeat relaxed
```

The default suite covers static Cu/Ni adhesion, periodic excess, the perfect
Cu limit, the Sigma5 twist, an idealized graphene/h-BN LJ test and an offset
Cu/Ni normal relaxation. The `relaxed` case uses the original unshifted
grid. To run CANVAS alone, set `relax_atoms = true`, `max_iters = 1500`
and `force_tol = 1e-5` in the existing interface section. Keep the same
2 × 2 grid and 1.95 Å initial gap.

For this table two registries need a one-sided cutoff check. The comparison
uses an independent ASE assembly, LAMMPS CG and, if needed, SciPy SLSQP
with LAMMPS energies and forces. Inspect `comparison.json` for the raw
forces, individual work values and acceptance. See the
[module guide](../../src/interface/README.md) and
paired results (local archive `benchmark/interface_segregation_20261212/README.md`).
