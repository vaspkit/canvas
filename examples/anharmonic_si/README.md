# Si three-phonon validation

Use a Python environment with CANVAS installed from this checkout, h5py,
LAMMPS 2024.8.29.0.0 with its bundled Si.sw, phono3py and phonopy 4.14.0,
and phonors 0.9.0. These are example dependencies only. Run from this
directory in a new output tree. The independent CANVAS example produces
four PDFs and a report. It uses the LAMMPS Python library for forces.

```sh
scripts="$PWD"
out=$(mktemp -d)
mkdir "$out/quickstart"
(cd "$out/quickstart" && python "$scripts/run.py")
```

The following reproduces the paired results (local archive `benchmark/si_ifc3_20261212/README.md`).
Each extraction writes a fresh directory. Keep the files for subsequent
checks. The comparison uses fully enumerated grids and can take time.

```sh
python si.py 2 .0025 "$out/small"
python si.py 3 .0050 "$out/si3"
python si.py 3 .0025 "$out/fine"
python si.py 4 .0025 "$out/large"
python compare.py "$out/small" 2 .3 "$out/commensurate.npz"
python compare.py "$out/small" 3 .3 "$out/n2.npz"
python compare.py "$out/fine" 3 .3 "$out/resolved.npz"
python compare.py "$out/large" 3 .3 "$out/n4.npz"
for n in 4 5 7; do
    python compare.py "$out/fine" "$n" .3 "$out/q$n.npz"
done
python compare.py "$out/fine" 5 .2 "$out/q5n.npz"
python compare.py "$out/fine" 5 .4 "$out/q5w.npz"
python independent.py "$out"
python images.py "$out"
python boundary.py "$out"
python routes.py "$out/small" "$out/routes"
python report.py "$out"
```

`si.py` aligns compact arrays using a bijective periodic match. `compare.py`
feeds both solvers the phono3py arrays, while `independent.py` uses CANVAS
arrays for transport and checks shared-input phase space separately.
`images.py` changes the test interpolation only. `boundary.py` repeats
phonopy velocities at identical fractional coordinates. `routes.py` uses
the repository interface harness to compare reports and tables bytewise.
Inspect the CSV flags and printed residuals even when the script exits
successfully. Small-cell and unmatched-coordinate exceptions are expected.

## Space-group reduction

The Si adapter declares force covariance. Set `Silicon.ifc3_space_group = False`
before running `extract` in a separate output tree to reproduce the full
schedule. Use the same phono3py reference for both transport comparisons.
For a second system run `python argon.py "$out/ar"` in this directory with
a fresh destination. It compares unreduced and reduced FCC Ar with
phono3py and invokes all five routes with live LJ displacements.
See the paired results (local archive `benchmark/si_ifc3_20261212/reduction/README.md`).
