# Elastic response of four-atom fcc Al

Use a fresh copy of this directory for each command. Supply a licensed
`vasp_std` and the Al PAW-PBE `POTCAR` locally. Load the VASP runtime and
activate a Python environment with this CANVAS checkout installed.

~~~sh
ulimit -s unlimited
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
canvas --run task.json --result-file result.json --result-data full
~~~

Replace `task.json` with one of the curve inputs below in a separate copy.
Each calculation owns its checkpoint and VASP journal.

| Input | Loading and observable |
|---|---|
| `task.json` | Six symmetric strain patterns, engineering amplitudes ±0.005. Fit the full stiffness from Cauchy stresses with fixed fractional coordinates. |
| `x.json` | Stretch along x at fixed transverse lengths. Record the axial stress at 0, 0.5, 1 and 1.5 percent strain. |
| `shear_xy.json` | Simple shear with displacement along x proportional to y. Record the xy stress on the same grid. |

The 4.04 Å cell has initial stress. Keep the intercept when fitting slopes.
The central difference near zero and a fit over positive strains can differ.
Simple shear uses one off-diagonal deformation gradient component. The
symmetric shear probes use half the engineering strain in each of two
off-diagonal components. The paths coincide only to first order in strain
up to a rotation.

See the independent VASP comparisons (local archive `benchmark/vasp/README.md`)
for the two-rank protocol. These short paths test the interfaces. Converge
the metallic mesh, smearing, cutoff, reference cell and strain window
before interpreting material properties. Failure lies outside this test.
