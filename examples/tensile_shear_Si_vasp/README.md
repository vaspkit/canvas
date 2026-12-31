# Fixed-vector tensile loading of triclinic Si

This two-atom diamond Si primitive is intentionally prestrained. The first
row lies along [011]. The input is shared with the fixed-angle test.
At 0% and 3%, keep the entire first row prescribed and relax two in-plane
stretches transverse to the load, three shears and all mobile ions.
The loaded length can retain a nonzero axial stress at 0%.

## Run

Use a clean working copy with CANVAS, a licensed Si PAW PBE POTCAR,
VASP and a compatible MPI runtime. On the validation host, activate the
CANVAS environment, then run the following from this directory.

```bash
source /opt/vasp/6.6.1/env.sh
ulimit -s unlimited
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export I_MPI_FABRICS=shm I_MPI_PIN=0 I_MPI_HYDRA_BOOTSTRAP=fork
ln -s /opt/vasp/6.6.1/bin/vasp_std vasp_std
ln -s "$(command -v mpirun)" mpirun
ln -s "$HOME/potcar/POT_GGA_PAW_PBE/Si/POTCAR" POTCAR
canvas --run task.in --result-data full --result-file result.json
```

The command uses two MPI ranks per static calculation. Adjust the paths
for other installations. The pseudopotential is not redistributed.

## Check

Inspect `Si_x_curve.dat` and `Si_x_traj.extxyz`. The first lattice vector
must equal its input value times 1.00 or 1.03. The two other rows can
change length and angle. Columns 6 and 7 are strains along two initially
orthogonal transverse material directions, not fractional coordinate
changes. At 3% expect about 4.22 GPa along the load with these inputs.
See verification (local archive `benchmark/vasp/results/tensile_shear_Si/README.md`)
for the independent root, fallback run and individual stress components.

A setting of `relax_shear = false` in a fresh run restores fixed-angle
loading. That path uses a different stress convention for a skew cell.
Compare the full projected stresses if changing constraints.

## Changing the strain grid or loading direction

The supplied 0% and 3% points ran with `ISYM = 2`. In the extended 1% scan,
VASP stopped at a trial geometry with an IBZKPT symmetry error. To reproduce
that scan, set `ISYM = 0` in a fresh copy of INCAR for both solver paths.
For the cyclic y permutation and direct z loading tests, the verified
alternative uses `ISYM = -1`. Keep the entire comparison on the same
setting and use a fresh directory when changing INCAR. The [validation
report](../../benchmark/vasp/results/tensile_validation/T14.SRTCCcqy/README.md) records the affected steps.
