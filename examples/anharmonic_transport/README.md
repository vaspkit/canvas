# Force-constant symmetry and transport examples

For a quick run use the [Ar cell](Ar/POSCAR) and [INI file](Ar/INPUT.in).
For numerical checks see the paired values (local archive `benchmark/transport_20261212/README.md`).
The [harmonic](../../src/phonon/README.md) and
[anharmonic](../../src/anharmonic/README.md) guides define the units,
approximations, defaults and equations.

## Run the Ar examples

Activate the Python environment containing this checkout of CANVAS. Verify
`python -c "import canvas; print(canvas.__file__)"` and `command -v canvas`.
Run from this directory, using separate folders for calculations that write
the same file names. The built-in Lennard-Jones potential needs no model file.

```sh
out=$(mktemp -d)
cp -R Ar "$out/ini"
cp -R Ar "$out/json"
cp -R Ar "$out/fit"
(cd "$out/ini" && canvas --run INPUT.in)
(cd "$out/json" && canvas --run task.json)
(cd "$out/fit" && canvas --run TDEP.in)
```

The first two calculations use the same fixed fcc Ar cell, a 3×3×3
supercell and a 3×3×3 q mesh. This is a small numerical test. A 300 K
transport calculation at this fixed volume does not represent ambient
crystalline Ar. The [TDEP example](Ar/TDEP.in) fits ten stochastic
configurations at 8 K with seed 18, then applies symmetry and ASR.
Increase sampling and test convergence for material results.

To run the [JSON settings](Ar/task.json) from Python in a fresh copy of Ar,

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.potentials.lennard_jones import LennardJonesPotential

request = json.loads(Path("task.json").read_text())
result = AnharmonicEngine(
    Structure.from_poscar("POSCAR"),
    LennardJonesPotential(cutoff=request["potential"]["lj_cutoff"]),
    request["anharmonic"],
    auto_plot=request["plot"]["auto_plot"],
).run()
print(result.symmetry_statistics)
print(result.kappa_tensors[0])  # W/(m K) at 300 K
```

Look for 6 → 2 IFC2 force evaluations, 954 → 54 IFC3 evaluations,
one equilibrium evaluation and eight extra covariance checks. The
report (local archive `benchmark/transport_20261212/final/routes/ar/python/sample_report.txt`)
shows the measured counts. The conductivity file contains all nine
Cartesian components. Set `auto_plot=.TRUE.` under `[PLOT]` to
export each property to a separate PDF with the default plot settings.

### Choose the physics

Edit the corresponding section in a **copy** of the example. The following
settings enable a three-dimensional tetrahedron calculation with a specified
isotope mass variance and iterative Boltzmann transport.

```ini
[ANHARMONIC]
integration_method = tetrahedron
isotope_scattering = .TRUE.
mass_variances = [0.00017]
bte_solver = iterative
bte_tolerance = 1.0e-10
bte_max_iterations = 300
```

Omit `mass_variances` for natural abundances. For a plane or wire select
`integration_method=gaussian` and set every nonperiodic mesh division
to one. Use a Gamma-centered grid for iterative transport. Check the
reported residual per drive and compare with RTA.

The following changes produce an unreduced, unprojected FD control.
Keep the same geometry, stencil step, graph, grid and energy broadening.

```ini
[ANHARMONIC]
displacement_symmetry = .FALSE.
symmetry_check = .FALSE.
qpoint_symmetry = .FALSE.
triplet_symmetry = .FALSE.
asr_mode = none
s3_symmetrize = .FALSE.
```

For a pure reduction comparison keep `asr_mode` and `s3_symmetrize`
fixed across runs. TDEP uses a different switch, `tdep_symmetrize`
in `[PHONON]`. These three projections are independent of force savings.

## Reproduce the cross-checks

The verification scripts require the CANVAS checkout, NumPy, SciPy,
spglib, ASE, h5py, periodictable, Phonopy and phono3py 4.14.0, and a
LAMMPS Python distribution providing `share/lammps/potentials/Si.sw`.
The scripts import [the Si adapter](../anharmonic_si/si.py) and
[the interface runner](../regression/interfaces.py). The `canvas` executable
must sit beside the selected Python executable. See the
recorded versions (local archive `benchmark/transport_20261212/environment.txt`).
The first ten lines there identify the software, followed by pre-change
source hashes. Use a fresh output directory and run without `python -O`.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 MPLBACKEND=Agg
out=$(mktemp -d)
python real_space.py "$out/ifcs"
python projections.py "$out"
python compare.py "$out" gaussian
python compare.py "$out" iterative --iterative --quick
python compare.py "$out" combined Si Ar Mg ZnO distorted --iterative --isotopes --tetra --quick
python compare.py "$out" natural Si Ar graphene MoS2 --natural --iterative --quick
python compare.py "$out" q5 Si Ar --mesh 5 --quick
python compare.py "$out" tetra Si Ar Mg distorted --tetra --quick
python compare.py "$out" iso Si Ar Mg graphene --isotopes --quick
python compare.py "$out" two_sided Si Ar Mg ZnO distorted --tetra --isotopes --quick
python routes.py "$out" "$out/routes"
python report.py "$out"
```

- [real_space.py](real_space.py) computes full and reduced IFC2/IFC3,
  matches supercell species and positions, and performs independent
  Phonopy and phono3py displacements. The Si calculation uses LAMMPS
  Stillinger-Weber forces. Ar uses LJ. The remaining five structures use
  a fixed-neighbor analytic force law designed to exercise their symmetry.
- [projections.py](projections.py) perturbs IFC2 and IFC3 separately,
  checks harmonic ASR against Phonopy and compares four cubic ASR/S₃
  combinations with phono3py. It also compares compact TDEP symmetry
  with a Phonopy average of the same full fitted Hessian.
- [compare.py](compare.py) aligns reciprocal addresses and compares
  all active branches and tensor components. `--quick` keeps the full
  ordered control, both reductions and the full-grid external solve.
  The Gaussian run also isolates each reduction and tests both native
  finite-displacement workflows. `--isotopes` uses the same prescribed
  variance on each atom. `--natural` exports CANVAS variances to the
  reference and records the independent database values.
- [routes.py](routes.py) runs a real CLI and a local stdio MCP process in
  addition to file inputs and Python import. It writes each command and
  MCP request to `command.json`. For a short run after extracting Si,
  use `python routes.py "$out" "$out/si-only" si`. See the actual
  CLI command (local archive `benchmark/transport_20261212/final/routes/si/cli/command.json`)
  and MCP request (local archive `benchmark/transport_20261212/final/routes/si/mcp/command.json`).
  Adapt the executable and working directory to the local environment.
  The raw Ar control repeats 961 calls per entry point and takes longer.
- [report.py](report.py) reads saved arrays and interface files, checks
  tolerances and writes CSV tables. [performance.py](performance.py) is
  optional. Run `python performance.py "$out"` to time the full and reduced
  5³ and 7³ meshes after constructing separate engines. Time the cold and
  repeated runs separately. The 7³ controls can take several minutes.
