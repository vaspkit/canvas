# Small FCC Al benchmark with the Mendelev EAM potential

Use this Python and LAMMPS benchmark to check zero-temperature elastic constants
and compare short, two-phase NPH trajectories. This is a solver comparison.
The standard CANVAS velocity-bracket task has different semantics. Its CLI,
task.in and JSON routes are outside this pilot. No class or task defaults change.

## Requirements

Use a checkout-backed CANVAS Python environment with SciPy, NumPy and
Matplotlib. The archived run used one thread per solver and the LAMMPS
22 Jul 2025 Update 2 executable with MANYBODY, orientorder/atom and coord/atom.
Set LM to the executable and POT to the LAMMPS Al_mm.eam.fs file. Use paths
without spaces for the LAMMPS variables. The archived potential SHA-256 is
`6c9b9351a06ee7986ac54266485f5bc759c1f82f1fba5cfc860ad97caba163b5`.
Its data tokens match the [NIST Al1.eam.fs table](https://www.ctcms.nist.gov/potentials/Download/2008--Mendelev-M-I-Kramer-M-J-Becker-C-A-Asta-M--Al/1/Al1.eam.fs)
after excluding the three comment lines. Use the same model for both engines.

Run these commands from the repository root. Use a new directory to keep
all archived states. Include the LAMMPS MPI runtime in your library path.

```bash
set -eu
export LM=/absolute/path/to/lmp
export POT=/absolute/path/to/Al_mm.eam.fs
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
case_dir="$PWD/examples/coexistence_Al/eam_pilot"
out="$PWD/benchmark/coexistence/eam-al-repeat"
python -c 'import canvas; print(canvas.__file__)'
"$LM" -h | head
mkdir "$out"
cd "$out"
mkdir mechanics fine
(cd mechanics && python "$case_dir/elastic.py" > elastic.log)
(cd fine && python "$case_dir/refine.py" > fine.log &&
 python "$case_dir/check_soec.py" > verify.log && python "$case_dir/stress.py")
date +%s > start.unix
"$LM" -var pot "$POT" -in "$case_dir/prepare.in" -log none > prepare.log
python "$case_dir/paired.py" > pair.log
python "$case_dir/analyze.py" > analysis.log
python "$case_dir/figures.py"
```

Run just the last two commands in a copy of the completed benchmark for
offline postprocessing. No further MD is required. The thermal analysis
recomputes pressures from saved CANVAS frames. It expects a complete
LAMMPS dump and at least eight 0.1 ps samples in each engine. A slower
machine may exhaust the MD budget before these samples are available.

## Mechanics

The four-atom conventional cubic cell is equilibrated at zero static pressure.
CANVAS uses a stress-strain fit. A separate 256-atom LAMMPS box gives energy
curvatures for uniaxial strain, isotropic linear strain and simple shear.
Dividing by volume gives C11, 9B and C44 respectively. A second LAMMPS check
uses central differences of the negative pressure tensor. Read
`fine/verified.json`, `fine/stress.json` and `strain_convergence.pdf`.
Check the small-strain limit because this tabulation shows a substantial
dependence on the chosen interval. Tiny differences of energies can lose
precision. The check at maximum strain 0.00002 allows 0.1 GPa for energy
curvature and 0.01 GPa for stress and the published EAM values. Confirm
positive cubic elastic stability eigenvalues. The comparison is for bulk
FCC Al at 0 K. It does not determine finite-temperature elastic constants.

## Two-phase temperature

A 4 × 4 × 16 FCC box contains 1024 atoms and two periodic (001) interfaces.
The preparation uses 5 ps at 930 K, 3 ps selective heating to 2300 K with
a fixed substrate, 1.5 ps mobile-region cooling and 5 ps normal-pressure
settling. Both engines then start from the same atomic positions, velocities
and cell. The 2 fs NPH integrators use 0 GPa along z, a fixed basal area
and an 800 fs pressure damping time. In production, 930 K sets the barostat
mass. There is no thermostat. Heat absorbed or released at a moving
interface can change the temperature. The two engines have separate step
limits of 20000 and a common wall deadline. Different machines can give
different durations. For a controlled repeat compare a common prefix.

Inspect `single.json` before judging dynamics. Gate energy, force and
stress differences at 1e-9 eV/atom, 1e-8 eV/Å and 1e-9 eV/Å³, respectively.
Inspect `thermal.json`, `temperature.pdf` and `solid_fraction.pdf`.
Light traces are instantaneous temperatures, symbols show consecutive
complete 1 ps averages. The summary uses 0.1 ps samples in the final half
of each run. The four block averages show sensitivity to time. The blocks
are not independent physical preparations. Solid fractions come from
normalized q6 correlations above 0.7 for at least seven neighbors inside
3.6 Å. The analysis compares sorted atom IDs, initial coordinates, velocities
and local order. Inspect the 48-bin profiles for two separate interfaces.

A single short trajectory prepared near the reference temperature can retain
memory of the preparation. Check lateral stress, temperature drift, loss of a
phase and size dependence before using any temperature as a melting estimate.
The same-start pair counts as one preparation. No NPH estimate enters
the production velocity-bracket fit.

See the recorded comparison (local archive `benchmark/coexistence/eam-al-pilot-20261212/report.md`),
[NIST calculations for the Mendelev model](https://www.ctcms.nist.gov/potentials/entry/2008--Mendelev-M-I-Kramer-M-J-Becker-C-A-Asta-M--Al/2008--Mendelev-M-I--Al--LAMMPS--ipr1.html)
and [experimental fusion temperature](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7429905&Mask=586).
