# Matched Al two-phase NPH preparations at three temperatures

## Question and scope

Does a single 1024-atom EAM Al slab prepared at 880, 930 and 980 K approach
one coexistence temperature when the thermostat is removed? Compare CANVAS
and LAMMPS starting from exactly the same microstate at each temperature.
The branches share the same parent slab. They probe sensitivity to preparation
energy and do not provide independent replicas for a confidence interval.

This small benchmark uses the Python integrator and the LAMMPS executable.
The CANVAS task.in and JSON interface-velocity workflow is a different
experiment. This pilot does not modify the production classifier or compute
a zero of interface velocity.

## Inputs and procedure

1. Retain the original [EAM pilot](../README.md) archive under
   `benchmark/coexistence/eam-al-pilot-20261212`. The parent is its
   `initial.data`, a periodic 4 × 4 × 16 conventional FCC box with two
   (001) interfaces. The driver verifies the parent and potential hashes.
2. For each preparation, scale velocities, equilibrate for 1500 steps (3 ps)
   at the target temperature and zero normal pressure, then scale the
   kinetic temperature once at release. Use an identical fixed basal area
   for all starts. Keep the NPT stage separate from the NPH statistics.
3. Compare energies, forces and configurational stresses at release. The
   [paired runner](../paired.py) stops on differences above 1e-9 eV/atom,
   1e-8 eV/Å or 1e-9 eV/Å³. It then integrates both branches at 2 fs per
   step, 0 GPa along z and 800 fs pressure damping. The 930 K reference
   determines only the cell mass. No heat bath acts in the production runs.
4. In NPH the system exchanges kinetic and potential energy as the interface
   moves. A colder slab can crystallize, releasing energy. A hotter slab
   can melt, absorbing energy. After the liquid or solid is exhausted,
   its kinetic temperature no longer estimates a two-phase melting point.

## Reproduction

Use the project-backed Python environment and LAMMPS setup described in
the parent README. Use an executable with MANYBODY and the orientational
order computes. Use paths without spaces and an empty output directory.
Run at the repository root.

```bash
set -eu
export LM=/absolute/path/to/lmp
export POT=/absolute/path/to/Al_mm.eam.fs
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
case_dir="$PWD/examples/coexistence_Al/eam_pilot/three_temperatures"
out="$PWD/benchmark/coexistence/eam-al-three-repeat"
python -c 'import canvas; print(canvas.__file__)'
"$LM" -h | head
python "$case_dir/run.py" "$out"
python "$case_dir/analysis_series.py" "$out"
python "$case_dir/plot.py" "$out"
```

The branches run concurrently under a shared 735 s preparation and MD
deadline with a 20000-step cap per integrator. The remaining 165 s of
this pilot's budget are reserved for postprocessing. Machine load affects
trajectory lengths. Rerun just the last two commands on a copy of the
archive to repeat the analysis without adding MD. The pressure check
re-evaluates forces on stored CANVAS frames without advancing them.

## Interpretation

- Read `summary.json` for common durations. The first window uses all six
  traces. The longer window uses the engine with more available samples.
  Each window includes the last-half mean and last two quarter means.
  A smaller temperature range is descriptive. It does not imply equilibrium.
- Inspect `checks.json` in each temperature directory for the initial energy,
  coordinate and velocity alignment, kinetic temperature reconstruction,
  extended-energy range, tail pressure and interface history. Compare
  `canvas_phase.dat` with `lammps_phase.dat` at equal elapsed time.
- Every 0.2 ps, label solid-like atoms using at least seven q6 overlaps
  above 0.7 within 3.6 Å. Use CANVAS's 48-bin periodic two-crossing test
  with level 0.5. A single unresolved frame can be ambiguous. Persistent
  loss together with a solid fraction near one indicates freezing.
  Compare 1024 sorted atom bond counts on the first, middle and last
  LAMMPS frames against CANVAS. The two-crossing flag alone does not
  establish velocity stationarity.
- In the temperature PDF the first point is the release temperature.
  Subsequent points average complete 0.5 ps blocks. The reference line
  is the [NIST estimate for this potential](https://www.ctcms.nist.gov/potentials/entry/2008--Mendelev-M-I-Kramer-M-J-Becker-C-A-Asta-M--Al/2008--Mendelev-M-I--Al--LAMMPS--ipr1.html).
  Each engine uses its own time axis. In the phase PDF the cross marks the
  first unresolved pair. Results and limitations are in the
  archived report (local archive `benchmark/coexistence/eam-al-three-20261212/report.md`).
