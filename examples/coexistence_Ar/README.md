# FCC Ar-like Lennard-Jones solid-liquid coexistence

Run either `canvas task.in` or `canvas --run task.json` in this directory. The inputs use
a common 640-atom, three-dimensionally periodic FCC (100) slab and the shifted
LJ potential with a 2.5-sigma cutoff. The protocol is a short cross-check with
LAMMPS. It can return an unresolved melting bracket when the replica signs
cannot be distinguished from zero or an interface disappears during the fit.

Each face is measured relative to its own solid-side lattice motion. The default
velocity margin is the larger of 1 m/s (`steady_velocity_tolerance_m_s`) and
25% of its absolute full-window speed (`steady_velocity_relative_tolerance`).
Set these before the run. All per-face full/half-window slope differences
must have uncertainty intervals inside the margin to establish steady motion.
An interval wholly beyond the margin identifies a transient. An overlap or
incomplete window gives `insufficient_data`. Check `stationarity_reason` and
`used_for_melting` in `coexistence.json`, and the individual slope contrasts
in each replica's `.interfaces.json`.

The 70 K and 79 K benchmark records the tracking coverage and uncertainty
that limited the paired velocity comparison, alongside independent controls.
LJ stationarity and LAMMPS comparison (local archive `benchmark/coexistence/stationarity-ci-20261212/report.md`)

The [matched 70 K and 79 K pilot](window_thickness/README.md) tests a longer
observation window and a thicker solid slab against the same initial states in LAMMPS.

Run `canvas --run task.json --resume` to continue in the original result directory.
Analysis and production temperatures are in kelvin, time windows in ps, target
normal pressures in GPa, and velocities in m/s. Global MD supports the same
normal-pressure constraint through `cell_mode = normal` with `npt_mtk` or
`nph_pr`.
