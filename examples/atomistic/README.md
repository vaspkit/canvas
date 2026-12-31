# Seven small thermodynamics examples

Copy the contents of [bias](bias/) into an empty working directory. With
CANVAS installed run `canvas --run task.in` or `canvas --run task.json`.
The Ar pair in the supplied POSCAR is 3.75 Å apart. Inspect
`sample_atomistic.json` for a bias of 0.00125 eV and an x force of
−0.025 eV/Å on site 1. Site IDs start at one.

| Directory | Task | Main output and required inputs |
|---|---|---|
| [anchor](anchor/) | free_energy | Pinned and released Helmholtz energy in sample_free_energy.json, no structure |
| [ti](ti/) | atomistic | Short pinned Einstein integration on the supplied Ar FCC cell, sample_atomistic.json |
| [bias](bias/) | atomistic | Ar pair energy and force with the harmonic bias |
| [umbrella](umbrella/) | atomistic | Two Ar windows, PMF and overlap in sample_atomistic.json |
| [pressure](pressure/) | atomistic | Copy the LAMMPS Si.sw table next to the Si POSCAR first. Read crossings in sample_atomistic.json |
| [melting](melting/) | free_energy | Constructed constant enthalpy difference, 72.2222 K in sample_free_energy.json |
| [solution](solution/) | phase | Model miscibility gap at 400 K and a single phase at 800 K in sample_phase.json |

Each folder includes matching INI and JSON. Keep runs in separate folders.
No external reference solver is needed to run CANVAS. The short trajectories
exercise the estimators only. Check the [method guide](../../src/atomistic/README.md)
and cross-checks (local archive `benchmark/phase4a_20261213/README.md`) before extending them.
