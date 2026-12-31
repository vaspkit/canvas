# fcc Al nearest-neighbor divacancy

The deck builds a 32-site periodic cell from the Al input. Keep the bundled
Al_zhou.eam.alloy and the supplied 0.0001 eV/Å force tolerance for the
comparison. The table comes from the [LAMMPS Al EAM table](https://github.com/la
mmps/lammps/blob/stable_29Aug2024/potentials/Al_zhou.eam.alloy).

Run from this example directory.

```sh
canvas task.in
```

Read result_defects.json. Formation and binding energies are 1.46611428 and
0.01036503 eV. The same-cell LAMMPS comparison matches both to within 1 μeV.

See the [tutorial](../../manual/tutorials/materials_practice.md) and the
run receipt (local archive `benchmark/documentation/tutorials/extended-real-runs/defect_Al/receipt.json`).

## Checking the vacancy path

For a checkout containing the archived defect benchmark, run from the
repository root

```sh
python -B benchmark/roadmap-20261229/stage-03/agent-b/vacancy_replay.py
python -B benchmark/roadmap-20261229/stage-03/agent-b/vacancy_static.py
```

The first control checks the vacant site against each perfect cell. The
second checks the EAM table digest and recomputes energies and stresses
at the initial and archived relaxed geometries. In the 256-site cell,
4.387039 eV for the fixed configuration, −3.579999 eV from the Al
reservoir and −0.089339 eV from relaxation give 0.717701 eV. The 32-site
result is 0.020539 eV higher. These fixed cubic cells establish neither
shape convergence nor a migration barrier.
