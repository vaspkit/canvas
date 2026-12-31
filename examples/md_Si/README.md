# Two-step NVE check on diamond Si

This case tests whether a static calculation and the first MD frame give
the same forces and whether both engines preserve prescribed velocities.
The primitive cell has two sites, a conventional lattice parameter of
5.43 Å and three periodic axes. Site 1 is displaced by 0.01 Å along x.
[The ExtXYZ file](initial.extxyz) sets the first velocity to
(42, −15, 23) m/s and the second to its negative. The supplied velocities
take precedence over thermal initialization.

## Run

Place `mace-mh-1.model` in `models/` at the repository root. The reference
uses SHA-256 `a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47`,
the `omat_pbe` head and CPU float64. Check the file before comparing
numbers. A different head or model defines a different test.

~~~sh
python run.py --check
python run.py --output-dir ../../benchmark/example_outputs/md_Si/first
~~~

Run the second line from this folder with a new destination. The shared
checkout adapter reads [task.json](task.json) and checks [task.in](task.in).
For installed packages use the [request guide](../entry_points/README.md).
Select `md_Si/static` for [static.json](static.json) or [static.in](static.in)
and `md_Si` for MD. Each route needs a fresh working directory.

## Checks

Velocity Verlet advances two 0.5 fs steps at fixed cell. Inspect the energy,
forces, velocity units, cell and the three frames at 0, 0.5 and 1 fs. The
reference potential energy is −10.8457497854341 eV at step zero and
−10.8456334836171 eV at step two. The initial x force on site 1 is
−0.1389110066763 eV/Å. Do not use the drift of potential energy by itself as an
energy conservation test. Include kinetic energy.

| Observation | Installed Python | Installed C++ |
| --- | --- | --- |
| Single point | API, direct flags, INI, JSON, MCP passed | Same five routes passed |
| NVE | Same five routes passed | Same five routes passed |

The comparison (external reference `../canvas++/runs/global-parity/r6/checks/framework/replay02/comparison.json`)
retains the full records. The largest velocity difference was
2.168e-13 m/s or less. The scenario table (external reference `../canvas++/runs/global-parity/r6/TEST_MATRIX.tsv`)
lists the separate half-kick checks under `r6.MD-02`. The two interfaces share
model weights. These steps cannot determine an experimental temperature,
transport coefficient or long-time stability.
