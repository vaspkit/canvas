# dimer_Ar

The two outside Ar atoms are fixed. The mobile center has one negative
curvature at x = 5 Å. Require |x - 5| < 0.001 Å and a force below 1e-5
eV/Å. Inspect canvas_report.json and canvas_saddles.extxyz. This toy LJ
geometry tests an index-one saddle, not the bulk Ar activation energy.

From a writable copy use one of the equivalent commands below. Use a
separate copy for each route to keep the output files independent.

```sh
python run.py
canvas task.in
canvas --run task.json
```

The repository verifier doc/reaction-dynamics/routes.py also exercises
direct CLI flags and MCP in separate directories.
