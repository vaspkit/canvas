# CPU potential check

Copy POSCAR and task.in into an empty directory and run
`canvas --run task.in`. Inspect out/validation_report.txt and
out/nve_energy_drift.pdf. The Ar pair is an integration check.
The three volumes demonstrate sampling only. See the
[validation guide](../../src/validation/README.md) for labeled data,
committees, stiffness and Gamma phonons.

Try the [periodic pair check](assess/README.md) for raw force derivatives,
repeat-cell invariance and equivalent Python, CLI, INI, JSON and MCP inputs.

The [signed GSFE check](assess/gsfe/README.md) compares an analytic pair
with fixed displacements. The [uncertainty example](bands/README.md)
uses three synthetic members. The [material catalogue](benchmark/README.md)
replays 38 previously recorded measurements without rerunning the solvers.
