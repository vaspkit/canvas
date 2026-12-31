# Al equation of state

Work in a fresh copy of this directory. Supply a licensed `vasp_std` and a
PAW-PBE `POTCAR` for Al in this directory. Source your installation's
runtime environment first. On the tested WSL2 host, use `ulimit -s unlimited`
in the job shell. These small inputs test interfaces and require independent
convergence studies for research.

## Execution

Choose one command per fresh directory. Validation checks inputs without
starting VASP. After interruption, retain all job files and use
`canvas --run task.json --resume`.

~~~sh
canvas --run task.json --validate-only
~~~

- INI uses `canvas task.in`.
- JSON uses `canvas --run task.json --result-data full --result-file result.json`.
- Python uses `python run.py`.
- Direct CLI uses the following explicit settings.

~~~sh
canvas --task eos --input-structure initial.POSCAR --system.output-prefix run \
  --potential-type vasp --vasp-binary vasp_std --incar-file INCAR \
  --kpoints-file KPOINTS --potcar-file POTCAR --vasp-timeout-seconds 1800 \
  --cpu-threads 1 --num-workers 1 --inference-batch 1 --eos-model bm3 \
  --strain-range 0.08 --num-points 7 --relax-atoms false \
  --pressure-eval-gpa '[0.0,2.0]' \
  --result-file result.json --result-data full
~~~

For MCP, place the actual executable and POTCAR inside the authorized workspace.
Run `python ../../benchmark/vasp/mcp_call.py` from the example directory.
The client starts a local server allowing only `eos` and the given executable,
validates the request, executes it and reads the receipt. See the
[MCP guide](../../src/mcp/README.md) for sandbox prerequisites.

## Checks

Use all seven volumes for the clamped-ion BM3 fit. The reference gives V0 = 16.51 cubic angstrom per atom and B0 = 81.35 GPa. Set execution.num_workers to 2 to schedule independent volumes concurrently.

The 8 × 8 × 8 grid is a regression fixture. Its fitted curvature is
sensitive to k-point sampling even though the energy residual is small.
See the Al sampling checks (local archive `benchmark/vasp/sampling.md`)
before using its bulk modulus.

The static journal is `run.vasp.d`. Energies are cell free energies in eV,
forces are in eV/angstrom and tensile stresses are in eV/angstrom cubed.
See the verification notes (local archive `benchmark/vasp/README.md`).
