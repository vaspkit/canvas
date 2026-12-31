# Fixed and variable Si relaxation

Work in a fresh copy of this directory. Supply a licensed `vasp_std` and a
PAW-PBE `POTCAR` for Si in this directory. Source your installation's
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
canvas --task relax --input-structure initial.POSCAR --system.output-prefix run \
  --potential-type vasp --vasp-binary vasp_std --incar-file INCAR \
  --kpoints-file KPOINTS --potcar-file POTCAR --vasp-timeout-seconds 1800 \
  --cpu-threads 1 --num-workers 1 --inference-batch 1 --relax-mode positions \
  --optimizer-type lbfgs --force-tol 0.01 --stress-tol 0.1 --relax-steps 40 \
  --result-file result.json --result-data full
~~~

For MCP, place the actual executable and POTCAR inside the authorized workspace.
Run `python ../../benchmark/vasp/mcp_call.py` from the example directory.
The client starts a local server allowing only `relax` and the given executable,
validates the request, executes it and reads the receipt. See the
[MCP guide](../../src/mcp/README.md) for sandbox prerequisites.

## Checks

The fixed-cell run uses a displaced pair. For the sheared variable-cell example use `canvas --run cell.json`. The test limits are 0.01 eV/angstrom and, for variable cells, 0.10 GPa. VASP runs only static calculations. CANVAS updates the coordinates and lattice.

The native VASP comparison (local archive `benchmark/vasp/results/si_relax/README.md`)
uses the same starting structures. Fixed-cell runs check forces only.
A nonzero pressure is allowed when the cell cannot change.

The static journal is `run.vasp.d`. Energies are cell free energies in eV,
forces are in eV/angstrom and tensile stresses are in eV/angstrom cubed.
See the verification notes (local archive `benchmark/vasp/README.md`).
