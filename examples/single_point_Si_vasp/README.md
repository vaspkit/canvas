# Si single point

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
canvas --task single_point --input-structure initial.POSCAR --output-prefix run \
  --potential-type vasp --vasp-binary vasp_std --incar-file INCAR \
  --kpoints-file KPOINTS --potcar-file POTCAR --vasp-timeout-seconds 1800 \
  --cpu-threads 1 --num-workers 1 --inference-batch 1 \
  --result-file result.json --result-data full
~~~

For MCP, place the actual executable and POTCAR inside the authorized workspace.
Run `python ../../benchmark/vasp/mcp_call.py` from the example directory.
The client starts a local server allowing only `single_point` and the given executable,
validates the request, executes it and reads the receipt. See the
[MCP guide](../../src/mcp/README.md) for sandbox prerequisites.

## Checks

This two-atom cell is deliberately displaced. The reference free energy is -10.50073575 eV per cell. Compare every force and stress component, including the shear entries.

The 4 × 4 × 4 grid is intended for a fast interface check. For this
geometry the 10, 12 and 14 grids passed the sampling criteria together.
The 12 × 12 × 12 grid offers more force margin. See the
Si mesh and cutoff checks (local archive `benchmark/vasp/sampling.md`).

The static journal is `run.vasp.d`. Energies are cell free energies in eV,
forces are in eV/angstrom and tensile stresses are in eV/angstrom cubed.
See the verification notes (local archive `benchmark/vasp/README.md`).
