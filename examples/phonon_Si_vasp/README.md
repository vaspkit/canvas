# Si finite-displacement phonons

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
canvas --task phonon --input-structure initial.POSCAR --system.output-prefix run \
  --potential-type vasp --vasp-binary vasp_std --incar-file INCAR \
  --kpoints-file KPOINTS --potcar-file POTCAR --vasp-timeout-seconds 1800 \
  --cpu-threads 1 --num-workers 1 --inference-batch 1 \
  --supercell-matrix '[2,2,2]' --finite-disp 0.01 --asr-type simple \
  --qpoint-mesh '[6,6,6]' --smearing-method tetrahedron --auto-relax false \
  --hermitian-tol 0.05 --qpath-spacing 0.12 --calculate-velocity false \
  --result-file result.json --result-data full
~~~

For MCP, place the actual executable and POTCAR inside the authorized workspace.
Run `python ../../benchmark/vasp/mcp_call.py` from the example directory.
The client starts a local server allowing only `phonon` and the given executable,
validates the request, executes it and reads the receipt. See the
[MCP guide](../../src/mcp/README.md) for sandbox prerequisites.

## Checks

The 2 x 2 x 2 cell has 16 atoms. The original run used twelve force evaluations. Inspect checkpoint.json for the raw IFCs and run_phonon_band.dat for the ASR-corrected dispersion. The reference optical frequency at Gamma is about 15.66 THz.

The coarse supercell k mesh affects the optical frequency. See the
Si Gamma probe (local archive `benchmark/vasp/sampling.md`)
for separate checks of displacement amplitude, cell size and electronic
sampling. A Gamma check alone cannot certify finite-q dispersion.

The static journal is `run.vasp.d`. Energies are cell free energies in eV,
forces are in eV/angstrom and tensile stresses are in eV/angstrom cubed.
See the verification notes (local archive `benchmark/vasp/README.md`).
