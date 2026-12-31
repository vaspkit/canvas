# CANVAS CLI

Inspect `canvas --task NAME --help` before composing direct flags.
Relative paths are based on the launch directory.

For a minimal interface check, use a 15 Å cubic Ar pair separated by 3.75 Å,
saved as `initial.POSCAR`. From its directory:

```sh
canvas --task single_point --input-structure initial.POSCAR \
  --potential-type lj --lj-epsilon 0.01032 --lj-sigma 3.405 \
  --lj-cutoff 5.5 --cpu-threads 1 --validate-only
canvas --task single_point --input-structure initial.POSCAR \
  --potential-type lj --lj-epsilon 0.01032 --lj-sigma 3.405 \
  --lj-cutoff 5.5 --cpu-threads 1 --result-file result.json --result-data full
```

For this shifted LJ example the energy is approximately
−0.00797598931031 eV. It exercises the interface; choose material-specific
potentials and physical settings from the actual research request.

- Qualify repeated names with `--section.parameter`. Use native boolean
  literals and quote JSON arrays/objects, e.g. `--supercell-matrix '[2,2,2]'`.
  Relative paths for direct flags are based on the current directory.
- Generate an INI or JSON starting point using `canvas --template NAME
  --format ini --output task.in` or `canvas --template NAME --output task.json`.
  Run a saved request using `canvas --run task.json --validate-only` followed
  by `canvas --run task.json --result-file result.json`.
- For saved trajectories discover `md.msd` or another `md.*` operation. Supply
  `--trajectories '["run.extxyz"]'` and actual frame spacing in fs.
- Replot an existing supported data archive using `canvas --plot-only
  --plot-data DATAFILE`; use `--plot-config-file plot.in` when requested.
- Resume a supported interrupted calculation using its original request and
  `--resume`. Keep the original checkpoint and output directory. Validation
  and resume are separate modes.
- Check exit status, receipt status, data, units and artifact paths. Result
  arrays may be in the adjacent NPZ sidecar. Fix missing inputs, unknown
  parameters or model incompatibilities before retrying. Preserve convergence
  and sampling warnings.

## Grand-canonical sampling

Use `canvas --task mc` with `--mc.mc-mode gcmc` and the remaining scoped flags.
See the GCMC examples (CANVAS repository: `examples/gcmc_Ar/README.md`).
Use one of `activity_a3_inv` and `reservoir_mu_ev`. Keep SGCMC settings separate.
For a pressure scan (CANVAS repository: `examples/gcmc_Ar/pressure/task.json`), use
`pressures` instead of either reservoir map. Supply `guest_species` or
`feed_mole_fractions`. See Pd–H (CANVAS repository: `examples/gcmc_PdH/README.md`)
for the standard-state convention.
