# CANVAS JSON requests

Use `canvas --template NAME --output task.json` for the current template.
Use the actual request version and discriminator. Special analysis, workflow,
active-learning and replot requests have their own version fields.

For a 15 Å cubic Ar pair separated by 3.75 Å in `initial.POSCAR`, save
`task.json` beside the structure:

```json
{
  "schema_version": "1.0",
  "system": {"task_type": "single_point", "input_structure": "initial.POSCAR"},
  "potential": {
    "potential_type": "lj", "lj_epsilon": 0.01032,
    "lj_sigma": 3.405, "lj_cutoff": 5.5
  },
  "execution": {"cpu_threads": 1},
  "single_point": {}
}
```

```sh
canvas --run task.json --validate-only
canvas --run task.json --result-file result.json --result-data full
```

Use native JSON numbers, arrays, objects, booleans and null where the schema
permits them. Do not duplicate aliases or supply contradictory common and
task-specific values. Paths resolve from the request directory. Preserve
explicit user settings and omit unneeded defaults. The same request object
can be supplied to CANVAS MCP.

Read the result receipt's `status`, `data`, `artifacts`, array metadata and
units. Full small calculation results may contain inline array values;
otherwise read the referenced NPZ beside the receipt. The Ar example gives
about −0.00797598931031 eV. For supported checkpointed requests, use
`canvas --run task.json --resume` with the original inputs and artifacts.

Preflight checks input configuration and availability; a successful run also
requires suitable models, stability and convergence. For large runs estimate
the computational budget before execution. Workflows use registered embedded
nodes and explicit artifact dependencies.

## Grand-canonical sampling

Use `canvas --run task.json` with `mc.mc_mode` set to `gcmc`.
See the GCMC examples (CANVAS repository: `examples/gcmc_Ar/README.md`).
Use one of `activity_a3_inv` and `reservoir_mu_ev`. Keep SGCMC settings separate.
For a pressure scan (CANVAS repository: `examples/gcmc_Ar/pressure/task.json`), use
`pressures` instead of either reservoir map. Supply `guest_species` or
`feed_mole_fractions`. See Pd–H (CANVAS repository: `examples/gcmc_PdH/README.md`)
for the standard-state convention.
