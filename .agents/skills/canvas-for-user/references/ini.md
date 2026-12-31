# CANVAS INI

Generate the selected operation's input deck using
`canvas --template NAME --format ini --output task.in`.

For a 15 Å cubic Ar pair separated by 3.75 Å in `initial.POSCAR`, the
following minimal calculation deck is sufficient:

```ini
[system]
task_type = single_point
input_structure = initial.POSCAR

[potential]
potential_type = lj
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[execution]
cpu_threads = 1
```

```sh
canvas --run task.in --validate-only
canvas --run task.in --result-file result.json --result-data full
```

Relative paths are resolved against the deck's directory. Use `#` comments,
explicit booleans, numeric values, and schema-compatible list or string
syntax. Preserve historical flat decks and aliases when editing existing
inputs. Prefer canonical names in new decks. Native calculation INI retains
its legacy flat parameter semantics, including the default LJ potential and
historical print/trajectory interval behavior. Supply explicit values where
cross-route reproducibility matters.

Special operations use a generated `[request]` section, for example
`canvas --template md.msd --format ini --output analysis.in`. Edit the
generated request using JSON syntax for compound values and actual trajectory
timing. Plot presets remain separate from simulation settings.

Inspect status, data, artifact paths and units in the result receipt. The
illustrative pair gives approximately −0.00797598931031 eV. For supported
checkpoints, resume with `canvas --run task.in --resume` and the original
inputs. Correct missing structures, model paths or invalid parameters before
restarting; retain failed-run logs and checkpoints.

## Grand-canonical sampling

Use `canvas task.in` with `mc_mode = "gcmc"` in the MC section.
See the GCMC examples (CANVAS repository: `examples/gcmc_Ar/README.md`).
Use one of `activity_a3_inv` and `reservoir_mu_ev`. Keep SGCMC settings separate.
For a pressure scan (CANVAS repository: `examples/gcmc_Ar/pressure/task.json`), use
`pressures` instead of either reservoir map. Supply `guest_species` or
`feed_mole_fractions`. See Pd–H (CANVAS repository: `examples/gcmc_PdH/README.md`)
for the standard-state convention.
