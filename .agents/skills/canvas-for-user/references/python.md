# CANVAS Python

Check the selected interpreter and installed package with
`python -c 'import canvas; print(canvas.__file__)'`.

For a 15 Å cubic Ar pair separated by 3.75 Å in `initial.POSCAR`, run:

```python
from canvas.cli import run_task

settings = {
    "system": {"input_structure": "initial.POSCAR"},
    "potential": {
        "potential_type": "lj",
        "lj_epsilon": 0.01032,
        "lj_sigma": 3.405,
        "lj_cutoff": 5.5,
    },
    "execution": {"cpu_threads": 1},
}
checked = run_task("single_point", base_dir=".", validate_only=True, **settings)
assert checked["status"] == "validated"
result = run_task(
    "single_point", base_dir=".", result_file="result.json",
    result_data="full", **settings,
)
assert result["status"] == "succeeded"
print(result["data"]["tasks"][0]["scalars"]["energy"])
```

The output energy is about −0.00797598931031 eV. The operation name selects
the task, so do not also pass `system.task_type`. Pass native Python values
compatible with the JSON contract (lists, dictionaries, booleans, numbers,
strings and allowed None). Resolve files with `base_dir`. Use
`result_data="summary"` for large results and read referenced NPZ files when
needed. For supported tasks use `resume=True` with the same settings and
checkpoint, separately from validation.

For direct scientific-object work, inspect the installed module and its
public engine, result or CalculateController signatures. Preserve their
units, array shapes, atom mappings and constraints; use existing scientific
methods rather than reimplementing formulas. Report failures and validation
status separately from physical convergence.

## Grand-canonical sampling

Use the example run.py with `run_task` or import `GCMCEngine` from `canvas.mc`.
See the GCMC examples (CANVAS repository: `examples/gcmc_Ar/README.md`).
Use one of `activity_a3_inv` and `reservoir_mu_ev`. Keep SGCMC settings separate.
For a pressure scan (CANVAS repository: `examples/gcmc_Ar/pressure/task.json`), use
`pressures` instead of either reservoir map. Supply `guest_species` or
`feed_mole_fractions`. See Pd–H (CANVAS repository: `examples/gcmc_PdH/README.md`)
for the standard-state convention.
