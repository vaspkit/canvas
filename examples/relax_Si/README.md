# Fixed-cell relaxation of distorted silicon

## Use case

Restore the diamond basis of a two-atom cell starting from a small displacement of one atom.

## Method and parameters

Fix the cell at the 5.43 Å equivalent conventional lattice constant. Optimize positions by LBFGS with a force tolerance of 0.0001 eV/Å and a 35-step cap. Inspect both the termination reason and maximum force.

## Reproduce

The deck uses MACE-MH-1 in float64 on CPU with `omat_pbe`. It reads the archived checkpoint from `models/mace-mh-1.model`. Use `--model /path/to/checkpoint --head NAME` for an explicit alternative and record the changed model in a new run.

Use this directory as the working directory for the three companion decks.
Outputs go to separate benchmark directories.

```sh
python run.py --validate-only
python run.py --format python
python run.py --format input
python run.py --format json
```

From the project root, retain a separate run with the numerical comparisons:

```sh
python benchmark/verify_six_examples.py NEW_RUN relax_Si --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN relax_Si
```

## Independent check

Run ASE BFGS from the same coordinates with the same checkpoint. Compare final energy within 2 µeV/cell and nearest Si distance within 0.0003 Å. CANVAS must meet its force convergence criterion.

## Application scope

The optimization targets a local position minimum. The fixed lattice parameter is part of the input and is suitable for this solver check.

## Retained results

Python, `task.in` and JSON matched 22 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Minimum energy measured -10.846444 eV/cell. The maximum difference was 1.32268e-11 eV/cell against a 2e-06 eV/cell tolerance.
- Nearest si distance measured 2.3512577 Å. The maximum difference was 5.34657e-07 Å against a 0.0003 Å tolerance.
- Converged passed. Maximum difference 0 boolean.

- Execution receipt (local archive `benchmark/example_outputs/relax_Si/small_mace_20261124/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/relax_Si/small_mace_20261124/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/relax_Si/small_mace_20261124/publication/force_convergence.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
