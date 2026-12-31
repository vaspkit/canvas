# Γ-point auxiliary SCHA modes of silicon

## Use case

Use the two-atom primitive cell at 100 K to follow the trial and updated optical triplet in a small stochastic smoke calculation.

## Method and parameters

Start with 0.004 Å central force displacements. Hold the structure fixed and use ten samples, seed 42 and one iteration. Record the convergence flag separately from the auxiliary spectrum.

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
python benchmark/verify_six_examples.py NEW_RUN sscha_Si --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN sscha_Si
```

## Independent check

Recompute the trial optical modes from an ASE finite-difference Hessian and independently diagonalize the archived mass-weighted auxiliary Hessian. Compare each optical mode within 0.015 THz.

## Application scope

One primitive cell only samples Γ. The tiny ensemble and iteration cap are for verification. Quantitative finite-temperature shifts require supercell and ensemble convergence. The auxiliary frequencies describe the trial Hamiltonian.

## Retained results

Python, `task.in` and JSON matched 39 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Trial optical modes measured 15.54969, 15.54969, 15.54969 THz. The maximum difference was 6.04891e-08 THz against a 0.015 THz tolerance.
- Auxiliary modes from archived mass-weighted hessian measured 15.52629, 15.5496, 15.56009 THz. The maximum difference was 6.05296e-08 THz against a 0.015 THz tolerance.

- Execution receipt (local archive `benchmark/example_outputs/sscha_Si/small_mace_20261124_r2/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/sscha_Si/small_mace_20261124_r2/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/sscha_Si/small_mace_20261124_r2/publication/optical_modes.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.

SCHA convergence flag was `false` after the one-iteration budget.
