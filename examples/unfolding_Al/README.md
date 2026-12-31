# Pristine fcc Al phonon unfolding

## Use case

Recover the one-atom primitive dispersion from a pristine 2×1×1 fcc repeat while checking the three-mode spectral trace.

## Method and parameters

Use a separate 2×2×2 cell to sample periodic force constants with 0.004 Å central displacements. Diagonalize the folded dynamical matrices and project onto primitive Bloch sectors. Weights measure primitive-cell mode content. The deck supplies the fcc Γ–X–W–K–Γ–L path in the fractional reciprocal coordinates of the input primitive cell.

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
python benchmark/verify_six_examples.py NEW_RUN unfolding_Al --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN unfolding_Al
```

## Independent check

Map the archived compact IFCs into Phonopy atom order. Compare the complete weighted spectrum with the three Phonopy branches at the same primitive q points, with a 0.002 THz window and a 3-mode trace tolerance of 10⁻⁹.

## Application scope

The pristine check isolates mapping, diagonalization and projection. Defect spectra, vibrational DOS convergence and absolute frequency accuracy require separate checks.

## Retained results

Python, `task.in` and JSON matched 26 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Fcc special-point coordinates passed. Maximum difference 0 reciprocal fraction.
- Spectral trace measured 3 to 3 modes. The maximum difference was 3.55271e-15 modes against a 1e-09 modes tolerance.
- Sorted primitive bands from projected frequencies passed. Maximum difference 1.04715e-07 THz.
- Weighted residual to phonopy bands measured 1.017369e-08 to 7.821198e-08 THz. The maximum difference was 7.8212e-08 THz against a 0.002 THz tolerance.

- Execution receipt (local archive `benchmark/example_outputs/unfolding_Al/small_mace_20261124_r2/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/unfolding_Al/small_mace_20261124_r2/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/unfolding_Al/small_mace_20261124_r2/publication/unfolded_dispersion.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
