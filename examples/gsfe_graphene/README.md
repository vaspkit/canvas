# Rigid sliding of bilayer graphene

## Use case

Compare stacking registries of two graphene layers at a fixed spacing of 3.35 Å using a four-carbon cell and 2D periodic boundaries.

## Method and parameters

Shift the upper layer over a periodic 3×3 fractional grid. Fix all vertical coordinates and disable registry recentering. Divide each energy difference relative to the input AA registry by the cell area. CANVAS's final grid uses the sampled minimum as its reference. The publication figure uses the AA energy as zero and plots the exact samples in Cartesian Å.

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
python benchmark/verify_six_examples.py NEW_RUN gsfe_graphene --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN gsfe_graphene
```

## Independent check

Rebuild each translated structure independently with ASE and compare signed excess energy densities within 0.015 mJ/m².

## Application scope

The coarse grid verifies the sampled surface. Interpolation, out-of-plane relaxation and dispersion accuracy require separate validation.

## Retained results

Python, `task.in` and JSON matched 16 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Signed sliding energy density relative to aa measured -5.605584 to 0 mJ/m². The maximum difference was 4.34439e-11 mJ/m² against a 0.015 mJ/m² tolerance.
- Sampled minimum reference energy measured -36.764505 eV. The maximum difference was 7.10543e-15 eV against a 2e-06 eV tolerance.

- Execution receipt (local archive `benchmark/example_outputs/gsfe_graphene/small_mace_20261124/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/gsfe_graphene/small_mace_20261124/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/gsfe_graphene/small_mace_20261124/publication/sliding_energy.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
