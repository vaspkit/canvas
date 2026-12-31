# Small MACE training run with analytic H₂ labels

## Use case

Learn a declared harmonic dimer potential from a small set of separated training, validation and held-out bond lengths.

## Method and parameters

Labels use E = (r − 1.2 Å)² in eV with a coefficient of 1 eV/Å². Forces are the negative gradients. Train a one-interaction MACE model with four channels, batch size four and 12 epochs on CPU. The files contain 20 train, six validation and six test frames.

## Reproduce

Install the CANVAS MACE CPU backend. This deck trains a new float64 MACE checkpoint. The three labeled ExtXYZ files are retained here.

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
python benchmark/verify_six_examples.py NEW_RUN train_H2 --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN train_H2
```

## Independent check

Load the deployed eager model in the ASE MACE calculator and predict the six held-out configurations. The thresholds are 35 meV/atom energy RMSE and 0.25 eV/Å axial force RMSE.

## Application scope

The labels define a teaching potential. The fit is applicable only to the tested bond-length interval, with no claim about real H₂ dissociation or extrapolation.

## Retained results

Python, `task.in` and JSON matched 22 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Energy rmse per atom measured 0.0006622837 eV/atom. The maximum difference was 0.000662284 eV/atom against a 0.035 eV/atom tolerance.
- Axial force rmse measured 0.0076856584 eV/Å. The maximum difference was 0.00768566 eV/Å against a 0.25 eV/Å tolerance.

- Execution receipt (local archive `benchmark/example_outputs/train_H2/small_mace_20261124_r2/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/train_H2/small_mace_20261124_r2/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/train_H2/small_mace_20261124_r2/publication/held_out_energy.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
