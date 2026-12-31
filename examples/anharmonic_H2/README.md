# Axial cubic force constants of H₂

## Use case

Use a two-atom, nonperiodic molecule to inspect the sign and units of the third derivative of energy with respect to Cartesian positions.

## Method and parameters

Both H atoms are at fixed separation 0.74 Å. The third-order engine uses mixed central differences of forces with displacement 0.004 Å, a one-cell geometry, and 1.5 Å pair and triplet cutoffs. The cutoffs keep the entire molecule in the interaction set.

## Reproduce

The deck uses MACE-MH-1 in float64 on CPU with `omol`. It reads the archived checkpoint from `models/mace-mh-1.model`. Use `--model /path/to/checkpoint --head NAME` for an explicit alternative and record the changed model in a new run.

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
python benchmark/verify_six_examples.py NEW_RUN anharmonic_H2 --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN anharmonic_H2
```

## Independent check

Differentiate axial MACE forces obtained through ASE at a finer step of 0.002 Å. Compare the two response atoms for the x,x,x tensor slice within 0.18 eV/Å³.

## Application scope

The model derivative belongs to the given bond length. IFC3 extraction is tested here. Scattering and thermal conductivity are outside this calculation.

## Retained results

Python, `task.in` and JSON matched 29 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Axial ifc3 slice measured 221.7041, -221.7041 eV/Å³. The maximum difference was 0.0419268 eV/Å³ against a 0.18 eV/Å³ tolerance.

- Execution receipt (local archive `benchmark/example_outputs/anharmonic_H2/small_mace_20261124/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/anharmonic_H2/small_mace_20261124/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/anharmonic_H2/small_mace_20261124/publication/axial_ifc3.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
