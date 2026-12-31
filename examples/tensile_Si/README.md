# Clamped [001] tension of cubic silicon

## Use case

Test stress signs, units and strain conventions for conventional eight-atom diamond Si from 0 to 3% engineering strain.

## Method and parameters

Extend the z vector in 1% increments while holding both transverse vectors fixed. Use zero random displacement and a 0.0001 eV/Å force tolerance. The reported stress is tensile-positive Cauchy stress in GPa.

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
python benchmark/verify_six_examples.py NEW_RUN tensile_Si --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN tensile_Si
```

## Independent check

Scale the cell and positions independently in ASE and compare the axial Cauchy stress at each sample within 0.003 GPa.

## Application scope

The small strain window verifies the clamped response. A study of ideal strength or fracture requires an extended strain path and appropriate relaxation and instability checks.

## Retained results

Python, `task.in` and JSON matched 12 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Axial cauchy stress measured -1.963209 to 2.397797 GPa. The maximum difference was 4.44089e-16 GPa against a 0.003 GPa tolerance.

- Execution receipt (local archive `benchmark/example_outputs/tensile_Si/small_mace_20261124/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/tensile_Si/small_mace_20261124/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/tensile_Si/small_mace_20261124/publication/stress_strain.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
