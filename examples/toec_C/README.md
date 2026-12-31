# Third-order axial elasticity of a carbon chain

## Use case

Use a two-carbon uniform periodic chain to isolate one clamped third-order coefficient with an energy formulation.

## Method and parameters

The repeat length is 2.56 Å along x and the two transverse axes have vacuum. Sample Green strain symmetrically up to ±1.2%, fit the energy through cubic order and normalize by the undeformed repeat length. The one-dimensional coefficient is reported in nN.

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
python benchmark/verify_six_examples.py NEW_RUN toec_C --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN toec_C
```

## Independent check

Recreate the strained structures independently with ASE and isolate the cubic term
by projecting the odd energy response against the cubic strain basis, orthogonal
to the linear term. Divide the third derivative by the undeformed repeat length
and convert eV/Å to nN. Compare energies within 2 µeV and coefficients within
2 nN. The reference uses energies to avoid the MACE graph-cell stress
normalization for a partially periodic cell.

## Application scope

This clamped uniform chain isolates nonlinear strain conventions. Dimerization and mechanical stability are separate material questions.

## Retained results

Python, `task.in` and JSON matched 19 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Strain energies measured 0 to 0.02175049 eV. The maximum difference was 3.55271e-15 eV against a 2e-06 eV tolerance.
- Axial third-order modulus measured -1489.5282 nN. The maximum difference was 7.04858e-12 nN against a 2 nN tolerance.

- Execution receipt (local archive `benchmark/example_outputs/toec_C/small_mace_20261124/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/toec_C/small_mace_20261124/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/toec_C/small_mace_20261124/publication/strain_energy.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
