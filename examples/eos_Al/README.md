# Equation of state of fcc Al

## Use case

Extract an equilibrium volume and bulk modulus for a monatomic fcc primitive cell with a reference cubic lattice parameter of 4.05 Å.

## Method and parameters

Use nine volumetric samples over ±4.5% and a third-order Birch–Murnaghan fit. Atoms follow the cell homogeneously. Volumes and total energies refer to the one-atom primitive cell.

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
python benchmark/verify_six_examples.py NEW_RUN eos_Al --deck-model --threads 1
python benchmark/validate_small_examples.py NEW_RUN eos_Al
```

## Independent check

Re-evaluate each volume with the ASE MACE calculator and use ASE EquationOfState with the Birch–Murnaghan model. Compare sampled energies within 2 µeV, equilibrium volume within 0.015 Å³ and bulk modulus within 0.5 GPa.

## Application scope

This is a static, local hydrostatic fit. Higher-pressure predictions require a tested volume range and phase stability.

## Retained results

Python, `task.in` and JSON matched 74 result fields at
`rtol=1e-9` and `atol=1e-11`. The independent comparison passed for
the quantities and tolerance windows listed below.

- Sampled energies measured -3.756908 to -3.743037 eV. The maximum difference was 2.22045e-15 eV against a 2e-06 eV tolerance.
- Equilibrium volume measured 16.426891 Å³. The maximum difference was 6.86168e-10 Å³ against a 0.015 Å³ tolerance.
- Bulk modulus measured 95.290046 GPa. The maximum difference was 3.6294e-07 GPa against a 0.5 GPa tolerance.

- Execution receipt (local archive `benchmark/example_outputs/eos_Al/small_mace_20261124/execution.json`)
- Independent numerical comparison (local archive `benchmark/example_outputs/eos_Al/small_mace_20261124/publication/cross_validation.json`)
- Vector figure (local archive `benchmark/example_outputs/eos_Al/small_mace_20261124/publication/volume_energy.pdf`)

The `python/`, `input/` and `json/` folders in this run retain
the calculation logs, result arrays and native output files.
