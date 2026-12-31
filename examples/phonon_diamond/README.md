# Finite-displacement and effective finite-temperature phonons in diamond

## Use case and method

Contrast harmonic finite displacement, stochastic TDEP, and MD-based TDEP for the same diamond primitive cell. TDEP fits effective force constants to displaced atom configurations and forces.

All branches use a 2×2×2 displacement supercell and an 8×8×8 q mesh. TDEP is set to 300 K. The MD-TDEP deck uses 400 steps at 0.5 fs with 100 steps for equilibration. This is a short training trajectory for method demonstration.

## Reproduce the case

Run from `examples/phonon_diamond/` with the CANVAS MACE environment. Use the
archived MACE-MH-1 checkpoint with the `omat_pbe` head, CPU and float64.
`initial.POSCAR`, `plot.in`, and `reference.json` provide the shared structure,
plot configuration, and reference definitions. For a new run, choose a fresh
output directory.

```sh
model=../../models/mace-mh-1.model
base=../../benchmark/example_outputs/phonon_diamond/my_run
python run.py --validate-only --model "$model"
python run.py --format python --model "$model" --output-dir "$base/python"
python run.py --format input  --model "$model" --output-dir "$base/input"
python run.py --format json   --model "$model" --output-dir "$base/json"
```

For another checkpoint, pair `--model` with its supported `--head`.
Use `--head none` for automatic selection on older single-head models.
Model or head changes define a different scientific run.

The Python CLI uses the parameter mapping in `run.py`. The other modes read
`task.in` and `task.json` through the example launcher. The FD benchmark uses the same scientific
inputs and checkpoint for all three modes. Its output directory is
`../../benchmark/example_outputs/phonon_diamond/lesson_validation_20261124_fd`.
The per-mode `run.log` and `results.npz` contain console output and comparable numerical
arrays. `execution.json` records the return codes, input and checkpoint hashes,
and the numerical comparison status.

## Reading the outputs and applicability

Read each branch's dispersion, DOS, force constants, and diagnostics. Check the Γ acoustic modes and optical triplet, and report any imaginary branches and finite-temperature fit warnings. Increase the sampling and supercell before drawing conclusions about finite-temperature softening.

## Independent comparison

The first-order [diamond Raman measurement](https://doi.org/10.1103/PhysRevB.1.1687) identifies the optical Γ line near 1332 cm⁻¹ (39.93 THz). Compare the mean of the Γ optical triplet using a 5% screening window for the differences in model and temperature treatment. This single mode does not establish full dispersion accuracy.

Generate the tutorial PDF and comparison receipt from the saved Python snapshot
using the following command from the project root:

```sh
python benchmark/publish_six_examples.py lesson_validation_20261124_fd phonon_diamond
```

The `publication/` directory contains the vector PDF and
`cross_validation.json` when the snapshot and necessary outputs are present.

## Execution scope for this benchmark

The full three-branch run is marked SKIPPED for runtime. The harmonic
FD subset is recorded separately under
`benchmark/example_outputs/phonon_diamond/lesson_validation_20261124_fd/`.
Use `--job fd` on the three example commands to run that same subset.
The MD-TDEP and stochastic TDEP branches retain their original input parameters.

## Observed FD results

The Python, task.in, and JSON routes matched all
23 result fields at rtol=1e-9 and atol=1e-11.

With the MACE-MH-1 `omat_pbe` head, the mean optical Γ frequency was
1229.75 cm⁻¹ (36.87 THz), 7.68% below the Raman reference. It falls
outside the 5% screening window. Phonopy 4.11.0 independently
diagonalized the dynamical matrices from the same force constants at
390 path points. The largest frequency difference was 0.000488 THz,
within the 0.001 THz solver tolerance. The smallest signed frequency
was −3.8 × 10⁻⁷ THz, at the numerical scale of an acoustic zero mode.

In the subset's `publication/` directory, `diamond_fd_dispersion.pdf`
and `diamond_vibrational_dos.pdf` contain the separate vector plots.
`cross_validation.json` records the numerical comparisons and scope.
