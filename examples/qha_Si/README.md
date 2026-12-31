# Quasi-harmonic heat capacity and thermal expansion of silicon

## Use case and method

Combine static energy and volume-dependent harmonic vibrational free energies, then minimize free energy at each temperature. Obtain equilibrium volume, thermal expansion, heat capacity and modulus within the QHA assumptions.

Use nine reference volumes, a 4×4×4 displacement supercell, and a 16×16×16 q mesh. Check that the fitted minimum remains inside the sampled volume window. Normalize cell heat capacity by the number of atoms for mol-atom units.

## Reproduce the case

Run from `examples/qha_Si/` with the CANVAS MACE environment. Use the
archived MACE-MH-1 checkpoint with the `omat_pbe` head, CPU and float64.
`initial.POSCAR`, `plot.in`, and `reference.json` provide the shared structure,
plot configuration, and reference definitions. For a new run, choose a fresh
output directory.

```sh
model=../../models/mace-mh-1.model
base=../../benchmark/example_outputs/qha_Si/my_run
python run.py --validate-only --model "$model"
python run.py --format python --model "$model" --output-dir "$base/python"
python run.py --format input  --model "$model" --output-dir "$base/input"
python run.py --format json   --model "$model" --output-dir "$base/json"
```

For another checkpoint, pair `--model` with its supported `--head`.
Use `--head none` for automatic selection on older single-head models.
Model or head changes define a different scientific run.

The Python CLI uses the parameter mapping in `run.py`. The other modes read
`task.in` and `task.json` through the example launcher. The benchmark run
uses the same scientific inputs and runtime checkpoint for all three modes.
Its output root is `../../benchmark/example_outputs/qha_Si/lesson_validation_20261124`. The per-mode
`run.log` and `results.npz` contain console output and comparable numerical
arrays. `execution.json` records the return codes, input and checkpoint hashes,
and the numerical comparison status.

## Reading the outputs and applicability

Read the thermodynamic and thermal-expansion tables, free-energy grids, and temperature curves. Inspect any imaginary modes or out-of-window minima. Near low temperatures, convergence of acoustic-mode sampling matters. At elevated temperatures explicit anharmonic effects can limit the approximation.

## Independent comparison

[NIST/JANAF solid silicon heat capacity](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7440213&Mask=2) gives 20.05 J mol-atom⁻¹ K⁻¹ at 300 K and 25.35 at 800 K. Compare the 300–800 K grid on the same mol-atom basis. The 2 J mol-atom⁻¹ K⁻¹ screening window is a model comparison, with distinct total and lattice contributions and a 1 bar versus zero-pressure reference.

Generate the tutorial PDF and comparison receipt from the saved Python snapshot
using the following command from the project root:

```sh
python benchmark/publish_six_examples.py lesson_validation_20261124 qha_Si
```

The `publication/` directory contains the vector PDF and
`cross_validation.json` when the snapshot and necessary outputs are present.

## Execution scope for this benchmark

The Python run was stopped after the first two stable volume points.
The retained checkpoint and log are partial. The INI and JSON runs are
marked SKIPPED for runtime. No converged QHA or NIST comparison is claimed.
