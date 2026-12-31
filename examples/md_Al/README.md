# Thermostats and barostats for an fcc aluminium cell

## Use case and method

Run Bussi, Nosé–Hoover-chain and Langevin NVT, isotropic and anisotropic MTK NPT, and flexible-cell NPH from the same orthogonal 32-atom cell.

Each branch runs 200 steps at 0.5 fs per step. The nominal temperature setting is 300 K. The NPH branch evolves enthalpy without a thermostat. Check control times and pressure settings in the branch-specific input sections.

## Reproduce the case

Run from `examples/md_Al/` with the CANVAS MACE environment. Use the
archived MACE-MH-1 checkpoint with the `omat_pbe` head, CPU and float64.
`initial.POSCAR`, `plot.in`, and `reference.json` provide the shared structure,
plot configuration, and reference definitions. For a new run, choose a fresh
output directory.

```sh
model=../../models/mace-mh-1.model
base=../../benchmark/example_outputs/md_Al/my_run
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
Its output root is `../../benchmark/example_outputs/md_Al/lesson_validation_20261124`. The per-mode
`run.log` and `results.npz` contain console output and comparable numerical
arrays. `execution.json` records the return codes, input and checkpoint hashes,
and the numerical comparison status.

## Reading the outputs and applicability

Inspect temperature, pressure, volume, and the ensemble-appropriate conserved quantity, where defined. The short 100 fs trajectory illustrates integrators, and it cannot resolve equilibrium transport or elastic properties. If the cell runs away or the conserved quantity drifts, check the timestep and coupling times.

## Independent comparison

ASE re-reads the ExtXYZ cell volume independently. The [fcc Al diffraction value](https://www.sciencedirect.com/science/article/pii/S0168583X1600094X) of 4.049 Å provides a geometric scale check for volume-equivalent lattice periods. A short trajectory cannot establish the thermodynamic equilibrium value.

Generate the tutorial PDF and comparison receipt from the saved Python snapshot
using the following command from the project root:

```sh
python benchmark/publish_six_examples.py lesson_validation_20261124 md_Al
```

The `publication/` directory contains the vector PDF and
`cross_validation.json` when the snapshot and necessary outputs are present.

## Execution scope for this benchmark

The full three-entry run is marked SKIPPED for runtime. The six branches
require 3600 force-evaluated MD steps across all three inputs. No trajectory or
three-entry numerical claim is made for this run.
