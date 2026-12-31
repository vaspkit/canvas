# Configurational sampling of a rigid fcc Fe–Ni alloy

## Use case and method

Compare canonical swaps, semi-grand transmutation, parallel tempering, genetic search, and exchange kinetic Monte Carlo using the same 32-site starting cell.

The five branches each specify 40 steps and seed 42, with a nominal 800 K temperature. The neighbor cutoff is 3.0 Å. The exchange KMC barrier (0.65 eV) and attempt frequency (10¹³ s⁻¹) are model inputs. Its all-event energy enumeration can take much longer than a 40-step canonical sequence.

## Reproduce the case

Run from `examples/mc_FeNi/` with the CANVAS MACE environment. Use the
archived MACE-MH-1 checkpoint with the `omat_pbe` head, CPU and float64.
`initial.POSCAR`, `plot.in`, and `reference.json` provide the shared structure,
plot configuration, and reference definitions. For a new run, choose a fresh
output directory.

```sh
model=../../models/mace-mh-1.model
base=../../benchmark/example_outputs/mc_FeNi/my_run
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
Its output root is `../../benchmark/example_outputs/mc_FeNi/lesson_validation_20261124`. The per-mode
`run.log` and `results.npz` contain console output and comparable numerical
arrays. `execution.json` records the return codes, input and checkpoint hashes,
and the numerical comparison status.

## Reading the outputs and applicability

Read the energy, acceptance, and short-range-order files together with the ExtXYZ trajectory. Compare composition conservation only for fixed-composition branches. Terminal configurations and event clocks are short-run diagnostics. Chemical potentials and barriers are illustrative and require independent calibration.

## Independent comparison

An ASE periodic-neighbor recount independently checks the canonical Warren–Cowley matrix on the saved terminal configuration. The [disordered alloy XRD lattice parameter](https://doi.org/10.1088/0953-8984/26/6/064206) is 3.603 Å at room temperature and is only a context check on the fixed simulation cell. Phase equilibria, ordering temperatures and KMC transport remain separate validation goals.

Generate the tutorial PDF and comparison receipt from the saved Python snapshot
using the following command from the project root:

```sh
python benchmark/publish_six_examples.py lesson_validation_20261124 mc_FeNi
```

The `publication/` directory contains the vector PDF and
`cross_validation.json` when the snapshot and necessary outputs are present.

## Execution scope for this benchmark

The full three-entry run is marked SKIPPED because the exchange KMC
branch enumerates and scores every eligible event at each of 40 steps.
The independent SRO audit and publication figures require completed output.
