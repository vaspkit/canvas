# In-plane elasticity of monolayer graphene

## Use case and method

Compute the small-strain, relaxed-ion stiffness and in-plane Young modulus of an isolated sheet. The stress–strain fit uses two normal strains and one in-plane shear.

The strain window is ±1% with five nominal sampling points. Atomic forces are relaxed to the configured 0.0001 eV/Å threshold. Report membrane quantities in N/m. The vacuum thickness is part of the cell, not a material thickness.

## Reproduce the case

Run from `examples/soec_graphene/` with the CANVAS MACE environment. Use the
archived MACE-MH-1 checkpoint with the `omat_pbe` head, CPU and float64.
`initial.POSCAR`, `plot.in`, and `reference.json` provide the shared structure,
plot configuration, and reference definitions. For a new run, choose a fresh
output directory.

```sh
model=../../models/mace-mh-1.model
base=../../benchmark/example_outputs/soec_graphene/my_run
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
Its output root is `../../benchmark/example_outputs/soec_graphene/lesson_validation_20261124`. The per-mode
`run.log` and `results.npz` contain console output and comparable numerical
arrays. `execution.json` records the return codes, input and checkpoint hashes,
and the numerical comparison status.

## Reading the outputs and applicability

Inspect the stiffness report and the stress–strain fit PDFs. Check that the sheet is stable and that the fitted normal responses are close by in-plane symmetry. If the fit shifts with strain amplitude or the pre-relaxation fails, check residual stress and rerun a strain-window study.

## Independent comparison

The independent [Lee et al. AFM result](https://pubmed.ncbi.nlm.nih.gov/18635798/) is 340 N/m for a suspended monolayer. This compares with the in-plane Young modulus rather than an individual stiffness tensor element. The 10% screening limit allows for model and condition differences.

Generate the tutorial PDF and comparison receipt from the saved Python snapshot
using the following command from the project root:

```sh
python benchmark/publish_six_examples.py lesson_validation_20261124 soec_graphene
```

The `publication/` directory contains the vector PDF and
`cross_validation.json` when the snapshot and necessary outputs are present.

The completed Python result gives **343.916 N/m**, or **+1.15%** versus the
AFM value. Python, `task.in`, and JSON agree across 78 saved fields at
`rtol=1e-9` and `atol=1e-11`. See the
vector PDF (local archive `benchmark/example_outputs/soec_graphene/lesson_validation_20261124/publication/graphene_young_modulus.pdf`)
and its
comparison data (local archive `benchmark/example_outputs/soec_graphene/lesson_validation_20261124/publication/cross_validation.json`).
The independent 3D elastic example on
diamond (local archive `benchmark/tutorial_runs/soec_diamond/run01/experiment/experimental_comparison.txt`)
uses ultrasonic cubic stiffnesses as its separate reference. Its reported errors
range from −16.96% to +14.49% across stiffness components and do not extend the
graphene modulus assessment to all elastic constants.
