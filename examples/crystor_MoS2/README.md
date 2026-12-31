# Symmetry-constrained search for monolayer MoS₂

## Use case and method

Generate random MoS₂ structures in layer groups 72 and 78, relax atomic coordinates and in-plane cell dimensions, and rank distinct converged candidates.

The deck uses one formula unit, seed 42, and at most 10 trials. FIRE followed by L-BFGS quenches candidates with a 0.02 eV/Å force tolerance and 200-step limit. The launch structure supplies the task geometry context. The search constraints and group list govern candidate generation separately.

## Reproduce the case

Run from `examples/crystor_MoS2/` with the CANVAS MACE environment. Use the
archived MACE-MH-1 checkpoint with the `omat_pbe` head, CPU and float64.
`initial.POSCAR`, `plot.in`, and `reference.json` provide the shared structure,
plot configuration, and reference definitions. For a new run, choose a fresh
output directory.

```sh
model=../../models/mace-mh-1.model
base=../../benchmark/example_outputs/crystor_MoS2/my_run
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
Its output root is `../../benchmark/example_outputs/crystor_MoS2/lesson_validation_20261124`. The per-mode
`run.log` and `results.npz` contain console output and comparable numerical
arrays. `execution.json` records the return codes, input and checkpoint hashes,
and the numerical comparison status.

## Reading the outputs and applicability

Read the search log for rejected and converged trials. Inspect ranked ExtXYZ structures and candidate energy differences in meV/atom. Initial layer-group labels are generation labels. Use the relaxed Mo–S environment to identify trigonal-prismatic and octahedral coordination. A small search can miss phases.

## Independent comparison

The independent [Ulian–Valdrè PBE-D3 calculation](https://doi.org/10.1107/S1600576723002571) gives 3.149 Å for the 1H monolayer in-plane period and 2.401 Å for the Mo–S bond. Compare these only for a 1H-like ranked geometry. An absolute 0.05 Å screening window allows for the different electronic-structure model.

Generate the tutorial PDF and comparison receipt from the saved Python snapshot
using the following command from the project root:

```sh
python benchmark/publish_six_examples.py lesson_validation_20261124 crystor_MoS2
```

The `publication/` directory contains the vector PDF and
`cross_validation.json` when the snapshot and necessary outputs are present.

The retained Python calculation found two converged distinct candidates. The
lower-energy candidate has 1H-like coordination and the second has 1T-like
coordination. The second lies **278.0 meV/atom** above the first under the
specified model. The 1H-like candidate has a **3.1825 Å** in-plane period and
a **2.4108 Å** mean Mo–S distance, compared with PBE-D3 values of 3.149 Å
and 2.401 Å. See the
vector PDF (local archive `benchmark/example_outputs/crystor_MoS2/lesson_validation_20261124/publication/mos2_candidate_energies.pdf`)
and geometry audit (local archive `benchmark/example_outputs/crystor_MoS2/lesson_validation_20261124/publication/cross_validation.json`).
On a per-formula-unit basis the 1T–1H difference is **0.834 eV/MoS₂**.
The [independent PBE result](https://arxiv.org/abs/1312.1702) is **0.83 eV/MoS₂**
for the pristine undistorted phases. That study also finds a finite-q 1T
instability. The one-formula-unit search here excludes the 2×1 distortion
needed to resolve that instability.

The three interfaces agree on 31 scientific and deterministic diagnostic
fields, including both ranked cells, coordinates, compositions and energies.
The comparison excludes the wall-clock deduplication time. The original
snapshots and first comparison diagnostic remain in
the execution receipt (local archive `benchmark/example_outputs/crystor_MoS2/lesson_validation_20261124/execution.json`).
