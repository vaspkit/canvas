# md_Ar

Representative CANVAS calculation example with three equivalent input formats.

Run from this directory:

```sh
python run.py --check
python run.py
python run.py --format input
python run.py --format json
python run.py --compare --output-dir ../../benchmark/example_comparison/md_Ar
```

Python declares the parameters in `CONFIG`; input and JSON read their
respective decks. The same native task schemas and engines are used.
The example adapter explicitly handles multi-stage dependencies.

Available cases:

- `run.py` / `task.in` / `task.json`: Check NVE energy drift and trajectory sampling. This short trajectory is not a converged transport measurement.

## Sheets and wires

Use a fresh directory for each engine and each input, since both cases
write the same output prefix and checkpoint name. Copy the chosen input
and its ExtXYZ file into that directory. For example, run
`canvas --run slab_npt.json` or `canvaspp --run slab_npt.in`.

| Material test | Requests | Initial state | What to inspect |
| --- | --- | --- | --- |
| 16 Ar atoms, periodic xy, MTK NPT | [JSON](slab_npt.json), [INI](slab_npt.in) | [Slab](slab_npt.extxyz) | Equal in-plane stretch, fixed third vector, N/m |
| 4 Ar atoms, periodic y, PR NPH | [JSON](chain_nph.json), [INI](chain_nph.in) | [Wire](chain_nph.extxyz) | Axial stretch, fixed first and third vectors, nN |

Both use a zero imposed load and five 1 fs steps from supplied velocities
in m/s. The target in `run_periodic_load.dat` is constant. The instantaneous
value fluctuates. Check the lattice in `run_trajectory.extxyz`. These short
LJ examples test the [cell equations](../../src/md/README.md) and units only.

## Identical initial velocities on two engines

Select `md_Ar/common` with the [paired launcher](../entry_points/README.md).
The corresponding requests are [common.json](common.json) and
[common.in](common.in). Both use the same [32-atom phase point](common.extxyz)
in Å and m/s. Equal seeds in two different random number libraries do not
guarantee equal velocities. Use the original task for the seeded example.

The shared case uses NVE, Δt = 1 fs, 200 steps, a 5.5 Å LJ cutoff and a
frame every five steps. It retains 41 frames including the initial state.
The ten-route comparison (external reference `../canvas++/runs/global-parity/r6/checks/framework/replay02/comparison.json`)
found a maximum velocity difference of 7.45e-13 m/s or less. Compare
momentum, total energy and the time columns before interpreting any plots.
A periodic sum must include all in-range images at this cutoff.

## Reference and validation

Check NVE energy drift and trajectory sampling. This short trajectory is not a converged transport measurement.

No direct experimental scalar comparison is implemented for this workflow. The checks below are validation guidance, not an executed scientific certification.

Experimental data or explicitly labelled validation guidance: `reference.json`.
Python execution prints experimental comparisons where provided; other cases print validation guidance.
Experimental differences are model diagnostics, not algorithm pass/fail criteria.
Default generated outputs are stored under `benchmark/example_outputs/`.
Execution defaults preserve serial evaluation and existing CPU threading.
Set cpu_threads in the execution section to limit numerical CPU threads.
num_workers/inference_batch above one support only FD phonon, QHA and unfolding.
TDEP and all other branches require both values to remain one.
GPU runs require num_workers=1; MACE force batching uses inference_batch.

Use `--model /absolute/path/to/model.model` and `--device cpu` for
explicit runtime overrides. Missing model files stop execution.
No checkpoint is downloaded, and no model is replaced by a toy potential.

Single-task native decks can be launched through `canvas task.in` or
`canvas task.json` after an editable installation. Workflow decks contain
`[workflow]` / `[job.*]` sections and require this example adapter; they
are not standard single-task CANVAS input files.

All extensive quantities retain the declared reference cell. Matching
invocation formats is not a convergence test or experimental validation.

## Checking the saved frames

With a fresh CANVAS trajectory in the current directory, run

```sh
python -m canvas.md --traj calculation_trajectory.extxyz --analysis trajectory_quality --analysis-out quality.json
python -m canvas.md --traj calculation_trajectory.extxyz --analysis local_temperature --analysis-params '{"bins":2}' --analysis-out temperature.json
```

Use the generated file path if your output prefix differs. Inspect the
frame intervals in fs and the usable temperature samples in each half
of the cell. This short, low-temperature example cannot establish a
liquid shear viscosity.

## Replaying a separate liquid Ar control

The 108-atom Lennard-Jones pressure records are available in the local
roadmap benchmark tree. From the source root run

```sh
python -B benchmark/roadmap-20261229/stage-03/agent-b/argon_replay.py
```

The script compares 601 lags from direct time-domain sums with the
production FFT and checks the SI trapezoidal integral and six block
estimates. Seeds 517 and 519 gave apparent viscosities of 0.157 and
0.158 mPa s over 0.501–1.200 ps. Their measured temperatures were 126.27
and 112.00 K. The largest shear component exceeded twice the smallest in
each run. Longer matched-temperature trajectories are needed to assess
isotropic convergence.
