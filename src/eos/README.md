# Equation of state

Fit energies at strained volumes and obtain the equilibrium volume and isothermal curvature.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/eos_Al/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/eos_Al/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/eos_Al
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task eos --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("eos", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Equation of state — Volume grid, Static energies, Equation of state, Response](figures/eos.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Volume grid] --> B[Energy samples] --> C[Fit] --> D[Stable branch]
```

</details>

$$
P=-\partial E/\partial V,\quad B=V\partial^2 E/\partial V^2,\quad B^{\prime}=\partial B/\partial P
$$

Read volume in Å³ per input cell and bulk modulus in GPa. Multiply eV/Å³ by 160.21766 for GPa.

BM4 fits a quartic in a centered and scaled $V^{-2/3}$ coordinate, then
recovers the Birch–Murnaghan parameters at its interior energy minimum.
The polynomial fit requires full rank, a unique interior minimum with
positive curvature, and parameters within the existing fit bounds.
If those conditions fail, the bounded nonlinear fit is used. The model
summary records the fitting method.

Vary the window and grid size. Require an interior minimum and positive curvature. Flag pressure extrapolation outside sampled volumes.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `CANVAS` | Prefix prepended to generated files, tables, and diagnostic plots.  |
| `eos_model` | str | `auto` | EOS analytical formulation ('auto' selects the lowest BIC). auto / vinet / bm3 / murnaghan / bm4 / sj / poirier_tarantola / anton_schmidt / parabolic / taylor |
| `strain_range` | float | `0.08` | Volumetric strain amplitude (+/- 0.08 corresponds to +/- 8.0% volume sweep).  |
| `num_points` | int | `11` | Total number of discrete volume sampling points across the strain range.  |
| `compare_all` | bool | `True` | Benchmark and evaluate all analytical EOS equations simultaneously on sampled E-V points.  |
| `relax_atoms` | bool | `True` | Relax internal atomic coordinates at each fixed volumetric deformation.  |
| `force_tol` | float | `0.001` | Atomic force convergence criterion for internal ionic relaxation (eV/Angstrom). [Active only when relax_atoms=True].  |
| `grad_tol` | float | `1e-05` | Gradient convergence threshold for atomic coordinate optimization. [Active only when relax_atoms=True].  |
| `max_iters` | int | `100` | Maximum ionic relaxation iterations permitted per volume state. [Active only when relax_atoms=True].  |
| `pressure_eval_gpa` | list | `[0.0, 5.0, 10.0, 20.0, 50.0, 100.0]` | Target extrapolation pressures (GPa) for equilibrium volume and bulk modulus evaluation.  |
| `resume_calc` | bool | `False` | Resume interrupted EOS calculations from local checkpoint.json file.  |
| `output_report` | str | `None` | Custom destination path for the formatted ASCII EOS summary report.  |
| `output_plot` | str | `None` | Custom destination path for the diagnostic E-V fitting curves PDF/PNG plot.  |

Shared controls are listed by `canvas --task eos --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/02_eos.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

## Recovering a completed fit

`engine.run()` preflights outputs, samples with checkpoints and publishes.
For an in-memory fit use `result = engine.solve()`. Checkpoint I/O is
opt-in on that path. Use `engine.publish()` to export the current result.
If a write fails, inspect `engine.result` and `engine.delivery`, correct the
destination and call `publish()` again on the same instance. Completed
stages are skipped. A sampling checkpoint alone does not establish that the
report, data or figures were delivered. A partially written plot stage may
require a new destination or moving partial files before retry.

## Numerical precision of BM3

The bounded third-order Birch–Murnaghan energy fit uses complex-step
parameter derivatives on positive volumes. This avoids subtracting nearly
equal energies in a finite-difference Jacobian. The optimizer's gradient
stopping tolerance is 1e-13. The equation, physical bounds, pressure
definition and external comparison thresholds are unchanged. A stable fit
still requires points on both sides of the minimum.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Review an existing result with `diagnostic("eos", vars(result))`. The
`volume_window` check removes one point at each end and requires an
overdetermined fit with an interior minimum and positive $B_0$. For the
pressure branch, $P=-dE/dV$ and $B=-V dP/dV$. The native inversion distinguishes
interpolation, extrapolation and unavailable pressure states. Supply matched
`pressure_eval_gpa` values and a justified `volume_limit_ang3` in the offline
field mapping to assess a particular window. A small energy residual alone
cannot certify high-pressure predictions.

## External static energies

[The Al VASP example](../../examples/eos_Al_vasp/README.md) uses seven
volumes and BM3. With clamped ions, `num_workers` limits concurrent
electronic jobs. Each volume has a distinct working directory. The
unstrained point is reused. On recovery the sampler reconstructs the
table from verified electronic calculations in volume order.

## Joint pressure fit

For measured cell volumes in Å³, total energies in eV and independently
sampled pressures in GPa, run the two-window example (local archive `benchmark/roadmap-20261229/stage-03/agent-c/040-emt.py`)
from the project root. It uses ASE EMT to generate Al and Cu samples.
For your own arrays use the Python interface.

```python
from canvas.eos.pressure import fit_joint_bm3, pressure_sampling

result = fit_joint_bm3(volumes, energies, pressure_gpa, energy_scale_ev=.001,
                       pressure_scale_gpa=.1)
print(pressure_sampling(result, [5., 100.]))
result.save_json("joint.json")
```

Convert raw tensile-positive stress to compression with $P=-\mathrm{tr}(\sigma)/3$.
The BM3 fit minimizes $\sum[(\Delta E/s_E)^2 + (\Delta P/s_P)^2]$.
Choose strictly positive physical scales based on data uncertainty. The JSON
preserves independent pressure input separately from $-dE/dV$. Interpolation
is allowed only on the stable branch containing the equilibrium volume.
An unbracketed pressure yields no inferred volume. Any neighboring trial
volume is a suggestion for another calculation. A fit across changing
phases is invalid. Inspect held-out points before using high-pressure results.

## Independent volumes

Set `num_workers = 2` under `[execution]` for two CPU workers. For a clamped
scan (`relax_atoms = false`), a calculator with `compute_batch` can also use
`inference_batch = 2`. Keep the batch size at one for relaxed ions. Every
volume starts at the scaled reference structure. Each ionic optimizer runs
in order within its own cell. The coordinator saves completed points in
volume order and fits the EOS. Resume reuses only matching volumes. An
unconverged point stops the fit and reports its one-based sample number.
VASP static energies retain their own directory-based launcher.
