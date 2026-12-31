# Third-order elastic constants

Determine the leading nonlinear elastic response of a crystal.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/toec_diamond/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/toec_diamond/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/toec_diamond
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Static VASP example

In the [four-site Al example](../../examples/nonlinear_Al_vasp/README.md)
use `canvas --run toec.json`. CANVAS constructs the Green–Lagrange
strain patterns, evaluates static VASP stresses and converts them to
second Piola–Kirchhoff stress before fitting. Shear entries use engineering
strain. The minimal positive and negative pair plus the reference fixes
a quadratic exactly. Fit residuals alone cannot test strain convergence.
The verification (local archive `benchmark/vasp/README.md`)
also reconstructs the six cubic coefficients using independent equations.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task toec --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("toec", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Third-order elasticity — Fit PK2 stresses quadratically by default or energy changes cubically, then reconstruct third-order elastic constants.](figures/toec.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Reference cell] --> B[Signed strains]
    B --> C{Fit method}
    C -->|Default| D[Convert Cauchy stress to second Piola-Kirchhoff stress]
    D --> E[Quadratic stress fit]
    C -->|Energy| F[Cubic fit to energy changes]
    E --> G[Reconstruct the elastic tensor]
    F --> G
```

</details>

$$
\Delta E/V_0=\tfrac12 C_{ij}\eta_i\eta_j+\tfrac16 C_{ijk}\eta_i\eta_j\eta_k+O(\eta^4)
$$

The default stress fit uses the second Piola–Kirchhoff response
$S_i(\eta)=S_i(0)+C_{ij}\eta_j+\tfrac12 C_{ijk}\eta_j\eta_k+\cdots$.
The energy expansion above assumes a stress-free reference. The fit
also allows a linear term for residual stress.

Here η is the Voigt strain vector. Use the strain and stress convention of the selected fit. Report bulk constants in GPa.

Repeat with smaller maximum strain and more points. Inspect residual stress and fit rank.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `CANVAS` | Prefix prepended to generated TOEC reports, logs, and figures.  |
| `lattice_dim` | str | `3d` | Spatial periodicity dimension: '1d' (wire/tube), '2d' (monolayer), '3d' (bulk), or 'auto'. 1d / 2d / 3d / auto |
| `periodic_axis` | str | `z` | Axial periodic alignment direction for 1D systems ('x', 'y', or 'z'). [Active only when lattice_dim='1d']. x / y / z |
| `toec_method` | str | `stress` | Static calculation formalism: 'stress' (Cauchy stress-strain) or 'energy' (strain-energy). stress / energy |
| `strain_range` | float | `0.03` | Maximum strain amplitude (+/- 0.030 corresponds to +/- 3.0% nonlinear strain sweep).  |
| `num_points` | int | `6` | Number of strain sampling points along positive/negative deformation directions.  |
| `relax_atoms` | bool | `True` | Relax internal atomic positions at each strained configuration (relaxed-ion vs clamped-ion).  |
| `auto_relax` | bool | `True` | Pre-relax undeformed structure to machine equilibrium before applying finite strains.  |
| `force_tol` | float | `0.0001` | Atomic force convergence threshold for internal ionic relaxation (eV/Angstrom). [Active only when relax_atoms=True].  |
| `max_iters` | int | `200` | Maximum relaxation iterations permitted per strained state. [Active only when relax_atoms=True].  |
| `symmetry_prec` | float | `0.0001` | Distance precision in Angstroms for space group and point group identification.  |
| `resume_calc` | bool | `False` | Resume interrupted TOEC calculations from local checkpoint.json file.  |
| `output_report` | str | `None` | Custom destination path for the formatted ASCII TOEC summary report.  |
| `output_plot` | str | `None` | Custom destination path for the diagnostic TOEC response PDF/PNG figure.  |

Shared controls are listed by `canvas --task toec --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/04_toec.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

### Automatic figures

Passing `auto_plot=False` to the engine suppresses its automatic figures
and keeps numerical exports. The convergence driver uses this setting
for individual trials. The default still generates figures. Explicit
plotting remains available.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Inspect `diagnostic("toec", vars(result))` with the recorded strain
series. The shared elastic review uses a quadratic stress or cubic energy
response. For 3D point-group checks it applies the engineering strain
transformation to all three Voigt indices. Use matching strain definitions,
units and independent constants. A permutation test alone cannot establish
point-group invariance. See [elastic checks](../soec/README.md).

### Waves at finite strain

`canvas.toec.waves.acoustoelastic(c2, c3, eta, [1,0,0], 3000.)` consumes
second and third order constants in GPa, six engineering Green strain
components, a spatial direction and reference density in kg/m³. It
pushes the energy Hessian into the strained cell, adds the stress term
and updates density. Use only within the validated strain window.

## Independent finite strains

In `[execution]`, choose `num_workers = 2` for two CPU workers. The
finite-difference engine samples energy or stress modes from the same
reference. Each stress retains its own deformation gradient for the
second Piola–Kirchhoff transformation. Fitting and checkpoint updates
follow mode and strain order. Use `inference_batch = 1` for independent
ionic relaxations. Clamped points (`relax_atoms = false`) may use larger
batches on a stress-capable calculator. Autodiff remains serial.
