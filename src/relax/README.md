# Geometry relaxation

Find a local minimum of energy or enthalpy under the selected atomic and cell constraints.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/relax_Si/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/relax_Si/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/relax_Si
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Trial geometry checks

For larger structures, the smallest lattice singular value $\sigma_{\min}$
bounds the fractional distance of a potentially overlapping pair by
$d_{\min}/\sigma_{\min}$. When that bound is safely below half a period,
a fractional search produces candidates and the strict Cartesian
`min_distance` test (Å) decides rejection. Short or ill-conditioned cells
retain explicit image checks, including periodic self images. No optimizer
tolerance or line-search rule changes. See also
[repeated MACE inference](../potentials/README.md#repeated-mace-inference).

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task relax --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("relax", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Constrained minimization — Initial cell, Trial structure, Residuals, Final state](figures/relax.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Initial cell and constraints] --> B[Minimize] --> C[Check residuals] --> D[Geometry]
```

</details>

$$
F_i=-\nabla_i E,\quad H=E+P_{\rm ext}V
$$

Read the final geometry and force history in eV/Å. For cell changes check stress residuals in GPa as well. Optimizer termination alone does not certify convergence.

For fixed-cell ionic relaxation without symmetry projection or an ordered
VASP replay, the initial evaluation preserves the input fractional image.
This lets a cached evaluator reuse the last accepted joint tensile step
when the nested solver takes over.

For fixed-cell, positions-only L-BFGS, each free fractional component
is multiplied by the length of its lattice vector in Å. In a skew cell,
the corresponding gradient is the negative force projected onto that unit
vector. CANVAS limits the length of the full Cartesian displacement of
each atom. The stopping test uses forces in the allowed physical subspace.
This scaling is automatic for single-stage runs without SD warm-up.
Variable-cell solves, ordered electronic replay and shared tensile history
use the common reference scale.

The [nested tensile solver](../tensile/README.md#native-transverse-relaxation)
can carry L-BFGS curvature between fixed-cell ionic solves. For these
solves only, the initial inverse stiffness is 0.1 Å²/eV in scaled
coordinates. On a rejected step with a slope reversal, a secant estimate
shortens the trial to 10–50% of its length before retesting Armijo.
Standalone relaxation keeps its original initialization and bisection.

For fixed cells, the summary displays `N/A (fixed cell)` for the stress
residual. The numeric `final_stress_residual` field retains its inactive
value of zero for compatibility. Use `final_pressure` to read the actual
hydrostatic pressure when stress is available. For cell-only optimization
with frozen fractional coordinates the force criterion is inactive.

The guarded line search uses Armijo decrease for ordinary relaxation.
Only the [joint tensile solver](../tensile/README.md#native-transverse-relaxation)
supplies a separate termination check for a physically converged trial
near the numerical energy resolution.

Tighten the force and stress thresholds independently. Compare relaxed volumes and energies.

### Periodic contacts in the final structure plot

The structure plot keeps atoms on the closed cell boundary and adds the
endpoints of missing contacts across periodic faces. A skewed cell may require
translations beyond the nearest 27 cells. A slab repeats only along its
periodic directions. These radius-based lines omit metal-metal contacts and
do not change the saved structure or determine bond orders.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `relax` | Prefix prepended to generated logs, trajectory files, and diagnostic plots.  |
| `optimizer_type` | str | `lbfgs` | Minimization algorithm: 'lbfgs', 'cg', 'sd', 'fire', 'quickmin', or 'precon_fire'. lbfgs / cg / sd / fire / quickmin / precon_fire |
| `precon_type` | str | `none` | Structural preconditioner metric: 'none' or 'exp' (exponential graph-Laplacian metric). none / exp |
| `cell_filter` | str | `frechet` | Cell parameterization scheme: 'frechet' (6-DOF logarithmic strain) or 'direct' (9-DOF lattice). [Active only when relax_cell=True]. frechet / direct |
| `sd_steps` | int | `0` | Initial steepest descent steps to remove steric overlap before quasi-Newton search.  |
| `relax_mode` | str | `both` | Degrees of freedom to relax: 'both' (ions + cell), 'positions' (clamped cell), or 'cell'. both / positions / cell / lattice |
| `relax_cell` | bool | `True` | Allow unit cell lattice vectors to deform and relax. [Active only when relax_mode in ('both', 'cell')].  |
| `relax_atoms` | bool | `True` | Allow internal atomic coordinates to relax. [Active only when relax_mode in ('both', 'positions')].  |
| `relax_axes` | str | `xyz` | Coordinate axes along which cell deformation is allowed. [Active only when relax_cell=True]. xyz / xy / z / x / y |
| `fix_volume` | bool | `False` | Constrain unit cell volume to remain invariant during lattice shape relaxation. [Active only when relax_cell=True].  |
| `preserve_symmetry` | bool | `False` | Project atomic forces and virial stresses onto the initial crystal space-group symmetry.  |
| `symmetry_tol` | float | `0.001` | Cartesian distance tolerance (Angstrom) for crystallographic symmetry detection. [Active only when preserve_symmetry=True].  |
| `force_tol` | float | `0.0001` | Maximum residual atomic force convergence criterion (eV/Angstrom).  |
| `in_plane_stress_tol` | float | `None` | Optional surface stress convergence threshold for 2D cells (N/m).  |
| `axial_force_tol` | float | `None` | Optional axial force convergence threshold for 1D cells (nN).  |
| `stress_tol` | float | `0.01` | Maximum residual Cauchy stress deviation criterion from target stress (GPa). [Active only when relax_cell=True].  |
| `target_pressure` | float | `0.0` | Target external isotropic hydrostatic pressure applied to the lattice (GPa). [Active only when relax_cell=True].  |
| `external_stress` | list | `None` | Anisotropic external stress tensor [s_xx, s_yy, s_zz, s_yz, s_xz, s_xy] in GPa (overrides target_pressure if set).  |
| `relax_steps` | int | `200` | Maximum optimizer iterations permitted before terminating.  |
| `max_step` | float | `0.2` | Maximum allowed atomic displacement norm per iteration step (Angstrom).  |
| `grad_tol` | float | `1e-06` | Projected gradient norm convergence threshold for L-BFGS line search. [Active only when optimizer_type='lbfgs'].  |
| `lbfgs_factor` | float | `10.0` | L-BFGS stopping factor controlling relative energy decrease precision. [Active only when optimizer_type='lbfgs'].  |
| `print_interval` | int | `1` | Cadence of stdout terminal progress reporting in optimizer iterations.  |
| `traj_interval` | int | `1` | Cadence of structural snapshot writes to the relaxation trajectory file.  |
| `output_structure` | str | `relaxed.vasp` | Destination path for the final relaxed equilibrium structure (e.g., POSCAR_relaxed).  |
| `output_trajectory` | str | `trajectory.extxyz` | Destination path for the multi-frame relaxation trajectory movie file.  |
| `output_report` | str | `None` | Destination path for the ASCII relaxation summary report (auto-derived if None).  |
| `output_plot` | str | `None` | Destination path for the energy/force convergence diagnostic PDF curve (auto-derived if None).  |
| `min_distance` | float | `0.5` | Minimum allowed pair/self-image distance in Angstrom; invalid trial steps backtrack.  |
| `relax_method` | str | `single` | Relaxation method: single uses optimizer_type; fire_lbfgs combines FIRE and guarded L-BFGS. single / fire_lbfgs |
| `fire_steps` | int | `50` | Maximum FIRE warm-up/recovery steps within the total iteration budget.  |
| `fire_fmax` | float | `0.5` | Atomic force threshold (eV/Angstrom) for leaving FIRE warm-up.  |
| `relax_restarts` | int | `1` | Maximum recovery attempts for fire_lbfgs; no extra total iterations.  |
| `stall_window` | int | `20` | Accepted iterations used to detect stalled scaled force/stress residual.  |
| `stall_relative_improvement` | float | `0.01` | Minimum relative residual improvement over a stall window.  |

Shared controls are listed by `canvas --task relax --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/01_relax.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

### Checking termination

Inspect the optimizer outcome and the active force and cell residuals
in the [quality record](../io/README.md#reading-scientific-quality-checks).
Use eV/Å for force and the reported cell unit (GPa, N/m or nN) for
the selected periodicity. Energy stagnation alone cannot satisfy these
criteria. Inactive degrees of freedom do not contribute a residual test.

## Initial ionic evaluation

For a positions-only solve, an optimizer vector identical to the packed
starting vector preserves the original fractional coordinates. This avoids
a second force calculation caused by scaling roundoff. A changed vector
still uses the ordinary unpacking and exact geometry cache. Ordered VASP
relaxation journals keep the previous mapping for reproducible replay.

## VASP static evaluations

[The Si example](../../examples/relax_Si_vasp/README.md) exercises fixed
and flexible cells. Keep `IBRION=-1` and `NSW=0`. CANVAS owns the optimizer.
Use `--resume` with the original inputs to replay the accepted and trial
geometries from the journal without redoing successful electronic calculations.

### Epitaxial optimization

Use `canvas.relax.epitaxy.relax_epitaxial(structure, potential, [1,0,1], allow_shear=True)`
on a fully periodic cell. The reciprocal plane retains its metric.
The first local axis is the normal. The other two span the film.
The unconstrained normal stretch is positive by construction. Optional
transverse shears leave the film metric fixed. The solver minimizes total
energy without external traction. Inspect `converged`, energy gradients,
local stress and separate mobile and reaction forces before using the cell.

## Independent starting structures

The native Python collection API returns one `RelaxResult` per input in
input order. With a CPU calculator and two independent structures, call
the following from a guarded Python script.

```python
from canvas.relax.engine import RelaxEngine

if __name__ == "__main__":
    results = RelaxEngine.run_many(
        [first, second], potential, "starts",
        {"num_workers": 2, "relax_mode": "positions", "auto_plot": False},
    )
```

Supply the two structures and calculator before the call. Use a new parent
directory and plain file names for output overrides. Each initial geometry
has a private `case_0001`, `case_0002`, … directory. Inspect `converged` on
each result. A single relaxation, including all line searches, stays serial.
Use `inference_batch = 1` for independent optimization histories.

## Optional risk monitoring

The [shared monitoring controls](../validation/README.md#online-risk-monitoring)
apply to trial structures before a potential call. Use a reference
environment bank or an accepted MACE committee. The default is off.
To pause, add the following options to an existing relaxation deck.
Use a reference with the same species and suitable local environments.

```ini
[relax]
risk_action = pause
risk_reference = training.extxyz
risk_distance = 0.2
checkpoint_file = checkpoint.json
```

Review the event in `<prefix>_risk/`. To continue with warnings, set
`risk_action = warn` and run `canvas --run task.in --resume` in the same
directory. For Python, create a fresh engine with the original structure
and `resume_calc=True`. Keeping `pause` checks the flagged trial again.

The journal stores calculator replies through the last safe evaluation.
Replaying these replies rebuilds the solver and line search, matching each
trial geometry exactly and skipping already recorded trajectory frames.
Memory scales with the number of evaluated trials times the atom count.
Use deterministic potentials. External electronic solver state is outside
the journal. A finished restart is marked `finished` independently of
force convergence. Check the relaxation report for the residuals.
