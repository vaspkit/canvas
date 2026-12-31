# Parameter convergence

Use `canvas --run task.in`, the matching JSON sections, direct CLI options or
MCP `execute_request`. Python callers can use `run_convergence(structure,
potential, params)` or `assess_scan(values, samples)` on archived observations.

```ini
[system]
task_type = convergence
input_structure = POSCAR
[potential]
potential_type = lj
lj_cutoff = 5.5
[convergence]
scan_task = soec
scan_parameter = strain_range
scan_values = [0.003, 0.002, 0.001]
fixed_parameters = {"num_points":4,"relax_atoms":false,"directional_analysis":false}
observable = stiffness_matrix.0.0
observable_unit = GPa
stable_steps = 2
relative_tolerance = 0.01
absolute_tolerance = 0.0
scan_budget = 0
output_prefix = sample
```

![Convergence screening — Parameter scan, Separate trials, Observable, Stable window](figures/convergence.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Check canonical task settings] --> B[Isolated trial directories]
    B --> C[Scalar observations and replica means]
    C --> D[First stable window]
    D --> E[Check all remaining samples]
    E --> F[Report recommendation or loss of stability]
```

</details>

Order settings from coarse to fine. For a scan of `qpoint_mesh` or
`supercell_matrix` an integer expands along periodic axes. Use dot indices
and optional final mean, min, max, std or rms. Read the task's public result
fields before selecting an observable. Nested task settings use canonical
names. A scan does not construct new input structures or inspect every
physical stability condition for you.

For MD, `scan_replicas` changes independent seeds. The half-width is
$h_i=t_{0.975,n-1}s_i/\sqrt n$ for multiple replicas. A single observation
has no estimated uncertainty. Each accepted window requires
$\max_i(m_i+h_i)-\min_i(m_i-h_i)\le a+r\max_i|m_i|$.
A window spans at least `stable_steps + 1` settings and extends through the
last evaluated point. Later drift invalidates the recommendation.
An exhausted positive budget sets `truncated` and, without a plateau,
`budget_exhausted`. Zero uses every value. Inspect `*_trials`,
`*_convergence.json` and the optional PDF. The recommendation concerns
only the sampled parameter, observable and budget.

## Trial presets and effective settings

[The Ar example](../../examples/convergence_Ar/README.md) uses
`scan_values = ["accurate"]`. Choose one name in the list on the
primary axis or in a list in `scan_axes`. A numeric list always specifies
the entire ladder. No preset is active by default.

| Axis | Fast | Standard adds | Accurate also adds |
| --- | --- | --- | --- |
| `supercell_matrix` | 2, 3, 4 | 5 | 6 |
| `qpoint_mesh` | 4, 6, 8 | 12 | 16 |
| `finite_disp`, `disp_step` (Å) | 0.02, 0.01, 0.005 | 0.0025 | 0.00125 |
| SOEC or TOEC `strain_range` (dimensionless) | 0.02, 0.01, 0.005 | 0.0025 | 0.00125 |
| MD `total_steps` (integration steps) | 1000, 2000, 4000 | 8000 | 16000 |

The task schema still restricts the legal axes. Repeats and meshes expand
only on periodic axes. MD presets require at least three independently
seeded replicas. Make sure the dynamics actually use distinct random inputs.
The physical sampling duration per replica is the number of production steps
times `timestep_fs`. No preset changes the stopping tolerances or overrides
fixed task options. An accurate ladder can still be insufficient.

Inspect `planned_axes`, `criterion`, `fixed_parameters` and `trials` in
`*_convergence.json`. Each trial includes the concrete axis values and
replica records with the derivative method if known, seed, reuse flag
and settings file. The trial inputs include requested parameters that may
be inactive. For example, automatic differentiation bypasses a finite
displacement or static strain fit, and a DOS mesh cannot change the bands
on a fixed path. These scans stop with `inactive_parameter` and no
recommendation. Check the current report before using any earlier export.

## Scan validity

Supply finite, distinct settings. A periodic 2D input expands a scalar mesh of
3 to [3, 3, 1], so those two settings cannot provide independent evidence.
The engine rejects a negative convergence flag (`converged` or
`is_converged`) and unresolved melting brackets before evaluating the
observable. For phonon band reductions such as `bands.min`, a path break
requires an all-NaN fractional q vector and an all-NaN spectrum. Negative
frequencies retain their sign. A nonfinite observation invalidates the scan.

See the worked scans (local archive `benchmark/accept_2_10_20261213/README.md`)
for analytic systems and the unresolved coexistence example.

## Joint scans and resuming completed observations

Run the [Ar example](../../examples/convergence_joint_Ar/README.md) twice.
Place the primary grid in `scan_values` and additional ordered axes in
`scan_axes`, e.g. `{"num_points": [4, 6]}`. Supply coarse-to-fine order
even when smaller numbers improve accuracy. The scan tests the full Cartesian
product. Every point in the rectangular suffix starting at a candidate
must pass the window bound above, with at least `stable_steps + 1` points
per axis. The smallest sum of starting indices wins, with ties in input
order. A truncated grid never yields a recommendation.

For a single monotone numeric axis, `refine_steps` limits midpoint insertions
in the largest remaining above-tolerance jump. For MD, SOEC or coexistence,
`cell_repeat` accepts positive integer triples such as `[[1,1,1],[2,2,2]]`.
Use an intensive observable across sizes. This structural transformation
cannot be exported as a task parameter.

With `reuse_trials = true`, native LJ, EAM, SW, Tersoff and MACE trials can reuse a
completed scalar if its input and package digests match. Interrupted trials
restart. Disable reuse for thermal stiffness, melting and heat plateaus.
With `export_settings = true`, copy the task section from
`*_recommended.in` into a matching input. Check the current JSON report's
`settings_file` before using a file left by a previous run.

Thermal stiffness elements such as `stiffness_matrix.0.0` use their block
intervals. The melting estimate uses the largest distance to an endpoint
of either its bracket or its bootstrap interval. Failed screens stop the
scan. These bounds apply to the specified observables only.

## Paired precision scans

Add `compare_precision = True` to the convergence section above. The
default is false. Use the same key in Python, JSON or MCP, or pass
`--convergence.compare-precision true`. This doubles the trial grid
and requires both model precisions. Each precision uses separate trial
directories and reports. The main convergence JSON contains both scans,
pointwise absolute differences, budgets and recommended_dtype. Set
export_settings to true to write a suggested potential precision and
task section when resolved. Merge the sections with the original model
and structure settings before use.

Use a single fixed ordered axis, no refinement and no secondary axes.
Supported scan tasks include the following examples.

| Task | scan_parameter | observable | Units |
|---|---|---|---|
| soec | strain_range | stiffness_matrix.0.0 | GPa in 3D |
| toec | strain_range | toec_tensor_6x6x6.0.0.0 | GPa in 3D |
| eos | strain_range | b0_gpa | GPa |
| phonon | finite_disp | bands.max | THz |
| relax | force_tol | final_energy | eV per cell |

For each precision apply the stable window rule above. If FP64 is
unresolved no setting is recommended. If both stabilize, compare all
points in the common stable suffix using
$|y_{32}-y_{64}| \le a+r\max(|y_{32}|,|y_{64}|)$.
Recommend FP32 at the start of that suffix only if every comparison
passes. Otherwise use the FP64 plateau. This is a numerical decision
about the selected scalar only. The first acceptable sampled point
may depend on scan direction. See Al and Si examples (local archive `benchmark/d24/README.md`).

## Stopping and budgets

`scan_budget` counts evaluated settings. Preflight also reports a bound on
the number of native trials, including requested replicas. A positive
`max_walltime_s` prevents starting another setting once the scheduling
deadline has passed. An active setting may finish after the deadline.
`stop_when_stable` is an opt-in for compatible single-axis scans and stops
at the first window that meets the supplied tolerance. Untested settings
remain outside the conclusion. A budget-limited scan retains completed
measurements and reports its stop reason. During an acknowledged MCP
cancellation, the saved partial scan retains completed settings.

## Reviewing saved observations

Use `assess_observations` from `canvas.convergence` or the read-only MCP
tool `assess_convergence`. The original `assess_scan` remains available for
a scalar series. Supply the ordered primary `settings` along with
`observations` as one list of independent samples per setting. For a joint
scan, pass `axes` as an ordered mapping of the secondary axes. Observations
follow Cartesian-product order, with the last axis changing fastest.
The recommendation identifies the primary value as `primary`.

Pass the actual stop reason for an incomplete run. A partial joint grid or
a scan ended by its setting or walltime budget does not yield a recommended
setting. Use `minimum_replicas` to enforce the required number of independent
samples. For a single axis, an explicit `target_reached` preserves the
conclusion from an early-stop prefix that actually satisfies the same
window criterion. The report retains the original observations, scope,
criterion, counts and stop reason.

```python
from canvas.convergence import assess_observations

result = assess_observations(
    settings=[0.003, 0.001],
    axes={"num_points": [4, 6]},
    observations=[[3.31], [3.31], [3.32], [3.32]],
    observable="stiffness_matrix.0.0",
    unit="GPa",
    absolute_tolerance=0.05,
    relative_tolerance=0.0,
    stable_steps=1,
)
assert result["recommended"] == {"primary": 0.003, "num_points": 4}
```

Check that the archived observable is comparable across settings.
A converged scalar frequency maximum does not establish dispersion
convergence. Compare signed spectra at matched Cartesian wavevectors
for dispersion-specific tolerances.

## Scientific checks in native scans

Choose one row below and set the task, axis, observable and unit in the
existing convergence section. Retain the material's potential, structure,
boundary conditions and task options. No new input keys are required.

| scan_task | scan_parameter | Example observable | observable_unit |
|---|---|---|---|
| phonon | supercell_matrix | bands.max | THz |
| qha | strain_range or num_volumes | alpha_l.max | 1/K |
| anharmonic | qpoint_mesh | kappa_tensors.0.0.0 | W/m/K |
| anharmonic | pair_cutoff or triplet_cutoff | kappa_tensors.0.0.0 | W/m/K |

For example, keep the existing system and potential sections and replace the
scan section with the following to compare three harmonic supercells.

```ini
[convergence]
scan_task = phonon
scan_parameter = supercell_matrix
scan_values = [4, 5, 6]
observable = bands.max
observable_unit = THz
absolute_tolerance = 0.05
relative_tolerance = 0.0
stable_steps = 2
```

The scalar criterion still applies. Additional checks use every pair in
the candidate window with other scanned parameters fixed. A joint scan
checks each listed axis on the selected rectangle. A failed check vetoes
early stopping and export for that window. A single-axis scan may select a
later plateau only if it also satisfies the scalar criterion. Read
`scalar_status`, `convergence_checks` and the final `status` in
`*_convergence.json`. Each axis records the number of comparisons and
zero-based row indices for a failing pair or the final pair when all pass.
`insufficient_data` includes mismatched grids and too few settings. A
single interval cannot establish the default two-interval plateau.

- **Phonons.** Increase supercell multiplicity in a consistent shape series.
  Keep the primitive basis and q path fixed. The maximum shift of ordered,
  signed frequencies must be at most 0.05 THz at matched fractional points.
  Changing the count of imaginary modes, an unstable native result or
  rereading a fixed IFC2 archive blocks a recommendation. This tests spectra,
  without establishing eigenvector continuity.
- **QHA.** Compare linear expansion and heat capacity on the same temperature
  grid. Limits are 1e-6 K⁻¹ and 0.20 J mol-atom⁻¹ K⁻¹. Changing only the
  number of volumes tests sampling density. Vary the strain range to test
  coverage. Inspect the separate zero-pressure endpoint check in the
  [QHA report](../qha/README.md).
- **Transport.** Enable `calculate_scattering` and fix temperatures, solver,
  harmonic IFCs and broadening. Refine the mesh without coarsening any axis.
  Scan each cutoff separately at fixed mesh. A change in sampled pair count
  or triplet support is required. Increasing a radius inside one shell does
  not supply new evidence. Check periodic image ambiguity separately.
  At each temperature, compare the Frobenius norm of the tensor change
  relative to the earlier norm and each diagonal change relative to its
  earlier magnitude. A 5% limit screens sensitivity only. An all-zero
  reference or growth from a zero diagonal gives no relative estimate.
  Inspect `unchecked_axes` before interpreting a mesh recommendation.

A native run collects profiles as it goes. Reuse verifies the scalar and the
profile together. Archived scalar calls to `assess_scan` and
`assess_observations` retain their original scope. They cannot verify
unrecorded spectra, temperature curves or conductivity tensors.

### Displacement and linewidth sensitivity

For phonons, scan `finite_disp` in Å at fixed supercell and path.
Use fresh displacements at each setting. The same signed-spectrum and
stability requirements apply as for a supercell scan. For Gaussian
transport integration, change `smearing_width` at fixed mesh and IFCs.
Use the existing 5% diagonal and tensor screens. A single compatible
pair is a sensitivity result. The scan still requires the configured
number of stable steps. Inspect the
[quality fields](../io/README.md#reading-scientific-quality-checks)
for axes that have no independent comparison.

## Reviewing saved evidence

Read `next_step` after a scan. Proposals have `execute=False` and
carry the triggering evidence. Check `unchecked_axes` even after a plateau.
A joint scan records missing Cartesian combinations, fixed-background spans
and mixed differences $f_{11}-f_{10}-f_{01}+f_{00}$ in the observable's
unit. These describe interactions without changing the original stability
window. In Python, `displacement_cost(2, 343)` from
`canvas.convergence.resources` estimates 686 atoms and 12 central force
calls. Timing and memory require calibration. `budget_preview` reads a
reservation snapshot without modifying it.

## Planning without launching a force calculation

[scan_plan](guide.py) expands a native ladder on the periodic axes and
keeps explicit settings separate from the trial list. For a direct cutoff
r and reciprocal face spacing h, the diagonal repetition floor is
floor(2r/h)+1. This is only a cell-size screen. A scalar plateau can still
require a larger cell or confirmation of the derivative branch.
Observations are ordered lists of independent replica values per setting.
Use the standard convergence task for execution. [Example](../../examples/analysis_controls/scan_plan/README.md)
