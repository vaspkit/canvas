# Nudged elastic band

Estimate forward and reverse barriers along a discrete minimum-energy path.

## Fixed-cell restarts

A new fixed-cell checkpoint stores the optimizer's Cartesian band in Å
alongside fractional structures and cached forces. Resume in the original
calculation directory with the same inputs and `canvas --run task.json --resume`.
The reader checks that both representations describe the same path. Older
files without the Cartesian field remain readable. Reconstructing their
coordinates from fractional positions may change the last bits of a sensitive
quasi-Newton trajectory.

## Solid-state NEB

Use the [2D slab](../../examples/neb_Ar_2D/README.md) or
[3D crystal](../../examples/neb_Ar_3D/README.md) input pair with
`canvas --run task.in` or `canvas --run task.json`. Set `variable_cell = true`
in the NEB section to enable joint cell and atom optimization. Both modes
use `NEBEngine` and `NEBResult`. The default remains fixed-cell NEB.

| NEB option | Default | Meaning |
|---|---|---|
| variable_cell | false | Enable a solid-state band |
| target_pressure | 0 | Bulk pressure in GPa, positive in compression |
| stress_tol | 0.01 | Bulk projected log-strain residual in GPa |
| in_plane_stress_tol | 0.01 | Slab projected residual in N/m |
| max_strain_step | 0.02 | Maximum log-strain increment in Frobenius norm |

Supply relaxed endpoints with corresponding lattice rows, atom order and
periodicity. Select this correspondence explicitly when several mechanisms
are possible. Use a potential with energy-consistent forces and tensile
stress. Both endpoints stay fixed. Slabs require a common vacuum height
and a vacuum vector perpendicular to the layer. Only in-plane strains are
active. Atomic motion may include layer-normal displacements. Use zero
external pressure for slabs. The atomic TS vibration option requires a
fixed cell.

Following the joint projection idea of [Sheppard et al.](https://doi.org/10.1063/1.3684549),
CANVAS uses a **fixed reference metric**. For row lattice L0, remove the
rigid rotation of the final lattice by left polar decomposition and write
L = L0 exp(S). Interpolate unwrapped X = f L0 and symmetric log strain S.
Use the ordinary Euclidean norm on (X, J Mandel(S)), where
J = sqrt(N) (M0/N)^(1/d), M0 is the reference area or volume, and d is
the periodic dimension. This choice defines the path and can differ from
other SSNEB metrics. Frozen components apply to X, so frozen sites follow
affine strain. IDPP fits target pair distances at each interpolated cell.

At bulk pressure P use H = E + PV for tangent selection, climbing and plots.
The driving forces are minus the derivatives in the reference metric.
Convergence requires both projected atomic and cell forces including spring
imbalance to pass. The cell criterion is the maximum absolute principal
projected log-strain derivative per current volume or slab area. With
climbing enabled the peak must be an active interior climbing image.
Check the reported convergence flag before using any barrier.

The MEP table and original energy fields retain E in eV per simulation cell.
Read `forward_enthalpy_barrier` and `reverse_enthalpy_barrier` for pressure
calculations. The additional `*_cell.dat` contains path distance, box volume,
H, cell residual (undefined at fixed endpoints), and the nine Cartesian
stress components in row order. Slab box volumes include vacuum.
The ExtXYZ trajectory stores each cell. To resume an interruption use the
same inputs and `--resume` with the matching checkpoint.

## Independent image evaluation

The defaults `num_workers = 1` and `inference_batch = 1` perform a
sequential evaluation. Under `[execution]`, use `num_workers = 2` for two
CPU workers and optionally `inference_batch = 2` for at most two structures
per batch. Endpoints remain separate. Each iteration collects all active
images in band order before selecting climbers, projecting forces, moving
the band or inserting images. SSNEB requires stress for every evaluated cell.

The same worker pool can evaluate central-difference Hessian probes,
including generalized SSNEB displacements. The legacy `vibration_workers`
setting remains available for fixed-cell Hessians. Leave it at one when
using image workers. A migration campaign with multiple independent path
workers must keep both inner counts at one.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/neb_H3/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/neb_H3/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/neb_H3
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task neb --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("neb", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Path optimization — Endpoints, Image band, NEB forces, Barrier estimates](figures/neb.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Mapped endpoints] --> B[Interpolate once]
    B --> C[Evaluate current images]
    C --> D[Construct band forces and optional climbing force]
    D --> E{Converged?}
    E -->|Yes| F[Report barriers]
    E -->|No| G{Steps remaining?}
    G -->|Yes| H[Update images]
    H --> C
    G -->|No| I[Flag unconverged path]
```

</details>

$$
F_i^{\rm NEB}=-\nabla E_i|_\perp+F_i^{\rm spring}|_\parallel,\quad E_a=\max_i E_i-E_{\rm initial}
$$

The ordinary NEB projection is shown. A climbing image reverses the physical parallel force and drops the spring. Read barriers in eV.

Verify atom ordering, endpoint stability, image count and projected force convergence. Check the saddle separately.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `neb` | Prefix prepended to generated path movie files, tables, reports, and energy profiles.  |
| `final_structure` | object | `POSCAR_FS` | Path to target final equilibrium structure file (POSCAR/CIF) or in-memory Structure object.  |
| `image_count` | int | `7` | Total number of intermediate discretized transition path replica images.  |
| `use_mic` | bool | `True` | Enforce Minimum Image Convention (MIC) across periodic boundary conditions.  |
| `interp_method` | str | `idpp` | Initial path interpolation algorithm: 'idpp' (Image-Dependent Pair Potential) or 'linear'. idpp / linear |
| `idpp_max_iters` | int | `300` | Maximum iterations for Image-Dependent Pair Potential optimization. [Active only when interp_method='idpp'].  |
| `idpp_step_size` | float | `0.05` | Legacy IDPP option accepted for compatibility. Current L-BFGS-B interpolation manages its own step length.  |
| `idpp_tol` | float | `0.0001` | Gradient convergence tolerance for IDPP pair distance matching. [Active only when interp_method='idpp'].  |
| `spring_constant` | float | `5.0` | Inter-image elastic spring force constant in eV/Angstrom^2.  |
| `adaptive_springs` | bool | `True` | Dynamically scale spring constants based on image energy relative to the barrier peak.  |
| `spring_k_min` | float | `2.5` | Lower bound for variable spring constants (eV/Angstrom^2). [Active only when adaptive_springs=True].  |
| `spring_k_max` | float | `7.5` | Upper bound for variable spring constants (eV/Angstrom^2). [Active only when adaptive_springs=True].  |
| `climb_image` | bool | `True` | Engage Climbing-Image NEB (CI-NEB) to rigorously converge the highest-energy image onto the saddle point.  |
| `climb_threshold` | float | `0.2` | Max perpendicular force threshold (eV/Angstrom) required to trigger climbing mode. [Active only when climb_image=True].  |
| `climb_min_iters` | int | `15` | Minimum warmup iterations before allowing fallback climbing mode activation. [Active only when climb_image=True].  |
| `optimizer_type` | str | `fire` | Path minimization algorithm: 'fire' (Fast Inertial Relaxation Engine) or 'quickmin' (damped velocity projection). fire / quickmin |
| `force_tol` | float | `0.03` | Perpendicular atomic force convergence threshold for band images in eV/Angstrom.  |
| `max_iters` | int | `300` | Maximum relaxation optimizer iterations permitted for band convergence.  |
| `max_step` | float | `0.1` | Maximum displacement cap (Angstrom) per atom per optimizer integration step.  |
| `dt_init` | float | `0.1` | Initial integration time step for FIRE/QuickMin optimizer.  |
| `dt_max` | float | `0.4` | Maximum integration time step ceiling for FIRE optimizer. [Active only when optimizer_type='fire'].  |
| `dt_min` | float | `0.005` | Minimum integration time step floor for FIRE optimizer. [Active only when optimizer_type='fire'].  |
| `select_atoms` | str | `None` | Declarative AtomSelector expression (1-based ranges/indices/elements; ',' union, ';' multi-group) specifying mobile/active atoms along the NEB pathway (unselected atoms remain frozen).  |
| `select_species` | str | `None` | Specific chemical element species expression (e.g., 'Li, O') for selective NEB relaxation.  |
| `select_x_range` | str | `None` | Real-space Cartesian X coordinate interval 'x_min, x_max' (Angstroms) for active NEB atoms.  |
| `select_y_range` | str | `None` | Real-space Cartesian Y coordinate interval 'y_min, y_max' (Angstroms) for active NEB atoms.  |
| `select_z_range` | str | `None` | Real-space Cartesian Z coordinate interval 'z_min, z_max' (Angstroms) for active NEB atoms.  |
| `resume_calc` | bool | `False` | Resume interrupted NEB band optimization from local checkpoint.json.  |
| `run_vibrational` | bool | `False` | Execute finite-difference normal-mode frequency & HTST kinetics analysis on the converged TS.  |
| `vib_step_size` | float | `0.005` | Finite-difference Cartesian step size (Angstrom) for Hessian construction. [Active only when run_vibrational=True].  |
| `freq_cutoff_thz` | float | `0.15` | Frequency threshold (THz) for filtering acoustic/translational modes and auditing imaginary saddle modes.  |
| `spline_method` | str | `hermite` | Spline interpolation algorithm for MEP visualization: 'hermite' (force-guided) or 'pchip' (monotonic). hermite / pchip |
| `print_interval` | int | `1` | Stdout progress report cadence in optimizer iterations.  |
| `output_report` | str | `None` | Custom destination path for the formatted 80-column NEB diagnostic summary report.  |
| `output_plot` | str | `None` | Custom destination path for the primary publication MEP figure (.pdf/.png).  |

Shared controls are listed by `canvas --task neb --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/07_neb.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

### Automatic figures

Passing `auto_plot=False` to the engine suppresses its automatic figures
and keeps numerical exports. The convergence driver uses this setting
for individual trials. The default still generates figures. Explicit
plotting remains available.

### Endpoint boundary flags

For a final POSCAR, CONTCAR or .vasp file, the initial structure supplies
the periodic axes because the file format has no PBC flags. Set
`system.lattice_dim = '0D'` and `use_mic = false` for isolated molecules.
An explicit final structure or ExtXYZ file must match the initial PBC.

### Optional endpoint preparation and saddle validation

Use the same keys in the INI `[neb]` section, JSON `neb` object or
`NEBEngine` options. Mapping defaults to `input` and checks and relaxation
default to false. Input order is important for vacancy hops, permutations
and switching between symmetry-related domains.

| Option | Behavior when enabled |
|---|---|
| `atom_mapping = 'auto'` | Match each element separately by minimum total squared displacement in the initial lattice. Respect `use_mic` and preserve the origin. |
| `cell_mapping = 'auto'` | Search orientation-preserving integer changes of periodic basis in 2D or 3D. Keep the open vector unchanged. |
| `auto_relax = true` | Relax both endpoints and check stationarity before interpolation. Use the existing force and stress tolerances and a separate `max_iters` budget per endpoint. |
| `check_endpoints = true` | Reject nonstationary endpoints without relaxing them unless `auto_relax` is enabled. |
| `check_initial_path = true` | Reject contacts below `min_distance_ratio` (default 0.7) times the smaller endpoint minimum distance. Include periodic self images. |
| `check_saddle = true` | Check both minima and the climbing image of a variable-cell band. Write `<prefix>_curvature.json`. |

The cell search includes the supplied basis and index-one candidates
within a principal log-stretch bound of 0.5. It limits enumeration to
two million budget units. Rank by the norm of the principal log strains,
then atomic shuffle and proximity to the input basis. Fixed-cell NEB
still requires matching lattices. Inspect the integer row map and
zero-based final atom indices in `result.preparation` or the report.
The search may change a mechanism. A zero-length match is rejected.
Supply the intended correspondence explicitly for such paths.

Fixed-cell relaxation moves mobile coordinates only. SSNEB relaxes
mobile coordinates and the bulk cell or the xy slab plane. Other slab
axis orderings require manually prepared endpoints for this step.
A band checkpoint stores the relaxed endpoints. Resume with the same
input paths and implementation. The discrete contact check covers the
initial images only and does not certify continuous clearance.

For `check_saddle`, use `variable_cell = true` and `climb_image = true`.
The central difference uses `vib_step_size` in Å along normalized joint
coordinates. For each stationary point, evaluate two forces and stresses
per active direction, removing translations on fully free axes and
excluding inactive cell modes. The eigenvalues of the symmetrized
enthalpy Hessian are curvatures in eV/Å², not frequencies. The absolute
eigenvalues must exceed both `curvature_tol` (default 1e-4 eV/Å²) and
the spectral norm of the antisymmetric difference H minus H transpose.
The `first_order` status requires stationarity, convergence, a highest
interior climbing image and negative counts of 0, 1 and 0. Inspect
`result.saddle_check` separately from band convergence. This local
test covers only the allowed degrees of freedom in the simulation cell.

## Adaptive refinement and multiple peaks

In a fresh copy of [the 2D Ar example](../../examples/neb_Ar_2D/README.md),
append the following to the existing `[neb]` section and run
`canvas --run task.in`. For JSON use the same names in `neb`. For Python
pass the options to `NEBEngine`. The example already sets `image_count = 3`.

```ini
auto_neb = true
max_images = 5
space_energy_ratio = 0.5
saddle_prominence = 0.0
```

Check convergence and the final count in the report. This example should
finish with seven images including endpoints and a barrier near 0.27641 eV
per two-site cell. The output prefix depends on the entry point. Inspect
`<prefix>_autoneb.json` for split history and local barriers, and
`<prefix>_mep.pdf` for the peak markers when plotting is enabled.

| NEB option | Default | Meaning |
|---|---:|---|
| auto_neb | false | Enable full-band adaptive refinement. Alias `autoneb`. |
| image_count | 7 | Initial number of interior images. |
| max_images | 11 | Target number of interior images. Must exceed image_count in adaptive mode. |
| space_energy_ratio | 0.5 | Nonnegative threshold. Zero always selects the longest segment. |
| saddle_prominence | 0 | Nonnegative minimum peak prominence in eV per cell. |

The algorithm follows the gap criterion of
[Kolsbjerg et al.](https://doi.org/10.1063/1.4961868) as implemented in
[ASE AutoNEB](https://docs.ase-lib.org/ase/neb.html).
Unlike ASE's selectable simultaneous window, CANVAS optimizes the full
band at every stage. Both counts above **exclude** endpoints. With N
initial and M target interior images the maximum number of stages is
M − N + 1. Each has its own `max_iters` budget. A failed stage stops
refinement. Intermediate stages do not climb. The last stage honors
`climb_image` and the existing climbing gate. The adaptive force check
includes spring imbalance, including on straight paths.

Let u be the profile shifted by its minimum and divided by its range.
Use E for fixed cells and H = E + PV for SSNEB. The geometric score is
the longest segment divided by the endpoint chord in unwrapped coordinates.
Use the total path length when the chord vanishes. The energy score is
max |Δ(u²)| / 2, zero for a flat profile. If the geometric score exceeds
`space_energy_ratio` times the energy score, bisect the longest segment.
Otherwise bisect the segment of highest energy score. Ties select the
first index. Fixed cells use active Cartesian minimum-image displacements
when MIC is enabled. SSNEB uses joint scaled strain and atom coordinates.
The initial interpolator can be IDPP. Subsequent insertions use the
metric midpoint. Two children each receive twice the parent spring
multiplier, retaining the series stiffness. Each new stage resets the
optimizer. Resume with unchanged parameters and paths. The checkpoint
stores the split history needed to reconstruct the spring weights.

Use `result.find_saddles(prominence=0.01)` on any existing NEBResult to
rescan the discrete energy or enthalpy array without running the potential.
For AutoNEB, `result.insertions` and `result.saddle_candidates` hold the
run records. Indices are zero-based, and a split's left index refers to
the band immediately before insertion. An exact plateau counts once,
using its lower central index. Each retained peak is paired with the
lowest image on each side up to the next retained peak or endpoint.
The forward and reverse local barriers are relative to those two minima.
The original global barrier fields retain their endpoint convention.

A candidate is a sampled maximum. Only the principal climbing image can
receive the existing SSNEB first-order curvature certification. Neither
a smooth plot nor automatic insertion guarantees detection of a narrow
barrier between images. Inspect the actual structures and refine individual
subpaths before interpreting secondary peaks as transition states.

Cross-validation and reproduction (local archive `benchmark/autoneb/README.md`)

## Multiple climbing images and reversible rates

For a reproducible two-step demonstration follow the
analytic benchmark (local archive `benchmark/multici/README.md`). To refine a
resolved path in an existing deck, set the following in `[neb]` or
use the same keys in JSON `neb` or Python `NEBEngine`.

```ini
climb_image = true
multi_ci = true
rate_temperatures = [300, 600]
```

The default is `multi_ci = false` and an empty temperature list.
Omit temperatures to perform only refinement and curvature checks.
Use positive, distinct temperatures in K. Multi-CI includes its own
Hessian check. The legacy single-TS `run_vibrational` option is separate
and is not required. The above options also work with `auto_neb = true`.
Use enough images to distinguish each peak from both neighbors.

**Algorithm.** Equilibrate the ordinary band, including AutoNEB splits
if requested. Identify peaks on E or H above the requested prominence.
Require terminal minima and reject ambiguous plateaus. Lock the ordered
indices for the refinement stage. Each selected image climbs with
F minus twice its tangent component. A shared intermediate minimum
descends with the full force, while other images retain projected NEB
forces and springs. These segments are optimized simultaneously in the
original band metric. No independent interpolation replaces the path.
Each stage uses the existing iteration budget. Checkpoints retain the
selected indices and optimizer state. On resume use the same input paths.

**Validation.** Inspect both `result.is_converged` and
`result.multi_ci["status"]`. The former tests the optimizer. The latter
requires unchanged peak and basin ordering and stationary points with
resolved Hessian indices 0,1,0 for every segment. Shared minima are
differentiated once. The check uses active coordinates and removes
unrestricted translations. Free rigid rotations in isolated molecules
may remain unresolved. As with single-image validation, neither
sampling nor curvature proves global path optimality. The original
`transition_state` remains the principal climbing image. Retrieve other
structures using `result.path_structures[step["image"]]`.

**Output.** Read `<prefix>_segments.json` for zero-based image indices,
curvatures in eV/Å², stationarity, local barriers and temperature rows.
`vibrational_free_eV` is ordered left minimum, saddle, right minimum.
The dimensionless natural logarithms use rates expressed in s⁻¹.
Rates outside floating-point range have a null linear value. For
nonstationary or unresolved steps no rate is inferred.

**Rate model.** For each stable quantum ε = hν use
F_vib = Σ[ε/2 + kBT log(1 − exp(−ε/kBT))].
For each direction, k = (kBT/h) exp[−(ΔH + ΔF_vib)/(kBT)].
Substitute ΔE at fixed cell. Only the single unstable saddle mode is
excluded. Transmission and path degeneracy are one. For SSNEB the
stationarity test includes strain. Harmonic frequencies use the
mass-weighted atomic block at each fixed stationary cell. A strain-only
instability has no atomic reaction frequency. Such a step can pass
the joint curvature test but has no rate. Check `rates_available` when
requesting rates. This is a clamped-cell approximation, not a dynamical
model of cell inertia or a finite-temperature free-energy path.

**Kinetic Monte Carlo.** Draw one event on the verified linear network
using the existing log-rate Gillespie sampler.

```python
import numpy as np

rng = np.random.default_rng(42)
state = result.multi_ci["steps"][0]["left_minimum"]
next_state, dt_seconds = result.sample_kmc(state, 300, rng)
```

State identifiers are minimum image indices. Each internal minimum has
two outgoing events. Missing rates and unverified paths are rejected.
The sampler does not infer lattice occupation changes or generate a
bulk diffusion network. The existing MC vacancy model remains separate.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Inspect `diagnostic("neb", vars(result))`. Consecutive reaction coordinates
must increase. Compare the largest internal atomic force norm with `fmax`
in eV/Å using the appropriate perpendicular or climbing projection. For
multi-image climbing or adaptive paths also supply the actual run parameters
to the quality assessment. A resolved projected Hessian is needed to assess
saddle order. Only compare `previous_barrier_ev` with the same endpoints
and constraints, using a predeclared `barrier_limit_ev`.

## Exporting an elementary kinetic event

Use a converged fixed-cell path with `downhill_check=true`. Inspect
`steps[i].event` in the curvature report or multi-CI segments JSON.
Each event stores the two labelled minima, the saddle, integer image shifts,
displacements in Å, PBC, constraints, active vibrational space and masses.
A rate table requires the corresponding validated spectra and requested
temperatures. Each explicit channel has degeneracy one. The barriers obey
$E_f^\ddagger-E_r^\ddagger=E_B-E_A$ in eV.

For a separately calculated reverse path, call
`canvas.neb.kinetics.verify_reverse_event(event, reverse)`. It checks the
same saddle, swapped endpoints, constrained spaces, winding and energies.
Match the potential, settings and temperature separately before reusing
rates. The event checks do not establish image-count convergence.

### Pressure series

Use `canvas.neb.kinetics.activation_volume` on at least three increasing
hydrostatic pressures in GPa. Provide matched elementary events and
independently computed `free_energy` or `static_enthalpy` barriers in eV.
The fit gives $\partial\Delta G^\ddagger/\partial P$ in Å³, or its
static enthalpy approximation, together with adjacent slopes and residuals.
The routine checks mapping, constraints, winding and fractional continuity
at the caller's tolerance. Verify the pressure boundary conditions, phase,
temperature and saddle branch independently before differentiating.

The EAM Al example of a pressure series uses a vacancy bridge along
[011] at −0.3, 0 and +0.3 GPa. At each pressure minimize E + PV separately
for the starting vacancy and the bridge at fixed cubic shape. Compare
the fitted slope to the independent midpoint volume jump. The latter
uses a local derivative limit, while the former averages over the sampled
range. Inspect the deviatoric stress explicitly whenever cell shape is
constrained.

## Optional risk monitoring

The [shared monitoring controls](../validation/README.md#online-risk-monitoring)
apply to every image including endpoints in fixed-cell NEB and SSNEB.
Set `risk_action = pause` and `risk_reference = training.extxyz` in
`[neb]` to check each evaluated band before the optimizer update.
The default is off. Inspect `<prefix>_risk/`, change the action to `warn`
after review and use `canvas --run task.json --resume` in the same
directory. Keep both endpoints, potential, thresholds and reference data
identical. Reusing `pause` checks the same trigger again.

The default `checkpoint_file` is `checkpoint.json`. Fixed-cell recovery
continues from the number of completed updates. SSNEB reevaluates the
saved generalized coordinates at the interrupted iteration, including
cell stress, before advancing. Both restore the optimizer state.

[Online deployment checks](../validation/README.md#online-deployment-checks)
track each path image separately. On pause, fixed-cell NEB stores the
preceding completed step and SSNEB stores the step to evaluate again.
Keep the original band and optimizer state together.
