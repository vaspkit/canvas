# Ideal tensile response

Load a crystal incrementally and extract its stress response.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/tensile_Al/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/tensile_Al/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/tensile_Al
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task tensile --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("tensile", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Tensile loading — Loading axis, Trial cell, Stress curve, Ideal strength](figures/tensile.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Reference and loading axis] --> B[Increment strain]
    B --> C[Apply selected relaxation constraints]
    C --> D[Record accepted stress and strain]
    D -->|Continue| B
    D -->|Done| E[Stress curve and sampled peak]
```

</details>

$$
\epsilon_i=(L_i-L_{i,0})/L_{i,0},\qquad
\tau_i=(A\boldsymbol\sigma A^{-1})_{ii}.
$$

For extension, each axis selects a row of the lattice matrix $A$.
The curve reports engineering extension and the stress conjugate to
logarithmic length, averaged over the loaded rows. For orthogonal rows
$\tau_i$ equals the normal stress along that row. For a skew lattice,
scaling a row at fixed angles can also involve shear. The
60° Si test (local archive `benchmark/vasp/results/tensile_skew_Si/README.md`)
checks this distinction. Shear scans retain their separate convention.

The [Al VASP test](../../examples/soec_Al_vasp/README.md) fixes transverse
lengths. Its axial slope depends on that constraint and the fitting window.
Young's modulus requires lateral stress relaxation. The report marks the
Poisson ratio unavailable for clamped and shear scans. The 3D report
requires at least two distinct strain values up to 1.5% to label a
small-strain slope. Larger steps can still resolve a sampled peak.

The [nonlinear Al test](../../examples/nonlinear_Al_vasp/README.md)
distinguishes the peak on a constrained stress curve from loss of
stability against a displacement.

### Native transverse relaxation

For uniaxial or biaxial loading, the default solver minimizes the energy
over mobile fractional coordinates and transverse log lengths together.
By default the loading vectors, nonperiodic vectors and angles remain fixed. Shear,
clamped loading and cases without free transverse axes bypass this solver.

```ini
[TENSILE]
relax_transverse = true
transverse_method = joint_lbfgs
force_tol = 0.001
transverse_stress_tol = 0.05
max_iters = 250
max_trans_cycles = 20
```

These force and stress tolerances reproduce the black phosphorus check.
The default force tolerance is 0.0001 eV/Å. Select `nested_bfgs` to use
the previous alternating method directly. Use the same field in the JSON
tensile section and Python parameters, or pass `--transverse-method`
on the task CLI.

For a row-vector lattice $A$, fractional coordinates $S$, Cartesian
positions $R=S A$, tensile-positive Cartesian stress $\sigma$ and
Cartesian forces $F$, the unscaled derivatives are

$$
q_i=\ln(L_i/L_{i,0}),\qquad
\frac{\partial E}{\partial q_i}=V(A\sigma A^{-1})_{ii},\qquad
\frac{\partial E}{\partial S}=-F A^\mathsf{T}.
$$

Here $V$ is the current cell volume in Å³, stress is in eV/Å³ and $L_{i,0}$
is the starting length of this load step. Fixed fractional components
follow the affine cell deformation. For skew cells both methods use the
stress conjugate to row scaling. This agrees with the Cartesian normal
component for an axis-aligned diagonal cell. It does not impose zero shear.

**Joint L-BFGS.** Displacement and log-length variables are scaled using
initial diagonal stiffness estimates of 10 eV/Å² and 100 GPa. These scales
condition the search and do not change the energy. The solver keeps up to
ten curvature pairs and uses an Armijo line search. It limits the proposed
log-length change to 0.03 and nonaffine motion at the current cell to
0.20 Å. A point is accepted as converged only when both the maximum
projected atomic force and maximum absolute transverse stress are below
their respective tolerances. Individual line-search trials need not be
ionically equilibrated.

For a trial that fails Armijo decrease, joint L-BFGS can finish only if
both physical tolerances are already met and the energy increase is at
most the smaller of 1e-6 eV per cell and the predicted linear decrease
along that trial step. This handles small energy fluctuations near
stationarity. No such step advances a continuing search. See the
triclinic Si benchmark (local archive `benchmark/vasp/results/tensile_triclinic_Si/README.md`)
for a case with two inequivalent transverse directions.

**Nested inverse BFGS.** If the joint iteration exhausts its budget or
stops without meeting both tolerances, a message identifies the reason.
The nested solver starts from the last accepted structure. Failures in
the potential or electronic calculation propagate to the caller.
The nested method relaxes ions after each lattice change, including the
last. Its initial inverse stiffness in inverse GPa is

$$
H_0=(\mathrm{transverse\_damping}/\mathrm{effective\_modulus})I.
$$

It updates free log lengths and any enabled shear components, with a maximum component of 0.005
initially and 0.015 after a positive-curvature inverse BFGS update.
In multiple dimensions a positive first secant rescales the starting
inverse stiffness by replacing its diagonal with the ratio of the
step–gradient-change dot product to the squared gradient-change norm.
A worsening overshoot is bisected. A nonconverged point raises an error.

Within a strain point, adjacent ionic solves share up to ten positive
L-BFGS curvature pairs in a common scaled fractional basis. Each pair
comes from two evaluations at the same cell. Rejected cell steps clear
this history. A failed inherited line search can restart from an empty
history within the iteration budget. Forces and stresses are evaluated
at the current geometry. See the Si comparison (local archive `benchmark/vasp/results/tensile_fallback_Si/README.md`).
The nested iteration uses up to `max_trans_cycles` cell updates and
`max_iters` iterations for each ionic solve. By default the joint method
also uses `max_iters`. To exercise the fallback on a nontrivial step,
set only `joint_max_iters = 1` and leave the ionic budget unchanged.
A point that already satisfies both criteria will still finish directly.

### Free shear under fixed uniaxial extension

For a fully periodic 3D crystal, add the following to the tensile section.
Choose x, y or z for the first, second or third lattice vector.

```ini
[TENSILE]
deformation_mode = x
relax_transverse = true
relax_shear = true
transverse_method = joint_lbfgs
force_tol = 0.001
transverse_stress_tol = 0.05
```

The equivalent task option is `--relax-shear true`. In JSON, set
`"relax_shear": true` under `tensile`. Python uses the same key.
The default is false. An imposed shear scan, biaxial or triaxial loading,
a nonperiodic direction, or locked transverse lengths are incompatible
with this option.

Let $Q$ have orthonormal rows. The first follows the loaded vector,
the second follows the perpendicular projection of the first remaining
row, and the third completes a right-handed frame. Starting from the
strained trial cell $A_*$, parameterize the relaxed lattice by

$$
A=A_*Q^\mathsf{T}TQ,\qquad
T=\begin{pmatrix}
1&0&0\\
s_1&e^{q_1}&0\\
s_2&s_3&e^{q_2}
\end{pmatrix}.
$$

The first row of $T$ fixes the entire loading vector. The triangular form
removes rigid rotation about it and keeps the determinant positive. The
remaining two logarithmic stretches and three shears are optimized
together with the mobile fractional coordinates. For row vectors the
energy derivative is

$$
\frac{\partial E}{\partial T}
=V T^{-\mathsf{T}}Q\sigma Q^\mathsf{T}.
$$

Multiply the two free diagonal derivatives by their respective diagonal
entries for differentiation with respect to log stretch. Check convergence
using the actual stress in the loading frame. Both transverse normal
stresses and all three shear stresses must individually be below
`transverse_stress_tol` in magnitude, in addition to the force criterion.
The nested fallback preserves the same five free components.

The curve reports the axial Cauchy stress along the fixed unit direction.
In this mode columns 6 and 7 measure the engineering strains of the two
initially perpendicular material lines in the relaxed zero-step frame.
Their lengths are computed after deformation, including the effects of
shear. The scalar Poisson estimate, when available, uses the first of these
directions. The loaded length stays fixed at step zero, so residual axial
stress can remain. Compare the three Si runs (local archive `benchmark/vasp/results/tensile_shear_Si/README.md`).

The black phosphorus comparison (local archive `benchmark/vasp/results/tensile_coupled_P/joint2`)
checks unequal transverse strains and internal motion against independent
simultaneous force and stress roots. The Al study (local archive `benchmark/vasp/results/tensile_stability_Al/native`)
used the nested algorithm and equivalent transverse axes. Start a fresh
calculation when changing algorithms or switching implementation versions.

### Stress-drop stopping rule

With the default settings a 3D sweep stops when the previous peak exceeds
2 GPa and the current stress falls strictly below 40% of that peak.
The triggering sample is retained. The ratio is the remaining fraction,
so 0.40 corresponds to a drop greater than 60%. Set
`stop_on_stress_drop = false` to follow the constrained branch to
`max_strain` even after a drop. Stability flags remain independent.

This numerical guard does not determine the failure strain. Resuming
a completed sweep retains the original endpoint, including an early stop.

Refine steps near the peak. Exclude unconverged steps and distinguish ideal strength from fracture toughness.

## Fixed-cell stability during loading

Add these settings to the tensile section of a loading input to sample
Gamma and one zone-boundary point along the first reciprocal vector.

~~~ini
[tensile]
stability_check = phonon
stability_supercell = 2 1 1
stability_interval = 1
stability_displacement = 0.01
stability_imag_tol = 0.05
~~~

Use `gamma` to work in the strained input cell alone. Both modes use the
relaxed geometry at that step and hold its lattice fixed during the test.
The phonon finite-displacement runner evaluates paired forces for each
Cartesian direction (6N evaluations per sampled step for N input sites).
The reciprocal acoustic sum rule preserves the commensurate nonzero
Fourier blocks after pair symmetrization. The solver uses the loaded
cell's reciprocal vectors. For repetitions (n1,n2,n3), the fractional
q coordinates are i/n1, j/n2, k/n3 with indices starting at zero and
ending one short of each repetition count. A larger grid increases the
number of atoms in every force evaluation. With VASP the electronic
KPOINTS file is shared by both cell sizes.

The Cartesian Gamma Hessian is recovered from the mass-weighted
dynamical matrix as H = sqrt(M) D(0) sqrt(M). Restrict the motion to
mobile Cartesian components. Project allowed rigid translations out
using uniform vectors for H and square-root mass weights for D.
This preserves negative internal eigenvalues. The lowest curvature
and frequency may correspond to different modes for unequal masses.

Inspect `<prefix>_<axis>_stability.dat` or the matching `TensileResult.stability`
array. Columns give step, engineering strain, minimum internal Gamma
curvature (eV/Angstrom^2), minimum Gamma frequency (THz), minimum nonzero-q
frequency (THz), its three fractional q coordinates and the instability
flag. Negative frequencies represent imaginary modes. A flag of 1 means
at least one sampled frequency falls strictly below minus the tolerance.
Missing entries use NaN (null in full JSON). A single free atom has no
internal Gamma modes. A Gamma-only check then has no verdict.

The zero step, interval multiples and actual endpoint are sampled.
A flag leaves the stress-drop stop and strain schedule unchanged.
The first flagged sample bounds what was observed on this path.
Unsampled wave vectors, cell instabilities and fracture require separate
checks. See the [Al folding test](../../examples/tensile_stability_Al_vasp/README.md).
Keep the step-specific displacement checkpoints beside the tensile checkpoint
for recovery. Use a fresh directory for each input.

### Stability plots

With automatic plotting enabled, the default PDF export adds the following
files for available stability data. The same plots are produced by
`result.plot("run_x.pdf")` using the result already in memory.

| Suffix | Interpretation |
|---|---|
| `_min_hessian.pdf` | Minimum internal Gamma Hessian eigenvalue in eV/Angstrom². A red ring marks the first strictly negative sample. |
| `_min_frequency.pdf` | Signed minimum frequencies in THz for Gamma and, if sampled, finite q. The dashed line shows the negative frequency tolerance. |
| `_stress_strain.pdf` | The orange vertical line and ring mark the first sample flagged unstable by either frequency test, independently of the stress maximum. |

The frequency plot circles the lowest frequency at the first flagged
sample. Small negative curvatures can precede that flag because the
frequency check uses a tolerance. Missing branches are omitted. If no
internal Gamma mode exists, the Hessian plot is skipped. With checks off,
only the original mechanical plots are produced. The shared plotting
settings also support combined export with `separate_figures = .FALSE.`.

From the repository root, redraw the archived Al cases without VASP using
`python benchmark/vasp/plot_tensile_stability.py`. Inspect the
three sets of PDFs (local archive `benchmark/vasp/results/tensile_stability_Al/plots`).
Only 0% and 60% were sampled. Lines connect measurements for readability.
Neither a line crossing nor the first flag determines the critical strain.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `CANVAS` | Prefix prepended to generated stress-strain curves, logs, and plots.  |
| `lattice_dim` | str | `None` | Dimensionality of material continuum ('3d', '2d', '1d', or leave 'none'/'auto' for automatic detection). 3d / 2d / 1d / auto / None |
| `deformation_mode` | str | `x` | Principal loading mode: uniaxial ('x','y','z'), biaxial ('xy','yz','xz'), triaxial/hydrostatic ('xyz'), or simple shear ('shear_xy','shear_yz','shear_xz'). x / y / z / xy / yz / xz / xyz / shear_xy / shear_yz / shear_xz |
| `max_strain` | float | `0.3` | Maximum engineering/shear strain target for deformation testing (e.g., 0.30 = 30% deformation).  |
| `strain_step` | float | `0.005` | Incremental engineering/shear strain applied at each quasi-static loading step.  |
| `stop_on_stress_drop` | bool | `True` | Enable post-peak stopping. |
| `stress_drop_ratio` | float | `0.40` | Remaining fraction of the previous peak, strictly between 0 and 1. |
| `stress_drop_min_peak` | float | `None` | Minimum peak in displayed units. Defaults to 2 GPa, 1 N/m or 1 nN for 3D, 2D or 1D. |
| `force_tol` | float | `0.0001` | Atomic force residual convergence tolerance (eV/Angstrom) at each strained state.  |
| `max_iters` | int | `250` | Iterations per ionic solve and default joint iteration limit. |
| `joint_max_iters` | int | `None` | Optional positive iteration limit for joint L-BFGS only. |
| `relax_transverse` | bool | `True` | Relax transverse lattice dimensions to maintain true uniaxial/biaxial stress boundary conditions.  |
| `relax_shear` | bool | `False` | Relax all shear stresses at fixed 3D uniaxial loading vector. |
| `transverse_method` | str | `joint_lbfgs` | Joint L-BFGS with automatic fallback or `nested_bfgs` alone. |
| `transverse_damping` | float | `0.2` | Initial damping for the nested method. [Active only when relax_transverse=True].  |
| `effective_modulus` | float | `800.0` | Initial nested stiffness estimate in GPa. [Active only when relax_transverse=True].  |
| `max_trans_cycles` | int | `20` | Maximum nested lattice changes per strain point, each followed by ionic relaxation. [Active only when relax_transverse=True].  |
| `transverse_stress_tol` | float | `0.05` | Target threshold for transverse Cauchy stress convergence (GPa). [Active only when relax_transverse=True].  |
| `noise_amplitude` | float | `0.0` | Gaussian random Cartesian coordinate displacement amplitude (Angstroms) to trigger plastic yielding.  |
| `random_seed` | int | `42` | Random seed for reproducible stochastic coordinate perturbation. [Active only when noise_amplitude > 0.0].  |
| `unwrap_positions` | bool | `False` | Unwrap atomic Cartesian coordinates across periodic boundaries in output trajectory.  |
| `select_atoms` | str | `None` | Declarative AtomSelector expression (1-based ranges/indices/elements; ',' union, ';' multi-group) specifying mobile/relaxable atoms during deformation (unselected atoms remain clamped in fractional space).  |
| `select_species` | str | `None` | Specific chemical element species expression (e.g., 'Mo, S') for selective relaxation.  |
| `select_x_range` | str | `None` | Real-space Cartesian X coordinate interval 'x_min, x_max' (Angstroms) for selective relaxation.  |
| `select_y_range` | str | `None` | Real-space Cartesian Y coordinate interval 'y_min, y_max' (Angstroms) for selective relaxation.  |
| `select_z_range` | str | `None` | Real-space Cartesian Z coordinate interval 'z_min, z_max' (Angstroms) for selective relaxation.  |
| `resume_calc` | bool | `False` | Resume interrupted tensile/shear loading trajectory from local checkpoint.json.  |
| `output_report` | str | `None` | Custom destination path for the formatted stress-strain summary report.  |
| `output_plot` | str | `None` | Custom destination path for the generated stress-strain diagnostic PDF/PNG figure.  |
| `stability_check` | str | `off` | off / gamma / phonon |
| `stability_supercell` | list | `[2, 2, 2]` | Positive repetitions for phonon mode. Set 1 on nonperiodic axes. At least one periodic repetition must exceed 1. |
| `stability_interval` | int | `1` | Positive spacing in strain steps. |
| `stability_displacement` | float | `0.01` | Central difference displacement (Angstrom). |
| `stability_imag_tol` | float | `0.05` | Nonnegative imaginary frequency tolerance (THz). |

Shared controls are listed by `canvas --task tensile --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/05_tensile.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

## Bracket sampled loading events

Replay the Al scans (local archive `benchmark/roadmap-20261229/stage-03/agent-c/041-al.py`)
from the project root with Python. For each monotonic branch use
`canvas.tensile.events.event_windows(strain, stress, stability, imag_tol_thz=.05)`.
Pass engineering strain, stress in consistent units and nine-column CANVAS
stability rows. Analyze unloading separately. The first strict local stress
peak requires neighbors on both sides. The Γ curvature and signed finite-q
frequency must bracket their thresholds. A missing bracket stays absent.
Overlapping windows have unresolved ordering. Suggested strains are midpoints.

Supply `branch_ids` to exclude known discontinuities, and optional `modes`
in one coordinate basis to inspect squared normalized overlaps
$|u_i^\dagger u_{i+1}|^2$. A small overlap alone cannot prove a branch jump,
particularly for degeneracies. The method does not launch new calculations.

### Signed ribbon bending

Use `canvas.tensile.bending.bend_ribbon(structure, .01, axis=[0,1,0], center=[5,0,10])`
on an xy ribbon periodic only along the cylinder axis. Curvature is in
inverse Å, coordinates in Å. Provide independent in-plane energy corrections
to `bending_rigidity(k, energy_ev, area_a2=area, membrane_ev=correction)`
for zero and paired signed curvatures. Use the undeformed area. Inspect the
odd component and per-radius stiffness before accepting the quadratic fit.

### Finite-temperature strain histories

`canvas.tensile.cyclic.strain_md` applies Cartesian engineering strains
starting at zero. Each affine step is followed by a fixed-cell Langevin hold.
Specify the zero-based axis, hold steps, temperature in K, time step in fs,
friction in inverse fs and a seed. A repeated strain samples relaxation.
The recorded rate averages over a hold, and the stress includes kinetic
pressure. Inspect the per-step series for transients. Integrals use signed
mean stress at each step and represent sampled work density in GPa.
See the [short native MD example](../../examples/strain_history/run.py).

### Structural branches

`canvas.tensile.cyclic.switching_history` compares variant IDs and
pristine stress on the same ordered strain grid. State labels must be
assigned independently. A recovered state label alone cannot distinguish
plastic flow from twin reversal.

### Cyclic modulus

`canvas.tensile.cyclic.periodic_modulus(time, strain, stress_gpa, period=32., discard_cycles=1)`
fits the first harmonic on complete cycles with uniform sampling.
Use matching time and period units. Positive stress lead gives positive
loss. Check spread between cycles, drive amplitude and sampling resolution.

### Cycle damage counts

`canvas.tensile.cyclic.defect_cycles` compares stable defect identifiers
at matching cycle phases and retains sample and size labels. Use separate
runs for independent specimens. Short simulations do not establish fatigue life.

## Independent directions

For independent CPU paths use the native Python collection API. With a
prepared reference structure and potential, run this in a guarded script.

```python
from canvas.tensile.engine import TensileEngine

if __name__ == "__main__":
    results = TensileEngine.run_many(
        reference, potential, ["x", "shear_xy"], "directions",
        {"num_workers": 2, "auto_plot": False},
    )
```

Results follow the direction list. Supply plain file names for output
overrides. Each numbered directory (`case_0001`, `case_0002`, …) holds a
separate trajectory and checkpoint. To resume, keep the same order, inputs
and parent directory, and set `resume_calc = True`. A single loading path
advances in strain order with its own RNG, relaxation history and stress-drop
criterion. Keep `inference_batch = 1`.
