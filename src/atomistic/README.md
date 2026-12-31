# Atomistic free energies, pressure transitions and driven heat transport

Start in a fresh copy of [the bias example](../../examples/atomistic/bias/).
Run `canvas --run task.in` and inspect `sample_atomistic.json` for a
distance of 3.75 Å and a bias energy of 0.00125 eV. This uses the built-in
shifted LJ potential. Use the desired physical model for a new system.
The same task accepts `canvas --run task.json`, MCP `execute_request`
with the JSON document under an authorized root, or direct options.

```sh
canvas --task atomistic --system.input-structure POSCAR --system.pbc-dimension 3 \
  --potential.potential-type lj --potential.lj-cutoff 5.5 \
  --potential.lj-epsilon 0.01032 --potential.lj-sigma 3.405 \
  --atomistic.method bias --atomistic.cv-atoms '[1,2]' \
  --atomistic.windows '[[3.85,0.25]]' --atomistic.output-prefix sample
```

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.atomistic import run_atomistic
from canvas.potentials.empirical import LennardJonesPotential

params = json.loads(Path("task.json").read_text())["atomistic"]
result = run_atomistic(
    Structure.from_poscar("POSCAR"), LennardJonesPotential(cutoff=5.5), params
)
print(result["bias_ev"])
```

Umbrella sampling reconstructs a profile from overlapping windows.

![Umbrella sampling — Distance or angle, Bias forces, Langevin frames, Free energy](figures/atomistic.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    S[Structure and potential] --> C[Distance or angle]
    C --> B[Bias energy and forces]
    B --> U[Independent Langevin windows]
    U --> M[MBAR and PMF]
    S --> H[Einstein coupling]
    H --> T[Pinned TI and anchor release]
    S --> R[Two full cell relaxations per pressure]
    R --> P[Enthalpy crossing]
```

</details>

All methods return a dictionary and save `<output_prefix>_atomistic.json`
(default prefix `canvas`). Supply unconstrained coordinates for dynamics
and pressure. Energy and forces are required, plus stress for pressure.

## Independent CPU windows

For scalar umbrella sampling or pinned TI, set `num_workers = 2` in
`[execution]` or the legacy `window_workers = 2` in `[atomistic]`.
When both exceed one they must agree. Use `inference_batch = 1`.
Each worker advances a complete window. `window_cache = true` allows
a matching completed window to survive a change in worker count.
Adaptive biases and coupled multidimensional windows require serial execution.

## Settings and interpretation

- `method = bias` evaluates one harmonic window on the input geometry.
  `cv_atoms` contains two one-based indices for distance in Å or three for
  an angle in radians with the vertex second. Each `windows` entry is
  `[center, stiffness]` in CV units and eV per squared CV unit. Read
  `bias_forces_ev_a` separately from `total_forces_ev_a`. See
  [gradients and image conventions](../md/README.md#collective-variable-forces).
- `method = umbrella` takes two or more overlapping windows and increasing
  `bin_edges` spanning the samples. The returned windows contain all
  production CV values. The [MBAR estimator](../free_energy/README.md)
  reports a density PMF relative to its minimum, in eV. Empty bins are
  null. No radial or angular Jacobian is removed. Disconnected sampling
  or nonconvergence raises an error. Examine overlap and effective counts.
- `method = ti` takes positive `spring_ev_a2` and increasing `lambda_grid`
  from zero to one. Site 1 stays fixed. With Cartesian, unwrapped
  displacements from the starting lattice, use
  \(U_E=k\sum_{i>1}|r_i-r_{i,0}|^2/2\),
  \(U_\lambda=(1-\lambda)U_E+\lambda U\).
  Forces use the same linear combination. Integrate the window means
  of \(U-U_E\) by trapezoids. The reference frequency is
  \(\sqrt{k/m}/(2\pi)\). Read `absolute_free_energy_ev` only for a
  3D monatomic crystal with equivalent sites and no site exchange.
  Check that trajectories stay in the intended basin. The code cannot
  establish that the supplied phase is a stable crystal.

  ![Absolute free energy — Reference crystal, Einstein reference, Pinned integral, Free energy](figures/atomistic_einstein.svg)

- Both sampling methods initialize independent Maxwell velocities and
  use the existing fixed-cell BAOAB Langevin integrator. Specify positive
  `temperature_k`. Defaults are `timestep_fs=1`, `friction_per_fs=0.01`,
  `sampling_seed=0`, `equilibration_steps=1000` and `sampling_steps=5000`
  per state. Check equilibration, timestep, state spacing, sampling length,
  system size and independent seeds before interpreting results.
- `method = pressure` uses `pressure_grid_gpa` and one `second_phase`
  mapping in a list. See the [Si input](../../examples/atomistic/pressure/task.json).
  Defaults are `force_tol=1e-5` eV/Å, `stress_tol=1e-4` GPa and
  `relax_steps=500`. See [pressure transitions](../phase/README.md#relaxed-pressure-crossings).

![Enthalpy crossing — Crystal phases, Relaxed cells, Enthalpy gap, Phase transition](figures/atomistic_pressure.svg)

Installed package checks and limits (local archive `benchmark/phase4a_20261213/README.md`)

## Enhanced sampling and energy perturbations

Start with the [ten small examples](../../examples/enhanced_sampling/).
Use the same five entry points described above. The legacy `cv_atoms`
bias and umbrella path is retained. For new inputs, specify one or two
[collective_variables](../md/README.md#additional-collective-variables).
A windows row alternates center and positive stiffness for each coordinate.
Use a flat `bin_edges` list for one CV or two edge arrays in CV order.
Dihedral grids must span 2π. No pressure coupling or bias virial is used.

![Biased dynamics — Separate static bias, adaptive Langevin sampling and multistate energy perturbation.](figures/atomistic_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  A[Physical energy and forces] --> B[CV values and gradients]
  B -->|Static bias| I[Return energy and forces]
  B --> C[Gaussian deposition or radial ABF]
  C --> D[Langevin update]
  D --> A
  B --> E[Restrained windows]
  E --> F[Weighted PMF]
  A --> G[Scaled states]
  G --> H[FEP BAR MBAR and uncertainty]
```

</details>

### Metadynamics and ABF

For `method = metadynamics` or `well_tempered`, set `hill_height_ev`,
one positive `hill_widths` entry per CV and `bias_interval` (default 100
production steps). After unbiased equilibration, apply previous hills and
then deposit every interval. For fixed widths σ and centers s,

\[
V(q)=\sum_j w_j\exp[-\tfrac12\sum_i ((q_i-s_{ji})/\sigma_i)^2].
\]

Ordinary hills have fixed height. Well-tempered hills use
\(w_j=w_0\exp[-V(s_j)/(k_BT(\gamma-1))]\) with `bias_factor` γ > 1
(default 10). The provisional profiles are −V and −γV/(γ−1), respectively,
shifted to their sampled grid minima. The full grid includes unsampled
locations. Check visits separately. The CANVAS `<prefix>_HILLS` table
contains production step, fs, centers, widths and actual deposited eV.
[PLUMED METAD](https://www.plumed.org/doc-v2.10/user-doc/html/_m_e_t_a_d.html)
uses a different well-tempered file normalization. The implementation
sums the history directly, so long runs become progressively more costly.

For `method = abf` supply one atom-pair distance. For the physical forces
and the minimum-image unit vector from j to i, estimate the conditional
mean of \(f=(F_i-F_j)\cdot\hat r/2+2k_BT/r\) within each radial bin.
Compensate by \(-\bar f\,\mathrm{clip}(2n/N-1,0,1)\) where n counts visits
and `full_samples` N defaults to 200. The PMF integrates −mean force
by trapezoids over occupied bin centers. Choose a radial range within
the unique-image region. Leaving the supplied grid stops sampling.
Disconnected support returns counts and means without a joined PMF.
See the [Colvars ABF reference](https://colvars.github.io/master/colvars-refman-namd.pdf).
Check bin coverage and sampling errors before interpreting any profile.

### Multiple states and umbrella grids

The extended `umbrella` method samples each harmonic window independently,
computes all cross-bias energies and calls MBAR. It cancels the shared
physical potential. See the [FES guide](../free_energy/README.md#two-dimensional-surfaces)
for density normalization and barriers. Separate PDFs follow PLOT.in.

For `method = fep`, `bar` or `mbar`, specify positive `state_scales`.
The state potential is \(U_i=a_iU+B_i\). Optional CV restraints require
one windows row per state. The scale multiplies both energy and forces.
FEP samples only state zero. BAR samples both endpoints. MBAR samples
each of at least two states. The returned `energies_ev` matrix has one row
per state and columns grouped by source state. FEP has only source-zero
columns. Use the data-only estimator for unrelated Hamiltonians. Check
[uncertainty controls](../free_energy/README.md#block-uncertainty) and
validation limits (local archive `benchmark/phase4b_20261213/README.md`).

## Path coordinates and moving bias

For `collective_variables` the `path` kind takes one-based `atoms`,
ordered Cartesian `nodes_a` with matching atom rows and a positive
`width_a`. The coordinate is the Gaussian-weighted mean of node indices
scaled to [0,1]. Distances use minimum-image mean square displacements.
Prepare a common orientation and sample densely enough to resolve images.

`canvas.atomistic.driving.window_coverage` compares both directions
using intersections of normalized histograms. Supply each direction in
ascending center order. Additional midpoint suggestions address poorly
connected windows. Redo incompatible forward and reverse windows.
Use the existing WHAM `wham_measure` setting for explicit angle or radial
Jacobian corrections. Disconnected windows cannot establish a barrier.

`pull` in the same module moves a harmonic restraint through a supplied
sequence of centers. Each change in bias at fixed coordinates contributes
signed work in eV. Forward steps switch then propagate. Reverse steps
propagate then switch through the reversed sequence. Record independent
equilibrium starts and use a common protocol ID for identical Hamiltonians.
The fixed-cell Langevin protocol reports the scalar coordinate, bias,
speed per fs and cumulative work for each trial.

## Driven heat transport

Run the [argon inputs](../../examples/md_heat_Ar/README.md) with `task_type =
atomistic`. The box is fixed and all atoms must be mobile. Set
`sampling_seed`, `temperature_k`, `timestep_fs`, `equilibration_steps` and
`sampling_steps`. These two methods start from the input structure. They
do not accept a bias restart. Read `<output_prefix>_atomistic.json`.

### Homogeneous driving

Set `method = hnemd`, `heat_direction = [1,0,0]` and e.g.
`heat_drives_per_a = [0.0001,0.0002]`. Use a single-component 3D periodic
solid with [native heat tensors](../potentials/README.md). CANVAS runs
both signs with paired noise, rescales with Bussi time
$1/\mathrm{friction\_per\_fs}$ in fs, and rejects a nonconvergent
velocity-dependent midpoint solve. In the center-of-mass frame,
$A_i=(U_i+K_i)I+W_i$. The applied force is
$A_i^T F_e-(m_i/M)\sum_j A_j^T F_e$, with zero total force and power
$F_e\cdot J$. For a positive drive magnitude $f$ along unit vector $u$,
the [HNEMD](https://arxiv.org/abs/1805.00277) directional estimate is
$u\cdot(\langle J_+\rangle-\langle J_-\rangle)/(2fVT)$ in SI units.

`linear_candidate` requires at least two drives, opposite current signs,
both temperatures within 5%, response above twice its four-block error
and a spread within 10% of the mean. Review time correlations and run
independent replicas before interpreting the coefficient.
`heat_spectral = true` stores both signs of the interaction spectrum and
their paired longitudinal contribution. Its memory scales with saved
steps times atoms. The convective contribution is outside that spectrum.

### Two-bath driving

Set `method = nemd`. Supply disjoint zero-based `hot_atoms`, `cold_atoms`
and `heat_layers`, ordered from hot to cold, with increasing
`layer_depths_a`. Use `bath_temperatures_k = [hot,cold]`. A physical
`area_a2` applies to each of `heat_paths` equivalent paths (one or two).
Each row of `fit_windows_a` is a hot interval and a cold interval in Å
on opposite sides of `interface_a`, with at least three layers per side.
Exclude thermostats and the interface itself. Use fixed material layers
only while identities remain meaningful.

The signed bath energies are positive for injection. Flux magnitude is
$(\dot Q_h-\dot Q_c)/(2nA)$, with $n$ paths. Each fit reports the
extrapolated temperature jump, bulk conductivities and interface conductance
$G=J/\Delta T$. Check `balance_error_ev` for stored energy minus bath work.
A candidate requires stable half-run fits, matching heat rates, a resolved
jump, at least two consistent windows and four usable blocks. The default
relative `heat_tolerance` is 0.1. With `heat_reverse = true`, CANVAS
exchanges bath groups and reflects depths and windows. Rectification
$|J_f|/|J_r|-1$ and its paired delete-block error stay null if either run
is unresolved. For matched lengths use `heat_size_scan` with the material
order aligned across the two directions.
