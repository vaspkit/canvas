# Third-order force constants and phonon transport

Start with the [Ar input and reproducible tests](../../examples/anharmonic_transport/README.md).
See the seven-system validation (local archive `benchmark/transport_20261212/README.md`)
for force counts, full tensors, numerical tolerances and known limitations.
The [Si example](../../examples/anharmonic_si/README.md) runs the full
workflow. The paired results (local archive `benchmark/si_ifc3_20261212/README.md`)
include independent force-constant extraction and shared-input transport.

For a new calculation `disp_step` is the cubic finite-displacement
amplitude (0.03 Å by default). `ifc2_disp` sets the independent harmonic
amplitude (0.01 Å). Use the same explicit settings in both engines when
comparing a particular stencil. Never merge samples at different steps.

Harmonic IFC2 supplies mode frequencies, eigenvectors and group velocities.

![Harmonic modes — Displacements, Force changes, Harmonic IFC2, Mode data](figures/anharmonic.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Reference structure and force model] --> B[Optional relaxation before displacements]
    B --> C[Harmonic displacements]
    B --> D[Single and paired displacement stencils]
    C --> E[IFC2]
    D --> F[IFC3]
    X[Aligned IFC2 input] --> E
    Y[Aligned IFC3 input] --> F
    F --> O[Optional IFC3 export without scattering]
    E --> H[Harmonic modes and velocities on the mesh]
    H --> I[Compatible wave-vector triplets]
    F --> J[Cubic vertices]
    I --> J
    H --> J
    J --> K[Three-phonon collision terms]
    H --> M[Optional isotope and boundary rates]
    M --> N[Combined rates for RTA]
    K --> N
    K --> L[Optional iterative BTE]
    M --> L
    P[Ordered IFC4 input] --> Q[Optional quartic vertices and rates]
    H --> Q
    Q -->|Small mesh and Gaussian RTA only| N
    N --> R[RTA lattice conductivity tensor]
    L --> T[Iterative lattice conductivity tensor]
    T --> S[Conductivity tensor and modal contributions]
    R --> S
```

</details>

## Usage

```python
from canvas.anharmonic import AnharmonicEngine

result = AnharmonicEngine(
    primitive, calculator, auto_relax=False,
    supercell_matrix=[3, 3, 3], pair_cutoff=2.6,
    disp_step=0.0025, ifc2_disp=0.0025,
    qpoint_mesh=[3, 3, 3], temperatures=[100, 300, 600],
    smearing_width=0.3, output_prefix="si",
).run()
print(result.symmetry_statistics)
print(result.kappa_tensors)  # shape (temperatures, 3, 3), W/(m K)
```

Supply a CANVAS structure and compatible force calculator. These parameters
are for fixed-cell Si validation. Choose the pair graph for the actual potential.
Use `calculate_scattering=False` for IFC3 only. `ifc2_supercell` allows separate
harmonic sampling. For precomputed tensors, provide `input_fc2_file` and
`input_fc3_file` with the corresponding `fc2_supercell_file` and
`fc3_supercell_file` to match atom ordering. See [input examples](../../examples/anharmonic_si/routes.py)
for Python, INI, JSON, CLI and MCP. Use the class in `canvas.anharmonic`
for transport. The separate legacy `canvas.phonon.anharmonic` extractor has
a different interface. `q_mesh`, `mesh` and `qmesh` alias
`qpoint_mesh`. See [schema.py](schema.py) for all defaults and aliases.

Output includes compact force constants, a report and, when enabled,
mode-resolved scattering data. The plot switch `auto_plot` controls IFC3
decay, phase space, lifetime and conductivity figures when data are available.
Keep separate working directories per calculation. IFC2 and IFC3 use
distinct restart files. See [algorithm notes](ALGORITHM_NOTES.md) for cache
identity, cutoffs, shifted meshes and periodic images.

## Controls and outputs

The following fragment uses the production defaults for generated force
constants. It belongs in an existing task with a structure and calculator.
The [complete Ar input](../../examples/anharmonic_transport/Ar/INPUT.in)
runs with `canvas --run INPUT.in` in the directory containing its POSCAR.

```ini
[ANHARMONIC]
displacement_symmetry = .TRUE.
symmetry_prec = 1.0e-5
symmetry_check = .FALSE.
asr_mode = iterative
asr_iters = 25
asr_tol = 1.0e-7
s3_symmetrize = .TRUE.
calculate_scattering = .TRUE.
qpoint_symmetry = .TRUE.
triplet_symmetry = .TRUE.
integration_method = gaussian
isotope_scattering = .FALSE.
bte_solver = rta
scattering_memory_mb = 128
```

| Group | Controls and interpretation |
| --- | --- |
| Cell | `auto_relax=True`, `force_tol=1e-4` eV/Å. Importing a force-constant file keeps the input structure fixed. |
| Displacements | `supercell_matrix=[2,2,2]`, `ifc2_supercell` inherits it. Both accept full integer matrices. `disp_step=0.03` Å and `ifc2_disp=0.01` Å. |
| IFC3 interpolation | `ifc3_interpolation=joint` preserves the original triplet convention. Select `r0_average` for three-origin interpolation without a diameter cutoff. |
| Support | `pair_cutoff=4.5` Å builds the displacement graph. Optional `triplet_cutoff` limits the diameter of one joint periodic embedding. Test convergence of both. |
| Sparse blocks | `calc_sparse_tol=1e-12` eV/Å³ applies to active cubic blocks. `sparse_threshold=1e-5` eV/Å³ applies only to the text export. |
| Integration | `qpoint_mesh=[10,10,10]`, `q_grid_type=gamma` or `mp`, `smearing_width=0.1` THz for Gaussian. Use one point on a nonperiodic axis. |
| Frequencies | Only active modes above `freq_cutoff_thz=0.05` THz contribute. `freq_regularization_thz=0.02` THz sets a separate floor on the frequency product. |
| Temperature | `temperatures=[100,300,500,700,1000]` K. The engine includes `reference_temperature=300` K in the list for the spectrum and plot. |
| Mass disorder | Set `isotope_scattering=True` to use natural abundances. Optional `mass_variances` is a dimensionless list with one entry or one per primitive atom in input order. |
| Iterative BTE | Set `bte_solver=iterative`. Each nonzero drive must satisfy `bte_tolerance=1e-8` within `bte_max_iterations=500` inner GMRES steps. |
| Restart | `resume_calc=False` by default. Set `checkpoint_file` and `checkpoint_interval` for long IFC3 schedules. |

All transport controls are accepted by `AnharmonicEngine` through the existing
parameter dictionary or keywords. For an already constructed low-level
solver, use `solver.configure_transport(bte_solver="iterative").run()`.
The method updates only the supplied controls and returns the same solver.
The high-level engine also writes the following files under `output_prefix`.

- `*_force_constants_3rd.npz` holds the compact cubic tensor and geometry.
  `*_force_constants_3rd.txt` is sparse and may lose small components.
  Optional `output_fc2_file` and `output_fc3_file` request exchange files.
- `*_scattering.dat` contains the reference-temperature frequencies,
  speeds, phase spaces, total linewidths, lifetimes and mean free paths.
  With isotope scattering, the last two columns separate the cubic and
  elastic linewidths. All temperatures remain available in memory.
- `*_conductivity.dat` contains all nine tensor components in row-major
  order. Iterative runs also write the RTA tensor, iteration counts and
  relative residuals per Cartesian axis. In memory use `kappa_tensors`,
  `rta_kappa_tensors`, `bte_iterations` and `bte_residuals`.
- `*_report.txt` records drift, force counts, reciprocal reductions and
  transport diagnostics. By default the plot exporter writes separate
  PDFs with the suffixes `_summary_ifc3_decay`, `_summary_phase_space`,
  `_summary_lifetime` and `_summary_thermal_conductivity`. Use
  `[PLOT]` with `auto_plot=.FALSE.` for data only.

## Automatic displacement reduction

![Displacement reduction — Evaluate independent or full force stencils, restore reduced responses and test force-constant constraints.](figures/anharmonic_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The harmonic and cubic displacement plans fall back independently if symmetry is unsuitable.
    A["Build the full displacement schedule for this order"] --> B{"Reduction enabled and calculator eligible?"}
    B -->|No| C["Use the full schedule"]
    B -->|Yes| D["Map sites and displacements under compatible symmetries"]
    D --> E{"Requested covariance checks pass or are disabled?"}
    E -->|No| C
    E -->|Yes| F["Evaluate independent stencils and compute force differences"]
    F --> I["Reconstruct symmetry-related responses"]
    C --> J["Compute all force differences"]
    I --> G["Assemble force constants"]
    J --> G
    G --> H["Apply requested constraints and inspect residuals"]
```

</details>

`displacement_symmetry` controls both harmonic and cubic stencils, including
the harmonic reference built internally. It defaults to true. The built-in
LJ, EAM and MACE calculators are eligible. A custom calculator can declare
`ifc3_space_group = True` if the forces are covariant under the structural
symmetries. An explicit false declaration opts out. With `symmetry_check`
enabled, an undeclared calculator can enter the checked path. Disable
reduction for fields or hidden order that break structural symmetry.

The optional force check uses one deterministic displaced geometry and up
to three nontrivial transformed configurations per order. A failed check
restores the full schedule for that order. The check costs up to eight
extra force calls across the two orders and cannot prove covariance for
every displacement. The summary separates probes, the equilibrium force,
restored calls and actual IFC evaluations. It excludes pre-relaxation.

The [harmonic plan](../phonon/DISPLACEMENT_SYMMETRY.md) solves for the
three Cartesian responses from independent signed displacement pairs.
Cubic site maps preserve the finite supercell, elements and open boundaries.
The matching tolerance for cubic stencils is capped at $10^{-8}$ Å. Each
transformed pair is reanchored on the home image of its first atom.
With a row-vector rotation $R$ and site map $P$, the response row obeys

```math
\sum_{u,v} R_{bu}R_{gv}\,\Phi^{(3)}_{P(j)u,P(k)v,P(i):}
= \Phi^{(3)}_{jb,kg,i:}R.
```

Signed axis permutations map rows directly. General rotations produce a
linear system with six on-site or nine off-site unknown rows. Only full-rank
systems with condition number at most 10 are inverted. Missing or unstable
pairs retain direct stencils. Different finite displacement directions can
have different truncation errors, even for a symmetric potential.

Each checkpoint stores completed representatives and their accumulated
partial contributions. Version 6 verifies the map, periodic boundaries,
schedule and symmetry settings. Incompatible IFC3 checkpoints are recomputed.
The harmonic checkpoint is separate. An interrupted pair is recomputed.

## CPU workers and memory

Set `num_workers` in `[execution]` for finite differences. A compatible
potential may evaluate several structures per job with `inference_batch`.
The parent obtains one equilibrium force per extraction, including resume,
then applies the original two- and four-point stencils in order. A partial
stencil never enters the checkpoint. Use one worker and one structure per
evaluation for autodifferentiated FC3.

Scattering distributes independent target q rows. Each row retains the
original partner order, mode contractions, normal and Umklapp channels,
and any companion mesh for shifted points. Large phase and eigenstate
arrays are shared read-only. `scattering_memory_mb` budgets vertex scratch
space across concurrent rows, phase cache and collision storage. It does
not bound total process RSS. If a fixed-order calculation cannot fit,
reduce `num_workers` or increase that budget. When both IFCs are imported,
set `inference_batch = 1`.

## Independent force-constant constraints

`asr_mode=none` disables translational projection. `simple` requests one
IFC3 sweep and `iterative` repeats until the absolute residual reaches
`asr_tol` in eV/Å³ or the iteration cap is reached. A warning records a
remaining excess. Both enabled modes apply the existing coupled IFC2
pair and translation projection. `asr_type` remains an alias here.
`s3_symmetrize` accepts the aliases `s3_permutation` and `s3_symmetry`.
These projections do not save force calls. Disabling S₃ leaves the exact
commutation of mixed finite differences in the original stencil schedule.

For a complete tensor the periodic permutation projection is

```math
\mathcal P_{S_3}\Phi=\frac{1}{6}\sum_{\pi\in S_3}P_\pi\Phi,
\qquad
\sum_{j}\Phi_{j\alpha,k\beta,i\gamma}
=\sum_{k}\Phi_{j\alpha,k\beta,i\gamma}
=\sum_{i}\Phi_{j\alpha,k\beta,i\gamma}=0 .
```

Each $P_\pi$ permutes atom and Cartesian indices together, then subtracts
the new first atom's lattice shift. Incomplete schedules average measured
permutations, including measured zeros. For the first sum, reanchor each
translated first atom while holding a second atom at home. With S₃ off,
the three physical sums are projected separately on the sampled support.
A triplet diameter mask restricts corrections to allowed blocks.

Imported anharmonic IFC2 and IFC3 are preserved by default. Explicit
`asr_mode` and `s3_symmetrize` request reprocessing independently. A
supplied `fc2_data` is copied before projection. The harmonic `[PHONON]`
task retains its existing default `asr_type=simple` on import. Inspect
`result.asr_mode` and `result.s3_symmetrize` for the actual IFC3 choices.
If only IFC3 is imported, the generated harmonic reference still receives
the default IFC2 constraint unless `asr_mode=none` was requested.

## Equations and conventions

Compute IFC3 from force differences or import it independently. The cubic vertices also require the harmonic eigenvectors.

![Three-phonon scattering — Select wave-vector triplets on the grid. Combine harmonic modes with IFC3 at the cubic vertices and sum energy-weighted collision terms.](figures/anharmonic_collision.svg)

For displacement coordinates i, j and force component k, in eV and Å,

```math
\Phi^{(3)}_{ijk}=-\partial_i\partial_j F_k
\simeq-\frac{F_k^{++}-F_k^{+-}-F_k^{-+}+F_k^{--}}{4h^2}.
```

This stencil applies to distinct coordinates. Recenter periodic atom indices
before averaging equivalent permutations. Iterative ASR enforces zero sums
over translated atom indices while preserving the triplet support.

Frequencies are cyclic THz. Contract mass-weighted Fourier IFC3 with three
polarizations at incoming momenta summing to a reciprocal vector. For
degenerate modes, diagonalize the projected dynamical-matrix derivative
along Cartesian (1, 2, 3), project velocities using only operations
preserving the site masses, harmonic tensor and selected wavevector,
and average linewidths within each active multiplet.
With N ordered internal samples and an energy-conservation kernel,

```math
W^-=\frac{\sum\delta_\sigma(\nu-\nu'-\nu'')}{2N},\qquad
W^+=\frac{\sum\delta_\sigma(\nu+\nu'-\nu'')}{N}.
```

The linewidth kernel weights the squared mass-weighted contraction by
`[(1+n'+n'')δ⁻ + 2(n'−n'')δ⁺] / max(νν'ν'', ν_reg³)`. The numerical
prefactor and SI conversions are in [scattering.py](scattering.py).
For cyclic HWHM Γ in THz and Bose occupation n,

```math
\tau_{\rm ps}=(4\pi\Gamma)^{-1},\quad
C=k_B x^2 n(n+1),\quad x=h_{\rm P}\nu/(k_BT),\quad
\kappa_{ab}=\frac{\sum_\lambda C_\lambda v_{\lambda a}v_{\lambda b}
\tau_\lambda}{N_q V}.
```

Use SI units in the final sum, including seconds and primitive volume in m³.
An excluded mode has lifetime zero. An active mode with zero linewidth has
infinite intrinsic lifetime. At zero temperature spontaneous emission can
remain while the heat capacity vanishes. Very small positive linewidths
can make a finite RTA value numerically meaningless. Inspect the
warnings. Validate stability, cell size, displacement, mesh and smearing
before interpreting absolute values. A vacuum-padded cell gives a
volume-dependent conductivity.

## Reciprocal reduction and energy integration

The code solves all harmonic eigenpairs and velocities. It reduces the
expensive **three-phonon** work. An external q star may use time reversal
and spatial operations compatible with the mesh, periodicity, site masses,
both force constants, active bands and frequencies. A rejected operation
cannot transfer a rate. Restoring scalar rates to every q and contracting
the actual velocity dyads retains all off-diagonal tensor elements.
For a symmetry-related direction the tensor transforms as $R\kappa R^T$.

For each external q, the little group fixes q modulo reciprocal translations.
The second internal address follows from $q+q'+q''=G$. Interchanging the
internal legs is permitted only after checking the corresponding cubic
symmetry and sparsity support. The signs of the two occupation differences
are opposite. Both weights contribute positively to the kinematic phase
space. Shifted MP meshes integrate both internal coset assignments in RTA.

`integration_method=gaussian` uses the normalized Gaussian of width $\sigma$.
`tetrahedron` needs three periodic axes with at least two divisions each.
For a linear frequency combination $E$ and vertex coordinate $L_i$ use

```math
w_i(\nu)=\frac{1}{V_t}\int_t L_i(q')\,\delta(\nu-E(q'))\,d^3q',
\qquad \int w_i(\nu)\,d\nu=\tfrac14.
```

A cubic B-spline with the vertex knot repeated evaluates the weight. The
24 incident tetrahedra contribute with relative volume 1/6. Each nonzero
knot span contributes on its half-open support, including spans narrower
than $10^{-10}$ THz. Coincident knots require no division. A completely
flat tetrahedron has no resolved pointwise density. Only maps preserving the chosen
tiling are used. Elastic weights average the two limits at $\nu\pm10^{-12}$
THz. Final degenerate channels are averaged before summation.

The working budget reserves up to a quarter for phases of distinct
translations and computes missing phases by batch. The budget includes
vertex estimates and iterative collision rows. Input IFCs, eigenvectors,
Python overhead and library workspaces also consume memory. A batch or
row storage request exceeding the budget raises an error. The iterator
retains one dense block per external representative and temperature.
Memory can grow quadratically in q count if no spatial reduction survives.

## Isotope scattering and iterative BTE

![Iterative transport — Collision operator, Driven modes, Scaled system, GMRES solution](figures/anharmonic_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The iterative Boltzmann solver checks driven linewidths and true residuals on each active axis.
    A["Build the collision operator and thermal drives"] --> B{"Finite inputs and positive widths for driven modes?"}
    B -->|No| X["Stop and check the mesh and scattering channels"]
    B -->|Yes| C["Scale by diagonal linewidths"]
    C --> D["Solve each nonzero Cartesian drive with GMRES"]
    D --> E{"All true relative residuals within tolerance?"}
    E -->|No| Y["Report failure without accepting the tensor"]
    E -->|Yes| F["Symmetrize the conductivity and record residuals"]
```

</details>

For site $a$, isotope fractions $f_{ai}$, masses $m_{ai}$, their weighted
mean $\bar m_a$ and normalized polarization components $e_{a\lambda}$,
the [Tamura linewidth](https://doi.org/10.1103/PhysRevB.27.858) is

```math
g_a=\sum_i f_{ai}(1-m_{ai}/\bar m_a)^2,\qquad
\Gamma_{\lambda}^{\rm iso}
=\frac{\pi\nu_\lambda^2}{4N_q}\sum_{\lambda',a}
g_a|e_{a\lambda}^\dagger e_{a\lambda'}|^2
\delta(\nu_\lambda-\nu_{\lambda'}).
```

Total HWHM is the sum of intrinsic and elastic HWHM. Natural abundances
come from `periodictable`. Specify the same variances across programs
for reproducible comparisons. The elastic term is diagonal in the BTE.
Mass variances leave the input harmonic masses and frequencies unchanged.

For $B_{\lambda a}=\sqrt{C_\lambda}v_{\lambda a}$, the degenerate-subspace
average $P$, and the off-diagonal collision kernel $K$ in THz, solve

```math
A=\operatorname{diag}(\Gamma)+P(K+K^T)P/2,\qquad
AX=B,\qquad
\kappa=\frac{\operatorname{sym}(B^T X)}{4\pi\,10^{12}N_q V}.
```

The in-scattering kernel uses the same squared vertices, the three
energy channels and the remaining mode's $1/\sinh(x/2)$ occupation
factor. Ordered columns are reconstructed before each matrix action.
GMRES uses right diagonal preconditioning and checks the true relative
residual for each nonzero drive. Zero linewidth on a driven mode,
unconverged iterations or shifted even MP grids are rejected. Use a
Gamma-centered grid or all-odd MP divisions. Finite smearing can yield
ill-conditioned collision systems. Report convergence separately from
mesh convergence and inspect any negative principal conductivity.

See [Togo et al.](https://doi.org/10.1103/PhysRevB.91.094306),
[direct LBTE](https://phonopy.github.io/phono3py/direct-solution.html)
and [phono3py conventions](https://phonopy.github.io/phono3py/input-output-files.html).

## Mode-resolved conductivity and finite size

Both solvers return a conductivity tensor. Only the RTA path accepts the optional four-phonon rates.

![Lattice thermal conductivity — Solve the iterative BTE or use total linewidths and lifetimes in the RTA to obtain lattice conductivity.](figures/anharmonic_transport.svg)

Run `canvas --run task.in` in a copy of the Si directory (local archive `benchmark/transport_20261212/modal/routes/in`)
with its POSCAR, SPOSCAR and two HDF5 files. This 300 K example sets
`boundary_mfp_nm = 100` under `[ANHARMONIC]`. Omit that line for bulk.
A finite length must be positive. All scattering runs export the following
files automatically. Set `auto_plot = .TRUE.` in `[PLOT]` for independent
reference-temperature plots. See the Si comparison (local archive `benchmark/transport_20261212/modal/README.md`).

| Suffix | Contents |
| --- | --- |
| `modal.npz` | Full q addresses, temperatures, frequencies, solver, per-mode tensors, paths, projected weights and decomposed linewidths |
| `kappa_modes.dat` | One row per temperature, q and frequency rank with lifetime-based path, four linewidths and the modal tensor |
| `kappa_frequency.dat`, `kappa_mfp.dat` | Inclusive cumulative tensor by THz and nm, with equal abscissae combined |
| `kappa_branch.dat` | Contribution by increasing frequency rank at each q |
| `kappa_atom.dat`, `kappa_element.dat` | Contributions by primitive atom and alphabetically ordered element |

Indices start at one in text files. Tensors use xx, yy, zz, yz, xz, xy in
W/(m K) and already include the mesh normalization. In Python,
`result.modal_summary()` returns the reference-temperature reductions.
Pass a zero-based temperature index to select another temperature.
`result.mode_kappa_tensors` has axes (T, q, branch, 3, 3).

For RTA the contribution is $K_\lambda=C_\lambda\tau_\lambda
v_\lambda v_\lambda^T/(N_q V)$. For iterative BTE let
$d_\lambda=\sqrt{C_\lambda}v_\lambda$ and $A f=d$ in THz units.
Then $K_\lambda=(d_\lambda f_\lambda^T+f_\lambda d_\lambda^T)/
(8\pi\,10^{12}N_q V)$. Individual iterative terms can be negative.
The cumulative tensor is $\sum_{x_\lambda\le x} K_\lambda$.
Both solvers use the linewidth-based path
$\ell=|v|\tau$ (km/s times ps gives nm). This is an RTA path coordinate
even for iterative conductivity. Inactive modes have zero contribution.
An undamped moving mode can have an infinite path.

With all three momenta incoming, choose shortest reciprocal images in
the first Brillouin zone. A triplet is Normal if the three sum to zero,
including any exact zone-face tie permitting zero. Other triplets are
Umklapp. The split is applied to the weighted integrand before summing.
Isotopes and diffuse boundaries are separate channels. For length $L$
in nm, $\Gamma_B=|v|/(4\pi L)$ in THz using km/s. This adds to the
diagonal linewidth, including in the iterative collision matrix. A finite
boundary modifies lifetimes for all moving modes. Filtering bulk paths
below the same length instead gives a partial sum. See the
[phono3py scattering options](https://phonopy.github.io/phono3py/command-options.html)
and [mode normalization](https://phonopy.github.io/phono3py/output-files.html).

For atom $a$ use $p_{a\lambda}=\sum_\alpha|e_{a\alpha,\lambda}|^2$
of the normalized mass-weighted eigenvector. Average the projector within
each unresolved multiplet before summing $p_{a\lambda}K_\lambda$.
Summing atoms of the same species gives the elemental projection.
This additive attribution depends on the projection convention. It does
not uniquely identify a microscopic atomic heat current. Frequency ranks
can exchange character at crossings. Avoid assigning a global LA or TA
label from rank alone.

## MACE transport benchmark

![Shared force constants — Shared IFC2, IFC3, CANVAS, phono3py, Matched data, Differences](figures/anharmonic_4.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Fixed Si and C cells] --> B[MACE finite differences]
    B --> C[Shared FC2 and FC3]
    C --> D[CANVAS RTA]
    C --> E[phono3py RTA]
    D --> F[Mesh and linewidth checks]
    E --> F
```

</details>

Run `examples/research/extract.py MODEL OUTPUT` then
`examples/research/transport.py OUTPUT`. Use the same Python interpreter
with MACE, phonopy and phono3py. The scripts store the model hash, compact
force constants, comparison errors and a 5% mesh-window check.
$\kappa_{xx}=(VN_q)^{-1}\sum_\lambda C_\lambda v_{\lambda x}^2\tau_\lambda$.
The 300 K examples fix the volume and use 3×3×3 displacement cells with
short displacement-pair cutoffs. Agreement at commensurate q does not
certify off-grid interpolation. Inspect the linewidth and image warnings
before reporting a conductivity.

### Matching the phono3py three-origin convention

For a calculation with scattering enabled, add this key to the existing section.

```ini
[ANHARMONIC]
ifc3_interpolation = r0_average
```

Use the same key in JSON, CLI task files, MCP and Python task parameters.
For a standalone solver, call
`solver.configure_transport(ifc3_interpolation="r0_average")` before `run()`.
The result and report identify the selected convention. If omitted, `joint`
retains the original periodic triplet interpolation. A finite
`triplet_cutoff` requires `joint`. The displacement `pair_cutoff` remains
independent.

For permutation-symmetric tensors, the three origins give the same amplitude
on a commensurate grid. Elsewhere use $W=(W_0+W_1+W_2)/3$ before computing
$|W|^2$. See the [phase convention](ALGORITHM_NOTES.md) for the index order.
Changing the interpolation convention requires no new displacements.

From the project root, with frozen Si and C inputs in `$FC` and a fresh
output directory `$RUN`, run the reference first. The second command
matches its input hashes, grid, temperature, width and phono3py version.

```sh
python examples/research/interpolation.py "$FC" "$RUN" reference Si,C 5 7
python examples/research/interpolation.py "$FC" "$RUN" r0_average Si,C 5 7
```

Each JSON file contains the tensor and maximum active linewidth errors when
the matching reference exists. A missing `matched` field means no comparison.
At 300 K with the 3³ displacement cell and 7³ grid, diamond gave 290.536325
versus 290.536520 W/(m K) with phono3py 4.14.0. This checks numerical
agreement for shared inputs. Test convergence separately before comparing
with experiment.

## Boundary velocities and transport checks

For `ifc3_interpolation = "r0_average"` on an unshifted bulk grid with
an even dimension, the velocity projector at a half-grid boundary uses
the primary BZ address from phonopy (tested with 4.14.0). Install phonopy
with the BZGrid API for this path. The operation averages rotations fixing
that representative, $P=\sum_{R q=q}R/|G_q|$. The phase convention and
scattering grid stay unchanged.

Inspect `symmetry_statistics` for image ties, negative linewidths, low
positive frequencies up to 0.0001 THz and the maximum component error in
$\kappa-\sum_{q,s}\kappa_{qs}$ (W m⁻¹ K⁻¹). Symmetry, the minimum principal
conductivity and finite values are checked separately. A conductivity scan
rejects tensor inconsistency, negative widths and frequencies below
−0.05 THz. Vary displacement cell, mesh and broadening before interpreting
a finite-grid match as a material prediction.

## Directional thermal transport

Run `canvas --run task.in` in a copy of the [Si transport example](../../examples/phonon_response/transport/README.md).
Inspect `sample_kappa_projected_mfp.dat`. The last cumulative value must
equal the conductivity tensor projected along the selected direction.

![Directional heat transport — Project the chosen transport solution onto a direction and accumulate conductivity by projected path.](figures/anharmonic_5.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  E[Harmonic modes and IFC3] --> C[Three-phonon scattering]
  C --> R[RTA]
  F[Optional ordered IFC4] --> G[Three four-phonon channels]
  G --> R
  C --> B[Iterative BTE]
  R --> D[Modal tensor and response vector]
  B --> D
  D --> K[Directional conductivity]
  D --> L[Projected path]
  K --> A[Cumulative conductivity]
  L --> A
  E -->|Harmonic modes| G
```

</details>

Set `transport_direction = [1, 2, 3]` under `[anharmonic]` to enable
projection. The code normalizes this Cartesian vector to $\hat n$.
For modal tensor $\kappa_s$ including the mesh weight, report

$$
k_s=\hat n^T\kappa_s\hat n,\qquad
l_s=|\hat n\cdot L_s|,\qquad
K(l)=\sum_{s:l_s\le l}k_s .
$$

The index $s$ includes q and branch. $L_s=v_s\tau_s$ for RTA, with
velocity in km/s and lifetime in ps. For the symmetrized iterative
collision equation driven by $\sqrt{C_s}v_s$ in SI units, the solution
$X_s$ gives $L_s=X_s/(4\pi\,10^3\sqrt{C_s})$ in nm for heat capacity
$C_s>0$ in J/K and HWHM in THz. The iterative response is zero for
undriven zero-capacity modes. The original scalar `mean_free_paths_nm`
remains $|v_s|\tau_s$ for both solvers.

`result.directional_transport(temperature_index)` defaults to the reference
temperature. It returns `modal`, `paths`, sorted `edges`, `cumulative` and
`fraction`. Equal paths are accumulated together. Negative mode contributions
are retained. A nonpositive total gives undefined fractions. Nonfinite
ballistic contributions prevent directional accumulation.

`*_modal.npz` adds the unit direction and `transport_vectors_nm`.
`*_kappa_direction.dat` and `*_kappa_projected_mfp.dat` cover all temperatures
with one-based q and branch labels where applicable. Separate
`*_summary_direction.pdf` and `*_summary_projected_mfp.pdf` use the reference
temperature. Conductivities are in W/(m K). Inspect the iterative
residual and compare the RTA and iterative solutions before interpreting
an accumulation curve.

## Small-mesh four-phonon RTA

![Four-phonon scattering — Ordered IFC4, Quartic coupling, Quartic rates, Cubic IFC3, Cubic coupling, Other rates, RTA conductivity](figures/anharmonic_6.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: A supplied quartic tensor adds three scattering channels to the small-mesh relaxation-time calculation.
    A["Supply IFC4 and an explicit Gamma-centered mesh"] --> B{"Scattering enabled with Gaussian RTA?"}
    B -->|No| X["Stop and correct the transport settings"]
    B -->|Yes| C["Keep the input cell fixed and check atom ordering"]
    C --> D{"Valid components, permutations and acoustic sums?"}
    D -->|No| Y["Reject the IFC4 file"]
    D -->|Yes| E["Contract quartic terms with active phonon modes"]
    E --> F["One to three"]
    E --> G["Two to two"]
    E --> H["Three to one"]
    F --> I["Sum channel widths and average degenerate modes"]
    G --> I
    H --> I
    I --> J["Add cubic and enabled isotope and boundary widths"]
    J --> K["Calculate lifetimes and the RTA conductivity tensor"]
    U[Harmonic modes from IFC2] --> E
    V[Three-phonon rates from IFC3 and harmonic modes] --> J
```

</details>

Run `canvas --run task.in` in the [quartic example](../../examples/phonon_response/quartic/README.md).
The example adds a controlled periodic quartic spring to Si harmonic and
cubic data. Read `sample_four_phonon.dat` for the three channels.

```ini
calculate_scattering = true
input_fc4_file = fc4.npz
qpoint_mesh = [3, 2, 1]
q_grid_type = gamma
bte_solver = rta
integration_method = gaussian
smearing_width = 1.0
```

Omit `input_fc4_file` to keep the original calculation. Supplying it disables
relaxation and requires a small explicit mesh. The NPZ contains only
numeric arrays and Unicode symbols. Match the primitive orientation and
atom order exactly.

| Key | Shape | Meaning |
|---|---|---|
| `elements` | N | Primitive chemical symbols |
| `lattice` | 3 × 3 | Primitive vectors in rows, Å |
| `frac_coords` | N × 3 | Fractional sites in the chosen cell |
| `dof` | M × 4 | Integer indices $3a+\alpha$, both zero-based |
| `images` | M × 3 × 3 | Integer primitive translations of legs 1–3 relative to leg 0 |
| `values` | M | Fourth energy derivatives in eV/Å⁴, without factorials |

List each ordered nonzero component once. The loader checks the acoustic
sum and adjacent permutations after reanchoring. Missing components are
zero. See the spring expansion (local archive `benchmark/phase5c_20261213/inputs.py`).

For incoming signs $\eta=(1,s,t,-1)$ with $(s,t)=(-1,-1),(1,-1),(1,1)$,
the channels $1\to3$, $2\to2$, $3\to1$ have respective weights
$w=1/6,1/2,1/2$. Enforce $q_3=q_0+s q_1+t q_2$ modulo reciprocal translations.
For each IFC4 row form the product of four modal displacements
$e_{a\alpha}\exp(2\pi i q\cdot R)\sqrt{\hbar/(4\pi m_a f)}$ in Å,
conjugating outgoing legs. $R_0=0$. Sum these products times the
derivatives to obtain $V$ in eV. With $h$ in eV ps, cyclic frequencies in
THz, $N_q$ mesh points and unit-area Gaussian $g_\sigma$,

$$
\Gamma_{4,c}=\frac{\pi w_c}{h^2 N_q^2}
\sum_{q_1,q_2,b_1,b_2,b_3}|V|^2
g_\sigma(f_0+s f_1+t f_2-f_3)
\frac{(n_1+[s<0])(n_2+[t<0])(1+n_3)}{1+n_0}.
$$

Here $n$ is the Bose occupation and brackets are indicators. This positive
on-shell detailed-balance form extends to finite smearing by convention.
At zero temperature only splitting survives. Modes at or below
`freq_cutoff_thz` are omitted. Redistribution into the identical pair of
q and frequency subspaces is excluded as forward scattering. The tolerance
for identifying degenerate modes is $10^{-4}$ THz. Trace-average widths in
each active initial multiplet. See [Feng and Ruan](https://arxiv.org/pdf/1510.00706)
for the golden-rule channels.

`four_phonon_channels_thz` has axes channel, temperature, q and branch.
`*_four_phonon.dat` reports HWHM in THz including the three-phonon width,
each quartic channel, their quartic sum and the combined total with any
isotope and boundary terms. $\tau=1/(4\pi\Gamma_{\rm total})$ in ps.
Normal and Umklapp columns remain three-phonon only.

Direct enumeration scales as $N_q^3$ with quartic branch tensors.
Use this path for small-grid checks. No IFC4 fitting, quartic frequency
renormalization or iterative four-phonon collision matrix is included.
Check mesh, broadening and IFC convergence independently.
See paired results and limits (local archive `benchmark/phase5c_20261213/README.md`).

## Mesh and real-space sensitivity

Use the [conductivity checks](../convergence/README.md#scientific-checks-in-native-scans)
to vary the q mesh, displaced-pair radius and optional triplet diameter
separately. Preserve the other settings. A larger displacement supercell
at unchanged cutoff only tests cell dependence. A single tensor, even with
accurate modal closure, cannot establish convergence of any of these axes.

### Reading transport quality

Check the [quality record](../io/README.md#reading-scientific-quality-checks)
for periodic image ambiguity, linewidth sign, frequency stability and
modal tensor closure. Compare the mesh, IFC3 support and Gaussian
width independently. A consistent modal sum only verifies the accounting
of that tensor. See the [scan guide](../convergence/README.md#displacement-and-linewidth-sensitivity).

## Frequency windows and scattering sensitivity

With a saved **modal.npz** from a scattering calculation, use

~~~python
from canvas.anharmonic import conductivity_decomposition
report = conductivity_decomposition("modal.npz", [2., 5.])
print(report["bands"], report["residual"])
~~~

The example sums modal Cartesian tensors below 2 THz, from 2 up to 5 THz
and at or above 5 THz, for each temperature, in W/(m K). Frequency windows
and branch ranks each sum separately to the full tensor. Branch ranks are
local to each q. Individual members of a degeneracy depend on the chosen
basis. The residual is reconstructed minus reported. Legacy archives may
lack the original total and show a null residual. Keep the original mesh,
primitive volume and boundary mean free path when comparing results.

For RTA, **channel_off_delta** reports the change on removing one scattering
mechanism with all mode frequencies, velocities and other linewidths fixed.
The change is $\sum_\lambda \kappa_\lambda\Gamma_{\lambda c}/
\sum_{d\ne c}\Gamma_{\lambda d}$, with the denominator evaluated per mode.
These sensitivities cannot be added. Removing the last scattering mechanism
from a conducting mode sets a ballistic flag and leaves that temperature's
delta undefined. The iterative solver needs a new collision solution for
each removal. [Analytic checks](../tests/test_transport_intervals.py) cover
closure and the fixed-mode approximation.

## Sparse intra-cell fourth derivatives

**fit_cell_quartic** fits supplied acoustic-orthogonal displacement
directions d with potential terms $c(d\cdot u)^4/24$ in eV per primitive
cell. Use displacements in Å, dimensionless Cartesian directions and
residual forces in eV/Å after subtracting lower-order forces. Supply an
explicit boolean holdout and a memory budget in MiB. The estimate includes
the design and an allowance per sparse ordered term. Check peak memory
independently for large fits. The output NPZ is directly usable by the
ordered IFC4 scattering reader. All image shifts are zero. This restricted
basis cannot identify general intercell quartics. Check out-of-sample forces
and all three linewidth channels before comparing transport.

## Single-mode Wigner conductivity

Pass **wigner_conductivity** positive angular frequencies and full widths
in rad/s [q,mode], heat capacities (J/K per mode), a complex Hermitian
velocity operator [q,mode,mode,3] in m/s, normalized q weights and a matching
volume in Å³. Use a smooth atom-position phase convention for velocities as
in [Simoncelli et al.](https://arxiv.org/abs/2112.06897). Diagonal terms
give the single-mode population tensor. The off-diagonal Lorentzian uses
the mean of the full angular widths as half-width. Each ordered pair is
counted once. Zero-frequency modes and exactly degenerate multiplets must
be resolved separately. Adding a second estimate of the same conductivity
would double count carriers. This estimator excludes the Allen–Feldman
limit. See the analytic tests (external reference `src/tests/test_high_order_transport.py`).

For a disordered supercell, **allen_feldman** accepts positive internal angular
frequencies, single-mode heat capacities in J/K, the extensive harmonic
heat-current matrix divided by ħ in m/s², Gaussian angular width in rad/s
and physical volume in Å³. The real symmetrized diffusivity tensor follows
the [Allen–Feldman harmonic theory](https://doi.org/10.1103/PhysRevB.48.12581).
Each mode pair enters through one normalized Gaussian. Resolve exact
multiplets before using this estimator. Test volume and width sensitivity.
Do not add this estimate to a Wigner result for the same vibrations.

## AD row reuse

For third-order derivatives, requests with the same first Cartesian
coordinate reuse the corresponding differentiable Hessian row. Scheduling
does not change the stencil keys, sampled atom pairs or output tensor order.
Each graph still requires one third derivative per independent index pair.


## Solve a small reversible collision network

Use zero-based incoming and outgoing mode indices. Record each reversible event
once, with the one-way equilibrium flux in ps⁻¹ including statistical and mesh
weights. For occupation variance $s_i^2=n_i(1+n_i)$ and signed multiplicities $d$,
the contribution is $\Gamma (d/s)(d/s)^T$. Include only positive modes on an equally
weighted mesh. The dense solver rejects a driven null space. It does not infer event
fluxes from half widths. The existing iterative solver and FC4 linewidth calculation
keep their original conventions.

Run the [event_transport request](../../examples/analysis_controls/event_transport/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.

## CPU phase products

When a phase cache is available, a [CPU thread budget](../core/README.md#native-openmp-kernels)
can parallelize the dimensionless factors
$\exp[i(q_1\cdot R_1+q_2\cdot R_2)]$ over q pairs. For other anchors
the dependent wave vector is $-q_1-q_2$ modulo a reciprocal vector.
Joint-image weights and the complex amplitude sum precede squaring.
The change covers phase products. Collision rates and the transport solver
retain their existing algorithms. Tests include explicit sums for all
three anchor choices.
