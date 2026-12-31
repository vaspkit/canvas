# Ferroelectricity

Use `task_type = ferroelectricity` and `[ferroelectricity]` in INI,
or the `ferroelectricity` section in JSON. For a direct invocation, use
`canvas --task ferroelectricity` with `--ferroelectricity.fe-mode`.
The Python entry point is `canvas.run_ferroelectricity`.

## Fixed-field relaxation (P10)

From [field_BaTiO3](../../examples/field_BaTiO3), run `canvas task.in`.
Set `fe_mode = field_scan` with `potential_type = mace_field`. Use either a
single Cartesian `potential.electric_field` in V/Å or a list of signed
`field_values` in V/Å multiplying the normalized Cartesian `field_direction`
(default z). The field list retains its input order, including reversals.
Each optimization starts from the previous final geometry. The first
uses `input_structure`. No reference structure or BORN file is needed.

Choose `field_relax = positions` to fix the cell or `both` to optimize ions
and the periodic lattice block at zero target stress. For a sheet or wire,
align the periodic subspace with the corresponding Cartesian axes.
The default `field_cell_tol` is 0.01 GPa for bulk, 0.01 N/m for a sheet and
0.001 nN for a wire. The latter two residuals remove the vacuum dilution
using the ratio of volume to periodic area or length. `switch_force_tol`
is the maximum mobile atomic force in eV/Å. `switch_steps` limits each solve.
Failed convergence stops continuation.

For each state, read the model electric enthalpy per cell, the Cartesian
polarization, its accepted ionic history, the final coordinates and the
Green–Lagrange strain relative to the input. With row lattice A and
deformation gradient F, A = A₀ Fᵀ and strain = (FᵀF − I)/2. Polarization
is the negative field derivative divided by the current periodic measure
(length in 1D, area in 2D, volume in 3D). JSON uses C, C/m and C/m²,
respectively. The ionic history contains a field-specific step zero.
An optimization with no active coordinates can have no ionic steps.

The `_field.extxyz` trajectory stores one final frame per field with PBC.
The `structure` workflow port exposes the last frame. `PLOT.in` controls
the separate electric enthalpy (relative to the first field), polarization
and strain figures. Compare [fixed BaTiO3](../../examples/field_BaTiO3_fixed),
[bilayer BN](../../examples/field_BN) and [helical Se](../../examples/field_Se).
A short local response sweep cannot establish a coercive field.

## Sliding reversal (P11)

Run `canvas task.in` in [switching_MoS2](../../examples/switching_MoS2)
or [switching_BN](../../examples/switching_BN). Set `fe_mode = sliding`
and `slide_surface = surface.json`. Supply the unshifted xy bilayer with
open z, unrestricted atoms and the original rigid zero-field GSFE grid
from the same model and layer partition (`calibrate_aa = false`). The
reader checks the mesh, lattice, energy density and the model energy and
polarization at the origin and both selected registries.

1. Select the lowest sampled local minimum for each sign of Pz. Values
   within 1e-6 pC/m of zero cannot establish opposite signs. Find a
   nearest periodic endpoint in the oblique metric. A GSFE graph path and
   string optimization seed the unwrapped atomic band.
2. For each field independently, relax both endpoints at fixed lattice.
   Require opposite absolute Pz signs after relaxation. Retain atom order
   and remove collective translation. All ions, including vertical
   coordinates, move in the climbing-image calculation.
3. Require a converged interior climbing maximum. Check both minima and
   the saddle with the same Gamma curvature test as bulk switching, using
   `polar_displacement` in Å. Report forward (negative to positive Pz)
   and reverse barriers in meV per input cell and each image's Cartesian
   sheet polarization in pC/m. The JSON contains the field vectors, centroid
   separations, unwrapped registries, coordinates and spectra. The last band
   supplies `negative_structure` and `positive_structure` workflow ports.

Read `_NNN_ci_path.extxyz` for the band at field index NNN. The two registry
plots overlay the relaxed path on the **rigid zero-field** GSFE and Pz
surfaces. The color scale does not give a relaxed barrier. Read the separate
energy, polarization, spacing and forward/reverse barrier plots. Small
barriers use μeV on the energy axes. Check the layer spacing and interaction
range, and converge force tolerance and image count before interpreting
weak barriers. This path tests one coherent glide in a fixed cell. Neither
other periodic windings nor domain nucleation are searched.

## Bulk distortions and switching (P01–P07)

Run `canvas task.in` from [the five-atom BaTiO3 example](../../examples/ferroelectricity_BaTiO3/README.md)
in the [field environment](../potentials/README.md#electric-fields).
For an energy-only scan with native MACE, use `canvas --run mace.in`.
JSON equivalents use `canvas --run task.json` or `canvas --run mace.json`.

Supply a three-dimensional insulating reference (`polar_reference`, default
`reference.vasp`) and the distorted structure (`system.input_structure`).
Use identical row lattices, species, atom order and origin. Choose small mapped
displacements. The algorithm uses the nearest periodic image for each atom.
It cannot infer permutations, long diffusion paths or ambiguous half-cell jumps.

$$
\mathbf R_i(\lambda)=\mathbf R_i^0+\lambda\,\mathrm{MIC}(\mathbf R_i^+-\mathbf R_i^0),
\qquad \Delta E(\lambda)=E(\lambda)-E(0).
$$

The dimensionless grid runs from minus to plus `path_extent` (default 1.5)
with an odd `path_points` (default 31, minimum 3). At +1 it reproduces the
input modulo lattice translations. At -1 it reverses the displacements.
Only a suitable nonpolar reference and a symmetry-related distortion pair
give equivalent endpoints at zero field. At finite field the model returns
electric enthalpy. All points use one fixed field and one fixed lattice.

The file `<output_prefix>_ferroelectricity.json` records absolute energies (eV/cell),
offsets (meV/cell) and, when available, Cartesian polarization changes (C/m²).
The [polarization conventions](../polarization/README.md) apply here too.
Set `born_file` with a mechanical potential to use the linear approximation.
Automatic plotting writes separate energy and polarization figures. See
[plot settings](../io/PLOT_CONFIG.md) for format and style.

The Python function `canvas.run_ferroelectricity(struct, potential, params)`
returns the same dictionary. `canvas --template ferroelectricity` exposes the schema.
For MCP pass the JSON deck to `execute_request` with paths inside its workspace.
The default scan keeps all image coordinates fixed and performs no fitting.
A sampled double well does not establish a minimum-energy switching path,
coercive field, domain kinetics or transition temperature.

## Choose the path

Select `fe_mode` in the `ferroelectricity` section. The original `scan` remains
the default. For the Python API pass the same section as `params` and supply
the potential separately. For reproducible coordinates use
`Structure.from_file("polar.vasp", backend=None)` as in the CLI. The
workflow may consume `positive_structure` or `negative_structure` from
`soft_mode` or `switching`. A serial successor takes the positive branch.

### Polar instability

`soft_mode` computes the zero-field analytic Γ spectrum at `polar_reference`.
The input supplies site identities and masses. Check the residual force
threshold of 0.001 eV/Å. Only optical modes below −0.0001 THz with squared
mode charge above 1.0e-10 e²/amu enter `soft_modes`. The default
`soft_index = 0` selects the most negative eligible frequency. Otherwise
provide its one-based sorted index. Divide the mass-weighted eigenvector by
the square root of each mass and scale its largest atomic displacement
to `soft_amplitude` in Å. The largest absolute Cartesian component is
made positive. The two output structures `<prefix>_minus.vasp` and
`<prefix>_plus.vasp` use opposite unit amplitudes. Degenerate eigenspaces
can rotate between eigensolvers. Inspect the chosen direction before
interpreting the distortion.

### Frozen potential and polarization

`landau` uses a fixed polar axis defined by the positive outermost sample
and a signed change $p=\hat n\cdot\Delta\mathbf P$ in C/m². Use zero field,
a nonpolar center, monotonic collinear polarization, and at least nine
symmetric samples bracketing both minima. The reference energy is subtracted
before fitting. With volume in Å³ and energy differences in meV/cell,

$$
f(p)=\frac{1.602176634\times10^8}{\Omega}\Delta E(p)
=\frac{\alpha}{2}p^2+\frac{\beta}{4}p^4+\frac{\gamma}{6}p^6.
$$

The fit is scaled internally and requires three independent columns.
For order $n=2,4,6$ the coefficient has units J m$^{2n-3}$ C$^{-n}$.
The nonzero stationary points obey $\alpha+\beta p^2+\gamma p^4=0$.
Only an interior pair with positive curvature and a lower energy than
the center qualifies. Inspect `rmse_mev_cell` and `bounded_at_large_p`.
`fitted_ps_c_m2` is a frozen-path estimate. The fit contains no temperature
dependence and should be used only over the sampled range.

### Relaxed switching path

`switching` relaxes both endpoints at fixed lattice and the same field.
By default the negative distortion is the reflection through the reference.
`switch_start` can supply an explicit mapped initial structure. The endpoint
solver removes uniform translations. The NEB module then optimizes
`switch_images` interior images with climbing enabled. `switch_steps` caps
each optimization, `switch_force_tol` is in eV/Å, and `polar_displacement`
sets the Cartesian Hessian step. All atoms must be mobile. An unresolved
climb, coincident endpoints or failed force convergence raises an error.

Use `<prefix>_ferroelectricity.json` for the curvature decision. The underlying
NEB reports describe the band before this check. `path_rise_mev_cell` is the
energy rise on that band. The labeled barriers require two minima, a single
negative internal mode at the climbing image and negative curvature along
the local path in mass-weighted coordinates. Each spectrum must also have
exactly three translations within 0.0001 THz.

$$
E_a^\rightarrow=E_{\rm CI}-E_{\rm initial},
\qquad E_a^\leftarrow=E_{\rm CI}-E_{\rm final},
\qquad \mathbf P_s=\tfrac12(\Delta\mathbf P_{\rm final}-\Delta\mathbf P_{\rm initial}).
$$

Use the last relation for equivalent, oppositely polarized states.
`spontaneous_p_c_m2` is reported only for the reflected zero-field path
with a passed curvature check, nonzero opposite polarizations and matched
energies. Confirm the symmetry relationship and the insulating branch
independently. A supplied BORN file gives a linearized polarization.

Compare the [higher-order path](../../examples/ferroelectricity_BaTiO3) with
the [compressed cell](../../examples/ferroelectricity_BaTiO3_strained).
These are coherent periodic paths in a specified cell. Alternative saddles,
larger-period distortions, domain nucleation and experimental switching
kinetics require separate calculations.
## Quasistatic hysteresis (P12)

From [BaTiO3](../../examples/hysteresis_BaTiO3) or
[PbTiO3](../../examples/hysteresis_PbTiO3) run `canvas task.in`. Both use a
polar five-atom cell, the `pt_head` MACE-Field checkpoint and a Cartesian
z sweep. Change `field_relax` from `positions` to `both` to release the cell.
Use independent output prefixes for different constraints.

- Set `fe_mode = hysteresis`. Use a positive `field_max` in V/Å, an even
  `half_steps` count, `warmup_cycles` and `field_cycles`. Each generated
  period starts at the positive peak and samples zero twice.
- Alternatively provide ordered `field_values` with the desired initial ramp,
  reversals and repeated points. Omit the cycle generator. `field_direction`
  is normalized. The backend must start at zero field.
- A converged state seeds the next one. For a sign change or a jump larger
  than `jump_threshold` times the running peak, the solver discards the
  trial, bisects the interval and replays from the last accepted state.
  `field_refinements` bounds subdivision. Check the actual fields in
  `<prefix>_loop.dat`. Restart an interrupted run with `canvas task.in --resume`.
  Keep the initial structure, model, settings and `_loop_checkpoint.json`.
- Inspect `_ferroelectricity.json` and `_field.extxyz` together. The projected
  polarization follows the signed field axis. A continuous, unique zero
  gives an interpolated coercive field. A discontinuity gives a bracket.
  Multiple candidates are retained. A plateau requires at least three
  distinct fields in the final fifth of a branch with a spread within
  `plateau_tol` of the endpoint magnitude. Only paired, closed, oppositely
  poled reversing branches with plateaus qualify for remanence. A measured
  zero-field value by itself is insufficient.
- Closure compares endpoint polarization, relative lattice change and
  fractional site differences modulo a common translation and periodic
  images. Inspect each residual against `closure_tol`. No segment is added to
  close an open path. Integrate E dM with M the projected cell dipole and
  normalize by the **initial** periodic measure. The area units are J/m³,
  J/m² and J/m for a bulk cell, sheet and wire, respectively. Signed work
  and the absolute area of measurement cycles are reported separately.

`PLOT.in` controls separate polarization, strain and relative electric
enthalpy plots. Repeat with a finer sweep and tighter relaxation before
interpreting a feature. A unit-cell continuation has no sweep frequency
or domain kinetics. Small residual areas can be numerical.
### Check for a symmetry-trapped branch

A small force does not establish positive curvature. For the high-field
[BaTiO3 input](../../examples/hysteresis_BaTiO3/poled.json), inspect all
three polarization components. In the first return to zero, independent
optimizers can differ by whether they develop transverse polarization. Test
opposite displacements along a soft direction and compare the energy and
nontranslational Hessian eigenvalues. Retain the original scan and report
the warm-up and measurement cycles separately. See the
validation record (local archive `benchmark/validation_runs/p12-p13-2lMA0th4/REPORT.md`).

## Finite-temperature polarization (P14)

Start in [temperature_scan_BaTiO3](../../examples/temperature_scan_BaTiO3)
or [temperature_scan_PbTiO3](../../examples/temperature_scan_PbTiO3) with
the trusted MACEField-MH-1 checkpoint in the repository's models directory.
Choose one of `canvas task.in`, `canvas --run task.json` or `python run.py`.
For MCP, use the task JSON as the request to `execute_request` in a permitted
working directory containing the inputs and model. Set the potential path
relative to that directory. The direct CLI exposes the parameter names below
under `--ferroelectricity` with underscores changed to hyphens.

In `fe_mode = temperature_scan`, `polar_temperatures` gives independent target
temperatures in K. Each replica starts from the supplied polar geometry.
The Bussi NVT default fixes the lattice. Set `polar_ensemble = npt_mtk`
to use compression-positive `polar_pressure` (default 0 GPa) and choose
`polar_cell_mode` from isotropic (default), anisotropic or flexible.
Use a fully periodic 3D cell. The model field in V/Å is held fixed during
the dynamics and the dipole evaluation.

| Control | Default | Meaning |
|---|---|---|
| `polar_supercell` | [1,1,1] | Diagonal repeats of the online starting cell |
| `polar_seeds` | [42] | Distinct base seeds, with independent streams by temperature index |
| `polar_steps`, `polar_timestep` | 100, 1.0 | Steps per replica including equilibration, time step in fs |
| `polar_interval`, `polar_equil` | 1, 0 | Store step zero and multiples of the interval. Discard steps below the cutoff per replica |
| `polar_block` | 4 | Production samples per block for the standard error |
| `polar_axis` | [0,0,1] | Cartesian projection direction, normalized internally |
| `reversible_branch` | false | User confirmation of a reversible single-phase branch for local linear fits |

The instantaneous dipole is in e Å. For volume in Å³ the laboratory
polarization in C/m² is

$$
\mathbf P_t=16.02176634\,\mathbf p_t/\Omega_t,\qquad
\bar P_\parallel=N^{-1}\sum_{t=1}^{N}\hat{\mathbf n}\cdot\mathbf P_t .
$$

For the co-rotating projection the axis becomes
$R_t\hat{\mathbf n}$, where $R_t$ is the polar rotation of $F_t$ defined
by row lattices $A_t=A_0F_t^T$ relative to the first frame. Average the
vector and magnitude separately. Reversals can cancel the signed mean.
Inspect `samples` in `<prefix>_ferroelectricity.json` for times, instantaneous
temperatures, volumes, vector distributions and production flags.
`replicas` includes complete block means, omitted tail size for blocking,
and the initial-positive-pair autocorrelation estimate in samples.
The overall mean uses all retained frames per replica and weights replicas
equally. Its error estimate uses the spread of independent replica means,
or the complete-block error for a single replica. Missing estimates are null.

For target temperatures in the same field and mechanical ensemble the
conditional least-squares slope in C m⁻² K⁻¹ is

$$
p_\parallel=\frac{\sum_i(T_i-\bar T)\bar P_{\parallel,i}}
{\sum_i(T_i-\bar T)^2}.
$$

The primary fit uses three temperatures. Five-point fits, when available,
check window sensitivity. Endpoint windows shift inward. Repeated windows
are drawn once. The vertical 95% interval uses independent replica errors
and a Welch–Satterthwaite t approximation. The program withholds a fit
without confirmation, with too few temperatures, or with a sign reversal
within or across replicas or temperatures. Check for structural transitions
even when the sign stays fixed. A fit on a short trajectory does not establish
a thermodynamic derivative. The three plots are `polar_time`,
`polar_temperature` and `pyroelectric`, each prefixed by
`<prefix>_ferroelectricity_` and governed by PLOT.in.

Restart online sampling with `canvas task.in --resume`. A matching
`<prefix>_polar_checkpoint.json` and the intact committed trajectory prefix
are required. An unfinished replica is regenerated from its original seed.
After an online calculation, `canvas --run offline.json` reads
`sample_polar.extxyz` without a model or POSCAR. For external frames supply
a periodic Lattice, species, Cartesian positions in Å, stable site order
or integer IDs, Time in fs, and an equally spaced production series.
Use contiguous integer `polar_run` groups, step, target_k, seed, equil,
ensemble, cell_mode, pressure_gpa and field_v_a as in the generated file.
Stored Cartesian dipoles require `dipole_e_a` and `dipole_source`. To
recompute them, supply the same MACE-Field potential and set
`polar_reinfer = true`. Model and head must match recorded metadata.
An energy or force trace alone cannot determine polarization.

## Local polarization and periodic domains (P15)

Run `canvas task.in` in [local_polarization_BaTiO3](../../examples/local_polarization_BaTiO3)
or [local_polarization_PbTiO3](../../examples/local_polarization_PbTiO3).
For a time series, run `canvas --run local.json` after the P14 example.
Set `fe_mode = local_polarization`. Use an ideal five-site ABO3 reference
(`polar_reference`), `b_site` (default Ti), and positive diagonal
`polar_supercell` repeats matching the input. The periodic B-sublattice
phase fixes the origin modulo a primitive translation. Site matching uses
minimum-image Cartesian distances. Ambiguous assignments, a changed
topology, and non-bijective maps stop the analysis. Use this method for
small deformations that preserve the reference sites.

Supply a full five-site `born_file` in reference atom order, or use
`local_model_born = true` for the model response at the reference.
The local change in C/m² is

$$
\Delta P_{\ell i}=\frac{16.02176634}{V_\ell}
\sum_{\kappa\alpha}w_{\ell\kappa}
(R Z^*_\kappa R^T)_{i\alpha}\Delta u_{\kappa\alpha}.
$$

Here $i$ indexes polarization, $\alpha$ indexes atomic displacement,
$Z^*$ is in elementary charges, $V_\ell$ is the current cell volume
divided by the number of local cells in Å³, and nonaffine displacements
in Å exclude the mean translation. Each B site has unit weight,
each shared O face has weight 1/2 and each A corner has weight 1/8.
The sum is checked against the full linearized dipole.
`direct_p` uses the full model relative to the ideal reference at the
current lattice. `residual` is direct minus linear and is kept separate.
With neither charge source the only vector is B displacement relative to
the mean of its six oxygen neighbors in Å.

By default the two directions are the signs of `polar_axis`. Override
with a flat list of Cartesian triples in `domain_axes`. Vectors must meet
`domain_threshold` (default 0.01 in the reported units) and match exactly
one cone of half angle `domain_angle` (default 30 degrees). Label zero
is unclassified and contributes to the reported fractions. Clusters join
across periodic faces. `wall_axis` selects a fractional plane normal
(0, 1 or 2, default 0). Distances start at the first reference B plane.
The signed plane average determines periodic zero crossings. Width is
the interpolated 10–90% distance only for a monotone transition with
two interior samples and resolved plateaus on both sides. A null width
means insufficient resolution. For multiple domains in one plane a
plane average can hide walls. Inspect `samples` for each frame's indexed
vectors, atom map, clusters, fractions, normals and wall diagnostics.
The `vectors`, `domains` and `wall_profile` plots show the last frame.

Replay both modes with the P14/P15 regression (local archive `benchmark/polar/README.md`).
The small examples test normalization, statistics, mapping and numerical
agreement. Quantitative applications require separate checks of the model,
size, ensemble, trajectory length and reference choice.

## Phase transitions and electrocaloric response (P16 and P17)

For a first calculation use the archived state points, which require no
model file. From the repository root, open one of the four example
directories and run a single request.

```bash
cd examples/phase_transition_BaTiO3
canvas task.in
```

- [BaTiO3 transition](../../examples/phase_transition_BaTiO3/README.md)
  and [PbTiO3 transition](../../examples/phase_transition_PbTiO3/README.md)
  use independent heating and cooling histories.
- [BaTiO3 electrocaloric](../../examples/electrocaloric_BaTiO3/README.md)
  and [PbTiO3 electrocaloric](../../examples/electrocaloric_PbTiO3/README.md)
  use independent temperature starts and matched switching controls.

From the BaTiO3 phase example use `canvas --run workflow.json` to analyze
both grids on one shared structure. Each node emits its own
`ferroelectricity_result`. Keep the two example directories together.
A change of initial structure requires new sampling.

The equivalent single-mode JSON and Python requests are `canvas --run task.json` and
`python run.py`. The MCP `execute_request` tool takes the same JSON in
an approved workspace containing the files. For direct CLI use the
command in the example README. `canvas --describe ferroelectricity` lists
the parameters and `canvas --template ferroelectricity --format json`
prints the shared schema defaults. The example files explicitly choose
the mode. Inspect `sample_ferroelectricity.json` and the separate PLOT.in
figures before changing the protocol.

### Acquiring or reusing a grid

The `polar_grid_file` input is a CANVAS thermal ensemble archive. It
stores cell geometry, masses, model identity, sampling conditions,
branch, replica, random stream, instantaneous lattice, positions, electric
enthalpy, kinetic energy, dipole and temperature. Phase grids also store
the fixed-ion relative permittivity. Caloric grids may include isolated
switching traces. Keep the original POSCAR and all sampling parameters
with the grid. Data-only replay accepts no model. An ordinary ExtXYZ or
a field loop lacks the required state-point data.

To acquire fresh trajectories run `canvas --run sample.json` with the
trusted MACEField-MH-1 weights installed. This request uses a zero-field
backend and writes `live_polar_grid.json` and `live_ferroelectricity.json`.
Use a fresh directory for each protocol. A subsequent replay can point
`polar_grid_file` at this new grid with the same structure and protocol.

Both modes require fully mobile, periodic 3D structures, three or more
increasing `polar_temperatures` in K, and the P14 integration, cell and
replica controls. `field_values` are signed V/Å along the normalized
Cartesian `field_direction` (default z). Adjacent fields reuse the same
random streams within each replica to reduce comparison noise. Distinct
seeds define the independent starts. The initial kinetic distribution is
sampled with translation removed. The first `polar_equil` steps of every
segment are excluded. A target temperature is a thermostat setting.
Check actual temperatures and equilibration in the raw archive.

### P16 — finite-cell transition diagnostics

Set `fe_mode = phase_transition`. The field list defaults to zero. To
measure the finite-field response include both signs of the same small
field and zero. Heating and cooling start independently from the supplied
structure at opposite ends of the temperature range. Within a branch
coordinates, lattice and velocities are inherited at each step in target
temperature. Thermostat and barostat states restart at each temperature.
For a local-order check supply `polar_reference` and `born_file` as in P15.
The local partition is available only for compatible ABO3 topologies.

For electric enthalpy with field derivative $-M_j$, the response of
$P_i=M_i/V$ on a sampled isothermal branch is

$$
\chi^{\mathrm{fluc}}_{ij}=
\frac{\langle P_i M_j\rangle-\langle P_i\rangle\langle M_j\rangle}
{\varepsilon_0 k_{\rm B} T}.
$$

Use moments in C m, instantaneous volume in m³ and target temperature in K.
At fixed volume this reduces to the moment covariance divided by
$\varepsilon_0 V k_{\rm B}T$. The dimensionless relative permittivity is

$$
\varepsilon_{r,ij} = \langle\varepsilon_{\infty,ij}\rangle
                      +\chi^{\mathrm{fluc}}_{ij}.
$$

The fixed-configuration term already contains the identity. For unit field
axis $n$, `chi_axis` is $n^T(\varepsilon_r-I)n$. The independent field
estimate uses the difference of the two mean polarizations projected on
$n$, divided by $2\varepsilon_0 E$ with $E$ in V/m. Field histories and
fluctuations need equilibrium sampling before these estimates should agree.

Inspect `scans` for the component distributions, mean polarization vector,
mean magnitude, cell lengths, c/a, angles, energy, domain fractions,
response tensors, block errors, sampled peaks, changes and suggested
follow-up intervals. Profiles use the configured frame and field axis.
The heuristic `phase_threshold` defaults to 0.05 C/m². Net order below
the threshold with large instantaneous magnitudes is tagged as cancellation.
Resolved mixed domains and sign reversals receive separate labels. For
polar-to-polar steps, changes of at least 30 degrees are flagged for
inspection. Weak order alone cannot identify a space group.

A candidate Curie point requires zero field, `equilibrium_confirmed = true`,
local-order evidence, at least two seeds, resolved block errors, an
estimated effective sample count of at least ten per state, a unique
interior maximum adjacent to one loss of order, and the same sampled
peak for all replicas and both directions. This is a conservative
finite-cell screening rule. The program returns null and lists reasons
when it fails. Finite-field peaks are characteristic temperatures only.
Run different `polar_supercell` sizes separately. No thermodynamic-limit
extrapolation is performed. The six plots are order, distribution,
lattice ratio, electric enthalpy, susceptibility and transition intervals.
An unresolved row has no bracketed feature to draw.

### P17 — field-induced entropy and temperature changes

Set `fe_mode = electrocaloric`. Supply a monotone field list and explicitly
set `reversible_branch = true` only for a reversible single-phase branch
or for a clearly identified diagnostic calculation. Each temperature has
a fresh initial state. Test reversibility independently. The code rejects
a field loop and checks for projection reversal, but these checks cannot
detect every irreversible path.

With mass $m$ in kg the conjugate response is $m_\parallel=n\cdot M/m$,
in C m/kg. Using total dipole preserves volume changes. The mass-specific
heat capacity follows from the variance of the physical thermal potential

$$
H_X=U_{\mathcal E}+K+p_{\mathrm{ext}}V,\qquad
c_{\mathcal E,X}=\frac{\mathrm{Var}(H_X)}{m k_{\rm B}T^2}.
$$

Drop the pressure term at fixed cell. At constant pressure use the target
pressure, positive in compression. The model electric enthalpy already
includes the field interaction. Neither thermostat nor barostat fictitious
energy enters the variance. The shared MD estimator returns J/(mol-atom K)
and is converted using the number of atoms per simulation cell and its
mass. It samples a classical finite system with the actual constrained
degrees of freedom. It does not supply a quantum heat capacity.

On a fixed mechanical boundary $X$ define
$g=(\partial m_\parallel/\partial T)_{\mathcal E,X}$. The two integrations are

$$
\Delta s(T)=\int_{E_1}^{E_2}g(T,E)\,dE,\qquad
\frac{dT}{dE}=-\frac{T g(T,E)}{c_{\mathcal E,X}(T,E)}.
$$

Field coordinates are converted to V/m. Piecewise trapezoids give
`delta_s` in J/(kg K). The adiabatic solver updates temperature along the
field using piecewise bilinear interpolation, starting at `ec_start_k`
(default middle temperature). Read `delta_t` in K and inspect `path`.
A nonpositive or missing heat capacity suppresses the full temperature
change. An out-of-range path stops at the grid boundary. A missing column
or polarization reversal terminates the valid prefix. Where a complete
interval precedes the failure, inspect `partial` for that interval alone.
No usable starting interval is an input error.

The derivative uses the three-temperature local fit with shifted endpoint
windows. Three input temperatures therefore give one shared slope.
Five-point and coarser-field estimates are included when available.
`ec_bootstrap` defaults to 100 draws, resampling replicas and complete
blocks with matched indices across fields. At least two blocks of two or
more samples are required. Inspect the number of valid draws and verify
decorrelation before using the standard error.

For fixed-cell direct checks, set `ec_ramp_steps` to positive lengths such
as [2, 4] for a smoke test. The default disables direct ramps. At both
field endpoints use independent temperature starts at `ec_start_k`.
Switch off the thermostat, hold the initial field, change it in equal
increments, and hold the final field. `ec_hold_steps` defaults to 20 per
hold. The temperature difference uses the last half of each hold.
At every field change the energy difference at unchanged positions
contributes to the external work

$$
W=\sum_j [U(q_j,E_{j+1})-U(q_j,E_j)],\qquad
D=(K+U)_t-(K+U)_0-W.
$$

Compare drift $D$ in eV/cell, the matched zero-ramp control, heating and
cooling rates, and the last-hold temperature trend. `control_corrected_k`
is the difference between ramp and fixed-field temperature changes. A
short hold can be dominated by the initial thermal transient. The output
figures show mass dipole, its temperature derivative, specific heat,
entropy change, the adiabatic path and, when requested, switching traces.

For both modes `equilibrium_confirmed` defaults to false. Such results
have status `diagnostic`. Changing the flag does not increase sampling or
validate a model. See the regression archive (local archive `benchmark/validation_runs/phase_ec_rkHTJT0g/REPORT.md`)
for the four short-run examples, independent checks and limitations.

## Neutral domain walls and migration (P18)

Run [BaTiO3](../../examples/domain_wall_BaTiO3/) or
[PbTiO3](../../examples/domain_wall_PbTiO3/) with a zero-field MACE-Field
checkpoint. Use `fe_mode = domain_wall` for construction or constrained
excess energies. Use `fe_mode = wall_migration` for an adjacent-layer
hop. The fixed, fully periodic input is a polar tetragonal five-site ABO3
cell with no frozen coordinates. The ideal `polar_reference` must use the
same lattice, species and order. Select the B element with `b_site`.
The method assumes a common continuous polarization branch. It does
not model compensating carriers or charged walls.

### Screen the parents and migration endpoints

The [free PbTiO3 twin](../../examples/wall_migration_PbTiO3/) uses
`wall_stability = auto`. In `wall_migration` the solver tests both relaxed
polar variants at matched strain before preparing the band. It then tests
both stationary wall configurations. For `domain_wall`, set
`wall_stability = gamma` to check just the two parent variants.
`wall_stability = skip` explicitly omits this diagnostic. A skipped
calculation supplies no evidence of dynamical stability.

At fixed lattice and zero field the phonon displacement engine builds
the complete zone-center Hessian with step
$h$ = `polar_displacement` (default 0.001 Å). It symmetrizes reciprocal
force constants and applies the translational sum rule before selecting
mobile coordinates. For diagonal Cartesian mass matrix $M$ in amu,

$$
H_{i\alpha,j\beta}=-\frac{F_{j\beta}(+h\,e_{i\alpha})-
F_{j\beta}(-h\,e_{i\alpha})}{2h},\qquad D=M^{-1/2} H M^{-1/2}.
$$

The two projected problems give different observables. The smallest
eigenvalue of $H$ is the minimum curvature in eV/Å². For $D$ the signed
cyclic frequency in THz is $15.6333023\,\mathrm{sgn}(\lambda)\sqrt{|\lambda|}$.
Exclude only translations allowed by the mask, weighted by $\sqrt{M}$ for
$D$. A freely translating 120-site cell has 357 internal modes. Pinning
an entire site removes all three rigid translations from the allowed
space, so all remaining mobile modes must be checked.

Inspect `*_wall_stability.json` on failure. A mode below −0.0001 THz
is imaginary. An internal frequency within ±0.0001 THz is unresolved.
Either case, or nonpositive minimum curvature, blocks migration. The
reported mode is the lowest-frequency Cartesian displacement normalized
to unit Euclidean norm. A Γ check excludes neither longer-period
instabilities nor homogeneous strain instabilities. No directional
nonanalytic LO correction is applied.

With `wall_start` and `wall_final`, provide **both** relaxed structures
in generated site order and registry. The solver checks atom identities,
cell, mask, fixed coordinates, mobile forces and motion before using
the supplied endpoints. Omit both paths for ordinary relaxation. Keep
`wall_relax = true` in either case. Set `resume_calc = true` to resume
the individually fingerprinted phonon and band checkpoints. Use a
fresh directory when changing the model, endpoints or numerical setup.

### Geometry and reference energy

Let $x$ be a basal axis (`wall_axis = 0` or `1`) and $z$ the polar axis.
A 180° wall reverses the polar component at constant lattice. For a
nominal 90° twin the normal is parallel to $c x+a z$. The two variants
share the translations along the remaining basal axis and $-a x+c z$.
Reflection of the tangential polar component exchanges the two normal
steps and the corresponding oxygen sites. The code checks the two plane
nets with the interface matcher, relaxes the variants separately and
checks the actual angle and bound charge. A tetragonal twin need not
make exactly a right angle.

`wall_periods = [3, 4, 6]` requests separate cells of $2n$ B layers,
each with two walls. The in-plane multipliers are `wall_repeat = [1, 1]`.
`wall_center` places the initial boundary through a B plane (`site`) or
between adjacent B planes (`between`). Set `wall_relax = false` to build
a cell after relaxing its bulk references without reporting a formation
energy. With `wall_pin = true`, both domain cores are clamped by default.
The selected planes change the variational problem. Compare like constraints.

$$
\sigma_b=(\mathbf P_1-\mathbf P_2)\cdot\hat n,\qquad
\bar\gamma=16021.76634\,
\frac{U_{\rm cell}-n_1u_1-n_2u_2}{2\lVert\mathbf a_2\times\mathbf a_3\rVert}.
$$

Here $u_i$ is in eV per formula unit, each wall area is in Å² and the
mean is in mJ/m². A negative excess sets `check_reference`. Examine the
bulk phase, constraint and competing structures before interpreting it.
The pair average cannot resolve two inequivalent walls separately.

The local order parameter uses the common ideal parent Born tensors
in Cartesian coordinates and the local displacements from the piecewise
coherent reference. An A site contributes to eight cages and a face O
to two. The projection onto the switching direction is a linear proxy
for the polarization, in C/m². The coordinate is the B-layer material
coordinate. The zero crossing locates each wall. The 10–90% width
requires resolved plateaus and internal samples. A null width is
unresolved. Lost, reversed or inconsistent domains invalidate the pair.

### Constrained migration

Choose one value of `wall_periods` and set `wall_relax = true`. For
180° walls, keep `wall_pin = true`. Use `wall_motion = single` to advance
the second wall, or `pair` to advance both. A fixed-cell 90° twin
requires `pair`. Its two coherent domain variants have equal normal
step lengths but different tangential steps. With the origin used by
the builder, advancing both walls by one layer changes the first core
registry by the difference of the two layer vectors, leaving the second
core stationary. For the tetragonal lattice constants $a,c$ in Å,

$$
\Delta\mathbf r_1=\mathbf s_2-\mathbf s_1,\qquad
\Delta\mathbf r_1\cdot\hat{\mathbf n}=0,\qquad
|\Delta\mathbf r_1|=\frac{|c^2-a^2|}{\sqrt{a^2+c^2}},\qquad
\Delta\mathbf r_2=0.
$$

Choose the mechanical boundary before running the calculation. Start
from `twin_hop.in` in a clean example directory, set `wall_periods = [12]`
and `switch_steps = 400`, then run `canvas twin_hop.in`. The following
settings select different physical constraints. The solver never changes
them on failure.

| Input for a 90° pair | Fixed sites in both endpoints and the band |
|---|---|
| `wall_pin = true`, `wall_anchor = both` (default anchor) | Core planes $\lfloor n/2\rfloor$ and $n+\lfloor n/2\rfloor$, numbered from zero. Clamping their relative displacement can drive the target back. |
| `wall_pin = true`, `wall_anchor = stationary` | Only the second plane, whose registry is common to the two ideal endpoints. The first domain can shear. Use $n\ge4$ for a site-centered wall. |
| `wall_pin = false`, omit `wall_anchor` | All ions move. Subtract the mean Cartesian minimum-image displacement before band construction. The fixed-plane `wall_curvature` test is unavailable. |

The fixed cell and three-dimensional periodicity are common to all
three cases. Both core signs are checked even for mobile planes.
The two endpoints relax independently. Check the same fixed atom
indices and positions modulo lattice translations, and two crossings
in every lateral column. Each advancing wall must move strictly between
0.5 and 1.5 layers. Coincident endpoints, lost domains and failed hops
stop the calculation before NEB.

For 90° migration the endpoint test also tracks the B ion relative to
its six oxygen neighbors. Project the mean of the six minimum-image
O-to-B vectors onto the switching axis, average within each layer and
track the two periodic zero crossings. The same one-layer travel test
must pass for both the Born-charge profile and the cage displacement.
`final_relaxation.cage_travel_layers` records the two structural shifts.
This conservative check assumes the twin is visible in B-site
off-centering. If the cage signal cannot resolve two walls, the path
is rejected. The check does not certify other order parameters.

For the 120-atom PbTiO3 control (`pt_head`, zero field, 0.003 eV/Å),
`wall_anchor = stationary` gives 0.9977 and 0.9967 layers from the
polar profile and 0.9970 and 0.9971 from the cages. The corresponding
BaTiO3 target fails the cage test. A force-converged endpoint alone
does not establish a barrier. See the boundary controls (local archive `benchmark/validation_runs/twins-1798502780712/REPORT.zh.md`).

$$
\Delta U_\pm=U_{\max}-U_{\rm initial/final},\qquad
\Delta\gamma_\pm=16021.76634\frac{\Delta U_\pm}{N_{\rm moving} A}.
$$

`switch_images` counts interior images. Check `switch_force_tol` (eV/Å),
`switch_steps`, image count and endpoint stability independently. With
`wall_curvature = true`, central force differences of step
`polar_displacement` (Å) give the mass-weighted fixed-plane spectra
at both endpoints and the maximum. A constrained first-order assignment
requires a peak raw mobile force below tolerance, stable endpoints, one
unstable mode at the maximum and negative tangent curvature. Without these checks, quote only the energy rise on
the computed path. Even a constrained Γ saddle needs further size and
wave-vector checks before a material-specific interpretation.

### Inspect the results

The result JSON stores the reference data, layer vectors, center positions,
width diagnostics and signed energies. A single-size task exposes its
built or relaxed starting wall on the workflow `structure` port. The
migration output also includes `*_final.vasp`, `*_images.extxyz`,
`*_walls.dat` and the CI diagnostics. Separate figures for the profile,
excess, energy along the path and center travel use `PLOT.in`.
See the validation record (local archive `benchmark/validation_runs/domain_wall_b4xQJubP/REPORT.md`).

## Polarization work and storage efficiency

Use the existing hysteresis workflow with a sequence containing zero field
at every polarity change. An explicit unipolar **field_values** sequence
can start at zero, reach the peak and return to zero. After equilibration
check each measurement cycle for closure and repeatability. Open and warm-up
cycles have no **storage** record. The record separates positive and negative
field lobes of bipolar or double loops without assuming the phase identity.

For the conjugate density $p=P_\parallel M/M_0$ the code integrates in
sample order, using $W_{in}=\int_{|E|\uparrow}E\,dp$ and
$W_{rec}=-\int_{|E|\downarrow}E\,dp$. The zero-based **charge_edges** and
**discharge_edges** list the start index of each integrated step.
The signed **p_at_peak**, **p_remanent** and **delta_p** use the same
reference measure. **loss** is the difference between input and recovered
work. **work_residual** compares this with the independent closed-cycle
sum. Units follow **area_unit**, in J/m, J/m² or J/m³.
**efficiency_percent** is $100W_{rec}/W_{in}$ for complete cycles with
positive input and consistent passive work. Missing zero samples, ambiguous
holds, negative recovery or inconsistent loss withhold efficiency.
Review field steps, jumps and changes between cycles before using these
values. Quasistatic polarization work excludes vacuum displacement-field
energy and gives no breakdown field. See analytic cases (external reference `src/tests/test_electric_paths.py`).

## Comparing wall sizes and anchors

From the existing [BaTiO3 example](../../examples/domain_wall_BaTiO3/)
use the same polar structure, nonpolar reference and zero-field potential.
For a 90° pair, start with static walls before requesting migration.

~~~python
from canvas.ferroelectricity import run_wall_scan
parameters = dict(fe_mode="domain_wall", wall_angle=90, wall_motion="pair",
                  polar_reference="reference.vasp", auto_plot=False)
rows = run_wall_scan(struct, potential, parameters, widths=[4, 6],
                     repeats=[[1, 1], [2, 1]], anchors=["both", "stationary", "free"],
                     directory="twins")
~~~

Use a new directory for every scan. The **scan.json** table retains separate
rows for each anchor, layers per domain and lateral repeat. For 180° migration
use **wall_motion="single"** and **anchors=["both"]**. Each combination
has its own native files. Check domain survival, both centers, widths and
signed wall energy in mJ/m². With pins the external reaction is minus the
raw potential force on each fixed component (one-based atoms, eV/Å).
Free endpoints have no reaction measurement. After migration both saved
endpoints must have identical constrained sites and positions. An ambiguous
peak, failed hop, disappearing domain or unresolved endpoint leaves the
scan barrier empty. Compare sizes only within one boundary condition.
The scan does not establish convergence from a fixed number of points.
The control tests (external reference `src/tests/test_wall_scan.py`) cover geometry, reaction
sign and rejection paths. Physical controls remain material specific.

## Cubic-parent thermodynamic parameters

Use **fit_cubic_landau** with Cartesian P (C/m²) and zero-field free energy
differences (J/m³) relative to the same cubic P=0 phase at each T. Supply
the reference name and **clamped** or **free** boundary. The six inversion-even
cubic invariants through degree six are listed with the coefficients, without
factorial prefactors. Static distortions yield a static fit. Independent
constrained free energies at multiple temperatures allow a linear slope
for each coefficient. Inspect rank, conditioning, residuals and held-out
directions. **phase_candidates** compares a supplied finite polarization
grid under a field in V/m. Repeat over T, field and strain to track ties and
minima. Finite-grid minima do not certify global continuous stability.

**electrostriction** fits relaxed engineering strains relative to P=0 to
the six products $(P_x^2,P_y^2,P_z^2,P_yP_z,P_xP_z,P_xP_y)$.
Use its Q (m⁴/C²) with positive stiffness C (Pa) only for a clamped fit.
For spontaneous strain $\eta_0=QPP$ the added term is
$\eta^TC\eta/2-\eta^TC\eta_0$. The omitted constant keeps the clamped
energy unchanged at zero strain. Unspecified components relax at zero
stress. Fix zero-based indices 0, 1 and 5 for (001) biaxial epitaxy.

**wall_gradient** consumes periodic **profile** records from neutral 180°
walls plus cell excess energy (eV), single-wall area (Å²), count, common
boundary and per-wall bulk, elastic and electrostatic contributions (J/m²).
The 10–90% widths retain unresolved flags. Integrating
$G(\Delta P/\Delta x)^2/2$ on periodic edges determines one positive G
(J m³/C²). Records marked **held_out** test the remaining wall energy.
This scalar cannot identify a full gradient tensor.

**pyroelectric** differentiates clamped polarization, engineering strain and
an independent constant-stress polarization within each phase. Supply
piezoelectric slopes in the same polarization and strain convention.
The sum of primary and secondary terms has units C/(m² K). Single-point
phases stay unresolved. See worked controls (external reference `src/tests/test_fe_material.py`).

## Film, texture and mechanical controls

**series_capacitance** uses a uniform film of thickness t and background
absolute permittivity ε in series with a positive electrode capacitance per
area C. Given the intrinsic local energy density $f(P)$, its stationary
branch satisfies $E=f'(P)$, $D=P+\epsilon E$ and $V=tE+D/C$. Stability
at fixed bias requires both $1+\epsilon f''>0$ and positive total inverse
differential capacitance. Negative film capacitance alone cannot certify a
stable device. Finite differences near endpoints are one-sided.

**texture_charges** uses a Cartesian [x,y,3] grid with open or periodic
boundaries. It sums principal phase differences around each plaquette and
two oriented solid angles per square. Small polarizations and ambiguous
antipodal edges remain masked. Open patches need not give integer charge.
Check grid convergence and the dependence on the chosen floor.

For **mechanical_caloric**, pass paired loading and unloading on identical
ascending load (Pa) and temperature (K) grids. Supply a branch tolerance
in the measured units. Tension uses engineering strain and reference density
in kg/m³. Positive hydrostatic pressure uses specific volume in m³/kg with
a negative thermodynamic conjugate. Supply heat at constant load in J/(kg K).
Only a reversible single-phase window is admissible. Integration shares
the electrocaloric thermal interpolation and bounds. See
checks (external reference `src/tests/test_electric_extensions.py`).

For local order, supply a mapped cell grid to polar_order and give the origin,
boundary and fractional reciprocal vectors. In a periodic supercell fix the
image cut. octahedral_order fits right-handed octahedra with axes defined by
opposite ligand pairs. The Glazer label uses equal-amplitude letters assigned
in Cartesian order. A mixed periodic pattern remains unresolved.
wall_pinning compares a continuously tracked wall with a defect-free control
at fixed area and constraints. Residence in the periodic defect shell assumes
linear interpolation between resolved centers. Residence alone does not
establish pinning causality, a barrier or an ageing rate.


## Switching on a matched pair of migration paths

Use energies per cell from a verified single-step wall path. Optional pinned images
must describe equivalent wall motion and the same active area. For a field in V/m,
use continuous projected dipoles in e Å. During each constant pulse,
$dp/dt=k_+(1-p)-k_-p$. The example replays a PbTiO₃ path. Its trial frequency and
temperature illustrate the two-state approximation. The example does not determine a
defect barrier or an experimental switching time.

Run the [wall_kinetics request](../../examples/analysis_controls/wall_kinetics/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
