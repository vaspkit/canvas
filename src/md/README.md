# Molecular dynamics: implementation and validation

Existing INPUT names, aliases and public integrator class names remain supported.
No additional INPUT setting is required to enable the corrections.

## Production sampling

Thermodynamic histories include every production step. Only steps selected
by `trajectory_interval` retain copies of the particle arrays. The public
`get_state()` method still returns an independent snapshot. Native
[MACE inference](../potentials/README.md#repeated-mace-inference) can reuse
fixed-cell neighbor candidates. Pressure control retains the full stress
evaluation and rebuilds geometry after cell changes. Keep the original
installation when resuming a checkpoint bound to an older implementation.

## Green-Kubo heat transport

Enable `calculate_thermal_conductivity = true` in `[md]` for native LJ,
EAM or local MACE. The default is off. Use unconstrained fixed-cell NVE
with at least two atoms and three uniformly spaced frames. Choose one
response for the saved structure.

| `heat_response` | Geometry | Output |
|---|---|---|
| `bulk` (default) | One species, 3D | Full correlation, running tensor and isotropic plateau screen |
| `onsager` | Mixture, 3D | Symmetric tensor at zero independent species mass flux |
| `sheet` | Two periodic axes | In-plane sheet conductance in W/K. Positive `heat_thickness_a` also gives W/(m K) |

For a mixture, the last species in lexical order has dependent mass
current in the center-of-mass frame. Integrate the full energy and
species correlation matrix, then symmetrize it. The constrained block
is $L_{EE}-L_{EM}L_{MM}^{-1}L_{ME}$. Only solve when the smallest
mass-block eigenvalue exceeds $10^{-12}$ times the largest positive
one. Unresolved cutoffs produce JSON `null`. See the
[convective invariance derivation](https://arxiv.org/abs/1808.03341).

The two rows in `basis_rows` for a sheet are orthonormal, starting
along the first periodic vector. Normalize by the cross-product area.
A thickness of zero omits the thickness-based curve. Both special
responses report finite-cutoff diagnostics without claiming a plateau.
Use [driven transport](../atomistic/README.md#driven-heat-transport)
for homogeneous forcing and two baths.

`heat_max_lag` counts saved intervals. Zero selects half the frame count
rounded down. The interval is `traj_interval` times `timestep_fs`.
Re-evaluating every saved frame adds one site calculation per frame.

![Green–Kubo conductivity — NVE frames, Heat current, Correlation, Conductivity](figures/md_1.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Check potential and NVE settings] --> B[Save frames]
    B --> C[Remove center of mass velocity]
    C --> D[Compute atomic energies and virials]
    D --> E[Heat current]
    E --> F[FFT correlation tensor]
    F --> G[Trapezoidal integral and plateau screen]
    G --> H[JSON and optional separate plots]
```

</details>

With peculiar velocities $\mathbf u_i=\mathbf v_i-\mathbf v_{\rm CM}$,
$K_i=m_i|\mathbf u_i|^2/2$ and [site terms](../potentials/README.md),
the extensive current and the kinetic temperature are

$$
\mathbf J=\sum_i[(U_i+K_i)\mathbf u_i+W_i\mathbf u_i],\qquad
T=\frac{2\langle\sum_i K_i\rangle}{(3N-3)k_B}.
$$

For $M$ frames and lag $l$, zero-padded FFTs evaluate the following
correlation without subtracting the sample mean. Integration uses SI units.

$$
C_{ab}(l)=\frac{\sum_{k=0}^{M-l-1} J_a(k)J_b(k+l)}{M-l},\qquad
\kappa_{ab}(t)=\frac{1}{Vk_BT^2}\int_0^t C_{ab}(s)\,ds.
$$

For the single-species bulk calculation, the scalar is $\mathrm{tr}(\kappa)/3$. The JSON includes current in eV Å/ps,
flux density in W/m², correlations, origin counts, the full running tensor
and scalar in W/(m K). Volume enters the integral once. For metals this
estimator excludes electronic heat transport.

Read `result.thermal_conductivity` or `<prefix>_thermal_conductivity.json`
in `analysis_output_dir` (default prefix directory). With `auto_plot`,
heat current, HCACF and running conductivity use separate files and the
shared plot configuration. To replay with the same potential and masses,

```python
from canvas import MDResult, compute_thermal_conductivity

saved = MDResult.from_extxyz("md_trajectory.extxyz", ensemble="nve")
data = compute_thermal_conductivity(saved, potential, max_lag=12)
```

For an existing extensive current array of shape `(M, 3)` use
`canvas.heat_correlations(current, interval_fs, volume_a3, temperature_k)`.
See the [examples](../../examples/md_thermal/README.md) and
paired comparisons (local archive `benchmark/md_thermal_20261212/README.md`).

### Reading the plateau diagnostic

The cutoff window spans the upper half of lags 1 through
$\min(l_{\max},\max(1,\lfloor(M-1)/8\rfloor))$. A candidate needs at
least five cutoffs, relative range at most 20%, mean absolute trace
correlation at most 10% of its initial value, and squared mean current
at most 2% of the initial trace. The window mean must exceed twice the
standard error from four contiguous blocks. Otherwise `plateau_w_m_k`
is null and `reasons` records the failed checks. A candidate still requires
independent checks of system size, sampling and simulation length.

## Analysis and trajectory modules

- `analysis.py` contains `TrajectoryAnalyzer` and opt-in analysis JSON exports.
- `structural.py` contains structural observables, including time-resolved and
  two-dimensional RDFs.
- `transport.py` contains transport observables, conductivity, Arrhenius fitting,
  and ion hopping.
- `trajectory.py` contains native ExtXYZ parsing, streaming concatenation, and
  periodic coordinate unwrapping. DXA consumes the shared frame iterator
  directly. The MD loader retains its complete trajectory and metadata.
  Existing package-level and `result.py`
  trajectory utility imports remain available.

The offline trajectory interface reads CANVAS ExtXYZ and VASP XDATCAR.
The [MCP workspace reader](../mcp/README.md) can page saved ExtXYZ frames
and report recorded times, cell changes and explicit `id` consistency.
It returns the stored Cartesian coordinates and keeps them separate from
unwrapped coordinates computed for transport analysis.
Existing analysis methods keep their call signatures and defaults where
scientifically distinct conventions remain available. D²min now tracks the
reference neighbor image through the endpoint particle displacements.

## Dynamics

![Molecular dynamics — MD state, Atomic forces, Updated state, Trajectory](figures/md.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The integrator and checkpoint determine where production sampling starts.
    A["Validate the ensemble and build its integrator"] --> B{"Resume a checkpoint?"}
    B -->|Yes| C["Restore the state, step and production origin"]
    C --> D{"Compatible state and requested final step?"}
    D -->|No| X["Stop and inspect the restart settings"]
    D -->|Yes| E["Complete any remaining equilibration"]
    B -->|No| F["Use supplied velocities or initialize as requested"]
    F --> E
    E --> G{"Production steps remaining?"}
    G -->|Yes| H["Advance the integrator and sample at the requested intervals"]
    H --> I["Save a checkpoint when due"]
    I --> G
    G -->|No| J["Save the final checkpoint and return the trajectory and cell"]
```

</details>

- NVE uses velocity Verlet. Atomic masses are converted from amu to eV fs²/Å².
- Bussi draws the exact kinetic-energy rescaling transition, including its signed
  scale and a thermal direction when starting at zero kinetic energy.
- NHC uses symmetric chain propagation with weighted Suzuki–Yoshida substeps.
- Langevin uses BAOAB with an exact Ornstein–Uhlenbeck velocity update. For fixed
  COM, the stochastic increment is projected using atomic masses, without an
  additional temperature compensation factor.
- Andersen uses Maxwell collisions after velocity Verlet. For fixed COM it uses
  pairwise conditional Maxwell updates that preserve pair momentum, including
  unequal atomic masses.
- MTK NPT and the historical `ParrinelloRahmanNPH` class share an isotropic MTK
  scalar/tensor physical propagator. Positions and the cell have a full-step affine evolution;
  velocities have matching drag/force substeps. COM constraints use 3N−3 DOF.
  MTK NPT adds separate particle and barostat thermostat chains.
- NPH conserves extended enthalpy, including the barostat kinetic energy. NPT NHC
  diagnostics include physical, barostat and both thermostat-chain energies.
- Pressure control requires fully periodic geometry and a finite potential stress.
  The stress contract is configurational tensile-positive Cauchy stress in eV/Å³;
  kinetic pressure is added by MD. Missing stress is not replaced with zero:
  fixed-cell MD reports unavailable pressure; pressure-controlled MD raises.
- `cell_mode=isotropic` is the unchanged default (one cell degree of freedom).
  `cell_mode=anisotropic` evolves three independent initial orthogonal cell axes.
  A rotated orthorhombic cell is supported; the initial axes define its frame.
  Nonorthogonal initial vectors are rejected by this mode instead of being
  silently treated as orthogonal.
- `cell_mode=flexible` evolves the six independent symmetric Cartesian strain
  components, including shear. It accepts triclinic cells. An orthonormal
  Frobenius strain basis accounts for both entries of off-diagonal tensors;
  independent rigid-rotation momentum is excluded. The barostat chain uses
  the six active symmetric momenta, rather than nine unconstrained matrix entries.
  These three bulk modes use the hydrostatic target in GPa. Independent
  external normal/shear stresses are outside this interface.
- For a periodic sheet choose `cell_mode = in_plane` and `target_pressure_2d`
  in N/m. For a wire use `cell_mode = axial` and `target_force_1d` in nN.
  Both work with NPT MTK and NPH PR. Positive load compresses the sample.
  The dimension-specific target defaults to zero. Leave `target_pressure`
  at zero. A mismatched periodic rank or a conflicting load is an error.
  These modes uniformly scale the two or one periodic lattice rows. Open
  lattice vectors stay fixed, including any tilt. Atomic motion remains 3D.
  See the [short Ar trajectories](../../examples/md_Ar/README.md#sheets-and-wires).
  For cell volume V, periodic area or length S, periodic projector Q and
  rank d, the conjugate load is (V/S) tr(QP)/d with compression-positive
  instantaneous pressure tensor P. For P in GPa, multiply by 0.1 for a
  sheet (V/S in Å) or 0.01 for a wire (V/S in Å²). This removes the arbitrary
  vacuum normalization. The original box-pressure arrays retain GPa.
  `MDResult.periodic_load()` returns the history, target and unit. The
  `*_periodic_load.dat` table stores time in fs, measured load and target.
- `barostat.py` provides strain bases and exact matrix exponential/phi_1 actions,
  including zero/repeated eigenvalues. Excessive single-step strain raises rather
  than being silently clipped. The cell, positions, velocities and kinetic
  pressure tensor use the same Cartesian frame.
- The historical `IsotropicMTKNPT` and `ParrinelloRahmanNPH` public names remain
  valid; both accept an appended optional `cell_mode` argument. In tensor modes,
  `cell_momenta` are the active momentum coefficients. The legacy `p_eps` variable
  is used only in isotropic mode. `MDResult.pressure_tensors_gpa` records the full
  compression-positive pressure tensor at thermodynamic sample times.
- Berendsen remains available for equilibration. It does not reproduce canonical
  fluctuations and is excluded from fluctuation-response estimators.

### Selecting cell dynamics in INPUT.in

```ini
ensemble_type = npt_mtk
cell_mode = anisotropic
```

Use `ensemble_type = nph_pr` for NPH and `cell_mode = flexible` to allow shear.
`iso`, `aniso` and `tri` are accepted mode aliases. `barostat_mode` and
`cell_dynamics` are aliases of `cell_mode`. The standalone CLI accepts
`--cell-mode aniso` or `--cell-mode tri`. NVT/NVE and Berendsen reject a tensor
mode instead of ignoring it. Omit this parameter to keep isotropic dynamics.

Tensor evolution is more expensive than scalar scaling, but still needs one
new force/stress evaluation per step. Very skewed cells and liquid-like systems
can develop extreme cell shapes; no lattice reduction or cell-flip operation is
implemented. Increase barostat damping and check cell conditioning and timestep
convergence. NHC is deterministic and does not guarantee ergodicity for ideal
or otherwise integrable models; interacting-system sampling and multiple initial
conditions remain necessary.

## Initialization and continuation

For fixed-cell selective dynamics, each free fractional component selects
a lattice vector. The allowed Cartesian displacements span those vectors.
In a tilted cell, freezing the third fractional coordinate generally does
not freeze Cartesian z. The integrator projects the motion and retains
the raw forces for diagnostics. With fixed centre of mass, the thermal
degree count subtracts only the rank of the accessible translations.
Keep the original mask when resuming. See the
paired tests (local archive `benchmark/scenarios/r6/README.md`) for constraints,
trajectory identity and velocity units.

Input velocities are preserved. Maxwell initialization runs only if velocities
are absent and the requested initial temperature is positive. With `fix_com`,
the translational COM velocity is projected out. A single atom with fixed COM
has no thermal DOF and is rejected rather than assigned a fictitious temperature.
`zero_angular_momentum` removes initial rigid rotation only for isolated clusters;
it is not a continuing angular-momentum constraint. Inertia pseudoinversion
also supports linear molecules. Temperature reporting counts translational DOF.

## Checkpoint and restart

The engine writes a full-state `checkpoint.json` and a companion
`checkpoint.json.md-history` in the working directory. Use `checkpoint_file`
to give each calculation a separate path when sharing a directory. Keep the
two files together. `checkpoint_interval` defaults to 100 integration steps.
A checkpoint is also written at the start of production and at completion.

Run `canvas task.in --resume` or `canvas task.json --resume` with the original
structure, potential and integration settings. For direct Python use, set
`resume_calc=True` in the existing engine parameters. The standalone MD CLI
has `--resume`, `--checkpoint-file` and `--checkpoint-interval` options.

The step target (`steps` or `total_steps`) is the total number of production
steps and can be increased when resuming. Checkpoints taken during equilibration
resume the remaining `equil_steps`. Thermodynamic samples and trajectory frames
retain their original timestamps and sampling schedule. An interrupted step is
recomputed from the last committed state. A file containing only a final
structure starts a separate MD stage.

Subsequent calls to `MDEngine.run()` on the same live engine continue the
integrator without repeating equilibration or accumulating recording callbacks.
With `resume_calc=True`, the engine instead targets the saved production origin
and reconstructs the complete result, including earlier samples.

## Trajectories and analysis

Pair distributions use each frame’s cell and periodic axes.

![Pair structure — Selected frames, Pair distances, Shell counts, Pair structure](figures/md_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Coordinates, continuous displacements and velocities support different trajectory observables.
    A["Read saved frames and resolve the atom selection"] --> B{"Requested observable"}
    B -->|Structure| C["Use the cell and periodic axes of each frame"]
    C --> D["Accumulate pair distributions and coordination counts"]
    B -->|Diffusion| E{"Continuous positions and frame times available?"}
    E -->|No| X["Report missing information for this observable"]
    E -->|Yes| F["Average squared displacements over time origins"]
    F --> G["Fit the diffusive interval along selected axes"]
    B -->|Vibrations| H{"Velocities and sampling interval available?"}
    H -->|No| X
    H -->|Yes| I["Evaluate velocity correlations and the vibrational spectrum"]
```

</details>

Thermodynamic samples and trajectory frames carry separate times. ExtXYZ export
includes velocities, forces, PBC and an `Unwrapped` marker. Readers honor property
layouts and reject atom-identity changes. Marked unwrapped trajectories are not
unwrapped again. Unmarked wrapped trajectories can only be recovered if periodic
motion between saved frames is below half a fractional box coordinate. Sparse
wrapped data cannot uniquely recover multiple boundary crossings. Imported
coordinate-only data cannot supply thermodynamic fluctuation properties.

Diffusion requires continuous positions and a fit over the diffusive interval.

![Diffusion from displacements — Unwrapped sites, Displacements, MSD, Diffusivity](figures/md_3_diffusion.svg)

MSD averages over all time origins via FFT. Einstein fits convert Å²/ps to cm²/s
using 1e−4 and accept `dim=1,2,3`; callers must supply the corresponding selected
MSD components for a directional or planar diffusion coefficient. Transport
coordinates must be continuous. Under variable cells, raw Cartesian MSD includes
affine box motion; these routines do not infer intrinsic nonaffine NPT diffusion.

The native VACF and unit-area VDOS use separate estimators.

![Velocity correlations — Calculate the VACF and velocity power spectrum independently. Normalize VDOS before truncation.](figures/md_3_vibrations.svg)

VDOS is a nonnegative, unit-area velocity power spectrum (Wiener–Khinchin), using
a Hann taper on centered velocities. It is not a mass-weighted or 3N-normalized
phonon DOS. Truncating the returned frequency range does not renormalize its area.
Sampling interval controls the Nyquist frequency.

RDF, coordination and angle distributions enumerate periodic images using
reciprocal-space bounds, including skew cells and periodic self images. Only
periodic directions are replicated. RDF uses 3D cell-volume density normalization;
for slabs/clusters it is a vacuum-dependent radial descriptor, not an intrinsic
2D/isolated-system bulk g(r). Coordination averages explicit neighbor counts and
does not inherit an RDF finite-size normalization discrepancy. Large image
searches fail explicitly instead of returning a truncated neighbor set.

Canonical NVT energy fluctuations provide Cv; MTK NPT enthalpy fluctuations use
H=E+P_external V to provide Cp, volume compressibility and expansion. NVE/NPH
and Berendsen results omit inapplicable estimators. A supplied target bath
temperature is used in denominators, otherwise the measured mean is used.
Finite trajectories require equilibration, timestep/size convergence and an
uncertainty analysis; no automatic block uncertainty estimator is supplied.

### Independent offline analysis jobs

For saved data, set `execution.num_workers` in a version 1 MD analysis
request. The example below runs two CPU workers with one thread each.

```json
{
  "md_analysis_version": 1,
  "analysis": "atomic_msd",
  "trajectories": ["trajectory.extxyz"],
  "analysis_params": {"selection": "all"},
  "execution": {"num_workers": 2, "cpu_threads": 1}
}
```

The equivalent command is
`python -m canvas.md --traj trajectory.extxyz --analysis atomic_msd --num-workers 2 --cpu-threads 1`.
With Python, use `with canvas.core.execution.execution_context({"num_workers": 2}):`
around an analyzer call. The default is one worker. In scripts create workers
under the `if __name__ == "__main__":` guard.

RDF and coordination sum directed counts from individual frames with
their own cells. MSD, atomic MSD, diffusion fits, diffusion diagnostics
and VACF keep the entire time axis for each atom. Ionic conductivity,
diffusion decomposition and the Haven ratio sum disjoint origins with
overlap for lagged coordinates and divide by the full number of origins
at each lag. Green–Kubo conductivity and species analysis split current
components only after summing signed ion velocities. Transport scans
and pools distribute complete prefixes or replicas. The coordinator
owns fixed-window fitting and jackknife aggregation across replicas.
Other analyses require one worker. All require `inference_batch=1`.
Live integration time steps remain sequential.

## Analyze a CANVAS MD run

`MDEngine.run()` returns an `MDResult` with saved Cartesian coordinates,
cells, velocities and frame times. Selected analyses can run immediately,
using `calculate_<analysis> = true` in the MD input and an optional
`analysis_options_file` containing per-analysis JSON keyword arguments.

```ini
calculate_trajectory_quality = true
calculate_van_hove_series = true
analysis_options_file = md-analysis.json
```

```json
{
  "trajectory_quality": {"block_frames": 10},
  "van_hove_series": {"selection": "all", "part": "both", "max_lag": 20, "r_max": 4.0}
}
```

The engine writes selected results as JSON and uses the standard MD plot settings
for their available PDF views when `auto_plot` is enabled. Python callers can
also use `result.calculate_trajectory_quality()` and the methods on
`result.analyzer` directly.

To analyze an existing CANVAS run, pass its trajectory on disk:

```sh
python -m canvas.md --traj run_trajectory.extxyz \
  --analysis trajectory_quality --analysis-out run_quality.json --plot
```

CANVAS saves frame times, positions, cells, velocities and matching energy,
temperature and available pressure in its own ExtXYZ. Offline quality statistics
use those saved frames. Older files with coordinates only still provide the
frame timing and geometry diagnostics, and omit thermodynamic observables.
Fixed cells omit the volume history and its plot.

## Optional VASP inputs and VASPKIT reference comparisons

For imported VASP data the CANVAS Python interface uses `MDResult.from_xdatcar(...).analyzer`.
The offline CLI accepts the same method keyword arguments through
`--analysis-params`, either as an inline JSON object or as `@request.json`.
It returns numeric JSON. Add `--plot` to make the supported PDF views using
CANVAS plot settings. Use `--analysis METHOD --plot-analysis-from FILE.json`
to redraw existing results. String atom selectors use one-based IDs or element names,
while lists of integer atom IDs passed to the Python API use zero-based indexing.

```sh
python -m canvas.md --traj XDATCAR --frame-spacing 3 \
  --analysis non_affine \
  --analysis-params '{"start_frame":0,"end_frame":24,"cutoff":2.5}' \
  --analysis-out d2min.json --plot

python -m canvas.md --traj XDATCAR --frame-spacing 1 --stride 60 \
  --analysis van_hove_series \
  --analysis-params '{"selection":"O","neighbor_selection":"O","part":"both","max_lag":12,"r_max":3.9,"n_bins":39}' \
  --analysis-out water_van_hove.json

python -m canvas.md --analysis trajectory_quality \
  --analysis-params '{"filename":"OSZICAR","timestep_fs":3,"block_frames":20}'
```

`--frame-start` and `--frame-end` are one-based inclusive bounds on a single
input trajectory. `--frame-spacing` is the time between original saved frames
in fs. A separate indexed `--velocity-file` is valid with XDATCAR and stores
one-based frame and atom IDs followed by Cartesian velocity in Å/ps.
Standard CANVAS ExtXYZ velocities and the internal Python arrays use Å/fs.

| VASPKIT | CANVAS analysis and choices |
| --- | --- |
| 720 | `trajectory_quality` for OSZICAR or OUTCAR, plus matched XDATCAR for volumes if available. Fixed-cell series omit volume. `rmsd_rmsf` supports none, translation and rotation. |
| 721 | `msd` with fft/direct, `msd_fit` with automatic/manual, `atomic_displacement`, `diffusion_decomposition`, `diffusion_tensor` in XY/XYZ by species, `ionic_conductivity` and `haven_ratio` with explicit fit lags and optional volume, and `arrhenius`. Saved MSD files can be used directly through `msd_file`. |
| 722 | `non_gaussian` with 2D/3D and optional moments, `four_point_susceptibility`, and `non_affine` with 2D/3D projections and validity flags. The endpoint displacement assumes the correct per-atom periodic image lies within the endpoint minimum-image domain. |
| 723 | `van_hove_series` with self/distinct/both. Self is a radial probability density in Å⁻¹. Distinct is a shell number density in Å⁻³ and excludes same-ID pairs. The existing single-lag `van_hove` API defaults to its shell-volume convention and also accepts `normalization="radial"`. |
| 724 | `sdf` uses fractional occupancy on the VASPKIT even grid and can write a VASP volumetric file with `output`. `layer_profile` returns by-axis total and species number/mass density, atomic fraction and block spread. |
| 725 | `isf` with self/coherent/both and Cartesian or reciprocal q. Cartesian q uses the physical 2π factor. |
| 726 | `time_resolved_rdf` and `rdf_2d` support blocks and variable volume/area; they reject incomplete periodic shells. `pcdat` reads the first native block. |
| 727 | `velocity_spectrum`, with saved/difference velocity and vacf/vdos/both. The compatible spectrum is the Hann-windowed cosine transform of the dot VACF. The pre-existing `vdos` API retains its normalized power-spectrum convention. |
| 728 | `dsf` with self/collective/both. Set `spectrum_grid="vaspkit"` for the nonnegative THz FFT grid and intensity in fs. The native default keeps the signed-frequency grid and intensity in ps. |
| 729 | `dynamic_coordination`, `paired_residence` with continuous/intermittent, `hydrogen_bonds` with ordered donor–H pairs, and `ion_hopping` with occupancy, event times and network. Use `dwell_mode="causal"` for VASPKIT dwell and exposure rules; the original CANVAS default is retrospective. |
| 730 | `bond_histogram` for A–B length or A–B–C angles. It returns ordered counts and percentages. |
| 731 | `sro` with optional contact counts, `steinhardt_series` with local q/w invariants, and `crystallinity` for atom flags and fractions. |
| 735 | `trajectory_export` with `frames` (separate POSCAR), aggregate `poscar`, `pdb`, or `extxyz`. ExtXYZ retains original frame/atom IDs. PDB stores local serials and cell lengths/angles. |

For `msd_fit`, use `last_points` with the manual mode. D²min reports invalid
fits as NaN/JSON null with a separate validity flag. Undefined SRO is likewise
NaN/null with zero contact counts. These are distinguishable from measured zero.
This alignment covers the estimators and offline workflows. It uses CANVAS
command names, plot styling, and result schemas.

The reproduction script, tolerances and result record are under
`benchmark/md_vaspkit_parity/` in the repository root. No VASP or LAMMPS
simulation is required.

## Regression checks

Run with the scientific Python environment and the local package:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /opt/anaconda3/envs/mace/bin/python -B tests/test_md.py -v
```

Checks use analytic potentials, not trained model files: force/cell consistency,
energy-error convergence, time reversibility, stochastic mixed-mass sampling,
ideal-gas NPT distributions, trajectory round trips, FFT MSD versus direct sums,
a known-frequency spectrum, periodic/open/skew neighbor counts and invalid data.
These checks do not certify arbitrary interatomic potentials or material-specific
phase transitions and transport coefficients.

### Tensor-cell checks and references

`tests/test_md_cell.py` checks tensor affine propagation against an independent
block-matrix exponential, axis/shear response, frame covariance, time reversal,
energy-error convergence, tensor-to-isotropic physical limits, chain DOF counting,
and an analytic flexible-cell spring model. The symmetric-strain implementation
is a six-component restriction; validation does not certify arbitrary imposed
stress ensembles or exact flexible-cell sampling for every material.

References for the MTK equations and restricted-cell operator structure:
[Martyna, Tobias and Klein (1994)](https://doi.org/10.1063/1.467468),
[restricted-cell MTK analysis (preprint)](https://arxiv.org/abs/2603.24061).
The latter treats restricted orthogonal axes; the six symmetric strain basis is
specified explicitly above, not represented as its diagonal masked formulation.

## Automatic PDF analysis and atom selection

MD runs now default to `auto_plot = true`. PDFs use the configured output prefix
and output directory. Set `auto_plot = false` (CLI: `--no-plots`) for calculation
without automatic analysis. Offline CLI `--plot` uses the same plot suite.
Python callers can use `MDPlotter(result).plot_all(prefix, params)` after import.

Without a selector, elements become separate channels. RDF covers unique group
pairs; coordination and geometric angle distributions cover directed
center-to-neighbor pairs. An angle cutoff specifies a geometric neighbor shell,
not a certified chemical bond. Both neighbor legs of an angle use the same
neighbor selection; select a union to include mixed neighbor species.

Selection keys are `select_species`, `select_atoms`, `select_x_range`,
`select_y_range`, `select_z_range`. Commas form unions within a criterion;
different criteria intersect. Semicolons create separate channels; a single
criterion broadcasts to every channel. Non-scalar channel counts must agree.
String atom numbers are one-based; Python integer arrays remain zero-based.
MD string selectors now delegate mixed index/element expressions to the core
selector. Multiple channels are resolved before individual analysis calls.

```ini
# Default: one group per element; no selection settings needed.
auto_plot = true
# Optional independent element channels intersected with a spatial window:
select_species = Mo;S
select_z_range = 5,15
```

Spatial membership is fixed using the FIRST SAVED PRODUCTION FRAME (after
`equil_steps`), then the same atoms are tracked over time. It does not dynamically
reselect atoms entering/leaving a region. The core selector consumes Cartesian
coordinates; it does not automatically apply a fractional-coordinate or
periodic spatial window convention.

Output includes thermodynamics, RDF, coordination, geometric angles, total and
Cartesian-component MSD, apparent diffusion curves, VDOS, normalized VACF,
self van Hove, the 3D non-Gaussian parameter, and a four-panel analysis summary.
Missing/insufficient data produce a warning and an entry in `<prefix>_plots.json`,
not a fabricated curve. The manifest records selected indices, sampling stride,
angle/radial cutoffs, van Hove lag, fitted diffusion values and omitted plots.
Structural analysis defaults to approximately 50 sampled frames. RDF cutoff,
angle cutoff, saved-frame lag and maximum spectrum frequency are configurable as
`rdf_cutoff`, `angle_cutoff`, `van_hove_lag`, `vdos_max_thz`; `analysis_stride=0`
and `van_hove_lag=0` request documented automatic choices.

Automatic diffusion uses periodic Cartesian components (3D for bulk, in-plane
for the usual xy slab). The fit window is 20-80 percent of saved trajectory lag;
it is labeled APPARENT diffusion and requires checking the physical linear
regime, not just R-squared. Variable cells omit automatic diffusion fits because
Cartesian displacements contain affine box motion. The non-Gaussian parameter
retains its 3D definition. No experimental or benchmark reference curve is
invented for general materials. VACF uses raw multi-origin velocity correlation;
VDOS separately removes the per-atom time mean and tapers velocities.

## Independent Green–Kubo replicas

Use `calculate_thermal_conductivity = true` in fixed-volume MD. For a
convergence scan select `thermal_conductivity.plateau_w_m_k`, set
`scan_replicas` to at least three and leave `reuse_trials` off.
For Python, call `canvas.md.thermal.pool_heat` with the list of
`result.thermal_conductivity` dictionaries. Compare like systems at a
common volume and lag grid. Repeat separately for each cell size.

The scalar curve is the tensor trace divided by three. The within-run
bootstrap resamples four contiguous block estimates. The across-run
bootstrap resamples whole replica means. Both use 4096 draws with seed 617
and the 2.5 and 97.5 percentiles. A candidate requires a positive lower
bound and an interval width at most 40% of the mean, in addition to cutoff,
tail and current checks. A measured temperature range above 10% of the
replica mean prevents pooling. A null plateau leaves the running integrals
available for diagnosis. Four blocks alone cannot establish independence.

## Collective variable forces

Run `canvas --run task.in` in [bias](../../examples/atomistic/bias/) for a
distance restraint, or use [umbrella](../../examples/atomistic/umbrella/)
to drive BAOAB sampling. Python users can call
`canvas.md.bias.harmonic_bias(structure, [1, 2], 3.85, 0.25)`.
It returns the CV, bias in eV and Cartesian forces in eV/Å.
For a triplet the second site is the vertex and the CV is in radians.

For \(B=k(q-q_0)^2/2\) the bias force is \(-k(q-q_0)\nabla q\).
For distance the endpoint gradient is the minimum-image unit vector.
For an angle with unit arms u, v the first gradient is
\((u\cos q-v)/(r_1\sin q)\). Exchange arms for the other endpoint.
The vertex gradient cancels their sum. Periodic images use the cell
metric and explicit boundary flags. Avoid image ties. Coincident sites
and singular collinear angles raise errors. Bias virials are unavailable,
so the new windows are fixed-cell only.

![Collective variable forces — Positions, Collective variable, Total forces, Langevin step](figures/md_4.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Positions] --> B[Closest periodic images]
    B --> C[Distance or angle gradient]
    C --> D[Physical plus bias forces]
    D --> E[Langevin update]
    E --> A
```

</details>

See [controls and units](../atomistic/README.md) and
PLUMED and finite-difference checks (local archive `benchmark/phase4a_20261213/README.md`).

## Additional collective variables

Run `canvas --run task.in` from [collective](../../examples/enhanced_sampling/collective/).
The site selectors use one-based indices. The Python function
`canvas.md.collective.collective_variable(structure, spec)` returns a value
and its N × 3 Cartesian derivative. Supply one or two mappings in
`collective_variables` to [atomistic](../atomistic/README.md).

| kind | Keys | Convention |
|---|---|---|
| distance | atoms | Two sites, Å |
| angle | atoms | Three sites, vertex second, radians |
| dihedral | atoms | Four ordered sites, signed radians |
| com_distance | group_a, group_b | Mass-weighted center distance in Å |
| contacts | group_a, group_b, r0 | Cross-group contact sum, r0 in Å |
| coordination | group_a, group_b, r0 | Contact sum per member of group A |

For three successive minimum-image bonds a,b,c let \(u=a\times b\)
and \(v=b\times c\). The dihedral is
\(\mathrm{atan2}[(u\times v)\cdot\hat b,u\cdot v]\).
Bias differences use the shortest angular displacement.
Centers use \(R=\sum_i m_i r_i/\sum_i m_i\) after unwrapping each compact
group relative to its first member. Use disjoint groups. Extended groups
that cross more than half the box need prior reconstruction. The smooth
contact count is \(\sum_{i\in A,j\in B}[1+(r_{ij}/r_0)^6]^{-1}\).
There is no cutoff stretching. The bias force on atom i is
\(-\sum_s (\partial B/\partial q_s)\nabla_i q_s\).
The gradients are undefined at periodic image ties and singular geometries.

PLUMED and finite-difference checks (local archive `benchmark/phase4b_20261213/README.md`)

## Density scattering

`compute_intermediate_scattering` and `compute_dynamic_structure_factor` in
`canvas.md.dynamics` accept Cartesian q vectors in Å⁻¹. The default self
correlation averages the phase of the displacement over selected atoms and
time origins. Supply unwrapped coordinates for the self case. For coherent
scattering with $N_a$ atoms and $N$ frames use

$$
\rho_q(t)=\sum_j e^{i q\cdot r_j(t)},\qquad
F(q,l)=\frac{\sum_{t=0}^{N-l-1}\rho_q(t+l)\rho_q(t)^*}{N_a(N-l)} .
$$

The native spectrum is the two-sided DFT of the Hermitian extension of
$F$, multiplied by the sample interval in ps. The default Hann lag taper
equals one at zero lag. Integrating by the discrete bin sum recovers
$F(q,0)$. This finite-lag estimate can have negative lobes. It includes
elastic scattering with unit atom weights. The legacy VASPKIT grid is
separate. For coherent crystal scattering together with projected kinetic
spectra, export velocities and optional forces to ExtXYZ and follow the
[phonon workflow](../phonon/README.md#fixed-cell-md-spectra-and-temperature-dependent-phonons).

### Paging saved trajectories through MCP

`read_trajectory` validates the complete ExtXYZ during the first read and
returns a content digest and frame-quality summary. Subsequent requests
in the same server session use a bounded frame index. Pass the returned
`sha256` with each page to reject a modified file. This reads saved data
and does not advance time integration.

## Inspecting a trajectory before transport

From the directory containing a saved trajectory, run

```python
from canvas.md import MDResult
from canvas.md.trajectory import inspect_extxyz_segments

run = MDResult.from_extxyz("part1.extxyz")
print(run.calculate_trajectory_quality()["audit"])
print(inspect_extxyz_segments(["part1.extxyz", "part2.extxyz"]))
```

The audit records original times, time increments in fs, Cartesian Å, PBC,
wrapping, changing cells, ID provenance and missing metadata. Frame gaps
are candidate ranges relative to the smallest observed stride. A deliberate
change of sampling interval can also produce a gap. Without a source clock,
the reader uses the supplied saved-frame spacing. Repeated or decreasing
timestamps and unsupported declared units fail on import. Irregular times
can be inspected before a uniform-grid analysis is attempted. OSZICAR and
OUTCAR alone supply statistics only. The first RDF block of `read_pcdat`
reports its source, column 1 and distance conversion in Å. It has no atom
trajectory. Selected ExtXYZ snapshots retain original integer IDs and times
when available. The export receipt distinguishes row numbers from IDs and
lists fields lost in conversion.

## Joining trajectory segments

`concat_extxyz_files(["part1.extxyz", "part2.extxyz"], "full.extxyz")`
requires IDs and compatible Time or Frame fields for automatic multi-file
joins. It checks the sampling interval, declared timestep_fs, site constraints,
PBC, property layout and wrapping. It keeps a later first frame and
drops an identical repeated endpoint. Conflicting endpoints or missing clocks
require inspection. After verifying the overlap independently, pass
`drop_first_frame_on_continuation=True` to drop or `False` to keep every
continuation's first frame in disk output. These manual overrides assume
the caller has checked continuity. Use `transport_pool` for independent
replicas. Never reset their clocks to make a single continuous trajectory.
Stage files separately from the destination.

Use a unique integer `id:I:1` column in every frame. The reader applies
the first frame's order to all site fields. Without IDs, the producer must
keep the same row order across frames. Exchanges of identical species cannot
be detected from element names alone.

### Assessing sampling

Read production block temperatures, drift in K/ps and the estimated
temperature effective sample size in the
[quality record](../io/README.md#reading-scientific-quality-checks).
Two effective temperature samples meet only the minimum diagnostic
screen. Check stationarity and independent repetitions for the quantity
of interest. Use `md.diffusion_diagnostics` on unwrapped coordinates
to inspect the fitted interval and disjoint blocks. An unidentified
diffusive regime cannot support a diffusion coefficient.

## Diffusion in a changing cell

Compare the two frames using
`run.calculate_diffusion_diagnostics("Li", reference="initial_cell")`.
For unwrapped row positions the pullback is $r_t H_t^{-1} H_0$ in Å.
A purely affine change of cell then gives zero displacement. The default
`laboratory` uses $r_t$ including homogeneous strain. The diagnostic
retains both MSDs for moving cells and withholds laboratory-frame D.
The same optional reference applies to MSD, atomic MSD, the raw slope,
window fit, tensor and self/distinct decomposition. The tensor in the
laboratory frame still requires a fixed cell. Explicit finite-window slopes
are descriptive. For a glass plateau use the automatic diagnostic and
inspect `status` before quoting a diffusion coefficient.

For at least three comparable cubic boxes,
`canvas.md.diffusion.fit_size_dependence(length_a, diffusion_cm2_s)`
fits $D(L)=D_\infty+c/L$ with an intercept standard error from OLS residuals.
Use resolved positive coefficients at matched conditions. The intercept
depends on this model and does not establish convergence.

## Shear viscosity, local temperature and site visits

Use a fixed-volume, unconstrained 3D equilibrium fluid and request
`md.shear_viscosity` with `temperature_k`. The saved microscopic pressure
is $P = V^{-1}\sum_i m_i v_i v_i^T-\sigma_\mathrm{config}$ in GPa.
The analysis requires `CanvasPressureTensorGPa` or a native tensor history.
A scalar pressure cannot recover the shear. For each of xy, xz and yz,
$\eta_{ij}(t)=V/(k_B T)\int_0^t\langle P_{ij}(0)P_{ij}(s)\rangle ds$.
The integral uses all origins and trapezoidal integration in ps, with
$10^{-24}$ converting Å³ GPa² ps to SI. Inspect all three running curves
in Pa s, the cutoff interval and disjoint-block standard error. The common
equilibrium mean is zero. The screening rules reject persistent mean shear,
an unresolved signal or an unstable cutoff. Even a candidate plateau needs
size, sampling and fluid-phase checks.

For `md.local_temperature` choose fractional `axis` a/b/c and positive
`bins`. The bin's mass-weighted flow is subtracted in the permitted
fractional constraint space. The number of mobile components minus the rank
of the projected momentum constraint gives the degrees of freedom. Sum
$2K_\mathrm{thermal}/k_B$ and degrees separately before division. A bin
with no degrees has no temperature. Counts are available for every bin.

The hopping, occupancy and migration-network analyses retain their original
zero-based event rows. `hop_groups` collects transitions in each saved
frame. Coincidence alone does not establish a concerted mechanism.
`site_visits` records sampled residence in fs, including both censoring
flags at trajectory limits and unassigned gaps. The return window defaults
to the dwell threshold in frames. A next hop back within this window
counts as a return. Exclude unresolved censored visits from the denominator.

## Species, interfaces and collective motion

For a fixed periodic bulk use
`run.analyzer.calculate_onsager({"Li": 1, "F": -1}, 500, [2, 3, 4])`.
For each species $s$, form the sum $X_s$ of its Cartesian displacements.
The slope of $\langle X_s X_t^T\rangle/(2 V k_B T)$ gives the Onsager
block in 1/(J m s). Contract with static charges in C for S/m. Compare
the sum with the directly fitted total. The trace fractions give the
isotropic transference numbers. Negative partial values may occur. The
analysis withholds fractions if the fitted matrix fails the dissipation
check or the total is unresolved. The default mass frame removes the
mass-weighted translation. Use `reference="laboratory"` for comparison.
Born effective charges are outside this static-charge model. Keep phase
labels in `arrhenius` via `phases` for separate fits.

* `slab_rdf` takes two selections, the physical slab bounds in Å along
  its inward normal, and a radius below half the smallest plane height.
  The ideal pair count integrates $\pi(r^2-z^2)$ between clipped planes
  and excludes self pairs in overlapping selections. Set `block_frames`
  above the correlation time for meaningful Student intervals.
* `whole_molecules` traverses zero-based atom pairs supplied as `bonds`.
  Every bond must have an unambiguous nearest image. A winding cycle fails.
  Use `follow_selection` in `layer_profile` to remove reference translation.
  Hydrogen bonds now include both continuous survival and intermittent
  occupancy, origin counts and truncated time integrals in fs.
* `current_spectrum` uses saved velocities, nonzero q in Å⁻¹ and optional
  real atom weights. It projects $\sum_j w_j v_j e^{i q r_j}$ along and
  perpendicular to q and sums the two transverse components. Power is
  divided by $\sum_j w_j^2$, with both frequency signs folded to positive
  THz. Compare bare and windowed areas, frequency spacing and Nyquist
  limit. Use commensurate periodic q and resolve peaks independently.
  A single periodogram does not establish a dispersion branch.

## Driven heat and quench protocols

Python helpers in [thermal_protocols.py](thermal_protocols.py) use explicit
temperature targets and a supplied potential. `dual_bath` propagates a
fixed cell, then applies exact Langevin velocity kicks to two disjoint
zero-based atom groups. Check the signed cumulative energy exchanges
and the mechanical energy residual in eV. Supply a stationary production
interval to `heat_balance`, including the actual conducting area in Å²,
one or two equivalent paths, gradient magnitude K/Å and interface jump K.
For balanced hot/cold slopes use $J=(\dot Q_h-\dot Q_c)/(2 n A)$,
$\kappa=J/|\nabla T|$ and $R=\Delta T/J$. Inconsistent slopes withhold
transport. `compare_heat_runs` compares matched forward and reversed
temperature biases at three or more lengths using $J_f/J_r-1$ and a
linear $1/\kappa$ versus $1/L$ extrapolation. Independently establish
stationarity of spatial profiles and justify thickness for sheets.

`quench` takes four positive step counts for melting, holding, linear
cooling and annealing. It records fixed-volume Langevin samples, energy,
density, coordination and local $q_6$. Vary seeds and cooling lengths.
Check for crystallization before fitting energy branches with
`glass_intersection`. A crossover depends on rate and fit intervals.
The short analytic checks in test_md_material_analysis.py (external reference `src/tests/test_md_material_analysis.py`)
do not establish fluid equilibration or a material glass transition.

## Research measurements and their inputs

Use the shared `TrajectoryAnalyzer` methods below. The corresponding saved
trajectory modes accept the same keyword arguments without `calculate_`.

```python
import numpy as np
from canvas.md import TrajectoryAnalyzer

x = np.zeros((5, 2, 3))
x[:, 0, 0] = 9.8
x[:, 1, 0] = [.3, 1.5, .5, 1.5, 1.5]
run = TrajectoryAnalyzer(x, ["O", "H"], np.eye(3)*10, timestep_fs=2.)
chem = run.calculate_reactive_analysis({"H-O": [.8, 1.2]}, min_frames=2)
print(chem["network"], chem["events"][0]["confirmed_fs"])
s4 = run.calculate_four_point_structure([[0,0,0], [1,0,0]], [0,1,2],
                                        [1,2], overlap_cutoff=.8)
print(s4["origins"], s4["s4"][:, 0], s4["chi4"])
```

The pair initially crosses a periodic face. One transient separation
disappears before confirmation. The second gives `HO -> H + O` at 8 fs.
Imported reactive data must contain stable integer IDs. In-memory arrays
use their fixed zero-based row indices. Thresholds are formation and
break distances in Å. Omitted pairs never bond. The initial graph uses
the formation threshold. Later changes require consecutive samples
beyond the respective threshold. Species classify connected compositions.
Simultaneous events contribute one net reaction per frame. Test threshold
and sampling sensitivity before assigning chemical meaning.

`four_point_structure` uses continuous coordinates and reciprocal lattice
indices by default. The example has four and three time origins, respectively.
For each lag and chosen displacement axes, the field is the binary overlap
minus its atom-and-origin mean. The spatial average `g4` conditions on
distinct pairs in each distance bin. `s4` includes self terms and divides
the squared Fourier amplitude by the selected atom count, so its zero
wavevector column equals `chi4`. Use several cell sizes and supply multiple
`fit_windows` in inverse Å. A positive intercept and slope of inverse
shell-averaged power versus squared wavevector yield a candidate length
from their square-root ratio. At least three positive-q shells and two
origins are required. `sampled_peak_lag` only compares requested lags.

`canvas.md.events.plastic_order` requires stable atom rows and a positive
grain label per atom and frame. It follows unique mutual maximum overlaps
and pairs local unlike-neighbor fractions with next-frame D²min. Inspect
validity and changed-grain flags before interpreting the correlation.
Ambiguous matches stop the calculation.

For a fixed pristine lattice, `run.calculate_cascade_damage(reference_sites_a)`
uses Wigner–Seitz site occupancy. Empty and crowded site indices are
zero-based. Recovered pairs count net decreases between observations.
Use `canvas.md.events.displacement_bounds` with a matched direction,
ordered energies in eV and residual counts at one common time. An interval
requires a single observed onset. Short-range forces, time resolution,
absorbing boundaries and energy accounting need independent validation
before drawing material conclusions.

`canvas.md.events.hugoniot` accepts initial and final triples of pressure
in GPa, atomic volume in Å³ and internal energy in eV/atom. Compression
requires positive pressure increase and volume decrease. Only states
within the supplied energy residual tolerance receive shock and particle
speeds. Optional unwrapped wavefront coordinates in Å versus ps yield an
independent measured speed. Supply shock-state measurements with thermal
energy and a common energy reference.

Three further Python measurements are in `canvas.md.thermal_protocols`.

* `kinetic_friction` takes steady force samples on the slider in N,
  direction, speed, load, area and measured power removed by a named bath.
  Inspect half-interval agreement and energy closure, then vary size,
  loading and velocity separately. A small coefficient alone is inconclusive.
* `wall_mobility` tracks one of two periodic sign changes by nearest
  continuation from the given initial center. Supply time in fs, profiles,
  drive and replica labels at a single temperature. Use symmetric drives
  with at least two independent repeats and resolved motion per sample.
  A sub-grid excursion or inconsistent half-interval slopes withholds the
  fit. The between-replica standard error belongs to the velocity response.
  Converting it to an evolution coefficient needs a dynamical model.
* `mode_coupling` fits relaxation times in ps per cooling rate. Compare
  multiple windows, excluded temperatures, held-out log errors and
  extrapolated singularities. These fits cannot measure a glass transition.

Runnable controls (external reference `src/tests/test_md_research_roadmap.py`) use constructed
data. They check analytical limits and spell out the required inputs.

CANVAS native ExtXYZ exports label the source ensemble with
`CanvasEnsemble`. A declared label survives reload and takes precedence
over the historical fallback for unlabeled input. In quality reports
`source_ensemble` is null for older files that never recorded a label.
Automatic concatenation rejects mismatched labels.

## Replaying velocity, pressure, event and overlap data

Reload a CANVAS ExtXYZ trajectory with its time, velocity-unit and stable-ID
columns. A pressure calculation also needs all nine microscopic tensor
components. The following example assumes a fixed cubic cell and the first
reciprocal vector along x.

~~~python
from canvas.md import MDResult
from canvas.md.plotter import MDPlotter

result = MDResult.from_extxyz("sample.extxyz")
data = result.calculate_current_spectrum(
    [[1, 0, 0]], q_coordinate="reciprocal", window="hann", peak_fraction=0.2
)
print(data["resolution_thz"], data["longitudinal"]["resolved_peaks"])
MDPlotter(result).plot_analysis("current_spectrum", data, "sample")
~~~

The optional fraction screens isolated maxima per wavevector and
polarization. With a Hann window the fraction covers the peak bin and its
two neighbors. With no taper it covers only the peak bin. The denominator
includes the DC contribution. Unresolved edge maxima are omitted. Each bin
belongs to its sampled frequency grid. Sampling above Nyquist can alias a
mode into this range. Inspect the raw area, windowed area, weights and
independent sampling intervals before identifying dispersion branches.

The same result object offers the following methods. To plot a returned
mapping, pass the method name without the leading **calculate_** to
**plot_analysis**.

- **calculate_shear_viscosity** reports apparent and identified values
  separately. A null identified value leaves the component integrals and
  rejection reasons available.
- **calculate_reactive_analysis** requires stable imported atom IDs and
  reports onset and confirmation separately. The species graph plot
  counts molecules on confirmation.
- **calculate_four_point_structure** accepts an atom selection, axes,
  commensurate wavevectors and frame lags. Read the effective origin
  counts alongside the reciprocal and radial plots. Empty radial bins
  remain missing.
- **calculate_cascade_damage** counts empty sites and excess atoms relative
  to fixed pristine positions. A tie at a Wigner–Seitz boundary blocks a
  unique assignment. Retain that ambiguity and report any independent
  off-axis test as a different trajectory.

Call **canvas.md.hopping_channels** with zero-based site assignments of
shape (frames, ions), fractional sites, fixed cell vectors in Å, periodic
flags, frame spacing and lag times in fs. Include frames after the last
jump to retain the observed terminal residence. These are site-center
moments. Coincident frame labels alone cannot prove correlated motion.

## Comparing driven steady intervals

The following functions live in **canvas.md.thermal_protocols**.

- **spatial_heat_balance** takes one bulk profile per heat sample. Order
  bins along the hot-to-cold path and exclude the thermostats and interface
  core. The two fitted intercepts at the specified surface give the jump.
  With two equivalent periodic paths each carries half the measured heat.
  Specify physical cross-section in Å², or width and effective thickness
  in Å for a slab. Inspect gradients, half-window jumps and the status
  before reporting either of the two bulk conductivities.
- **friction_size_series** uses at least three increasing physical areas
  at matched pressure, speed, bath and direction. It checks the measured
  heat drain and half-window force before fitting log drag against log
  area. A decreasing shear stress and a one-sided 95% upper exponent
  below one qualify a size series for further study. The fit assumes
  independent regression errors and covers only the measured range.
- For **wall_mobility** use **allen_cahn** only for a scalar,
  dimensionless translating tanh profile. The keys are
  **order_parameter_jump**, **tanh_width_m** and
  **delta_f_j_m3_per_drive**. The last value is the signed right-minus-left
  energy-density response. For a jump Δφ and width δ the squared gradient
  integral is (Δφ)²/(3δ). Multiply the measured velocity response by this
  integral and divide by the energy-density response to obtain the
  Allen–Cahn coefficient in m³/(J s). Pinned walls, nonlinear response and
  inconsistent signs withhold the coefficient.
- **relaxation_time_fit** uses measured first 1/e crossings. Compare rate
  and temperature windows and inspect the held-out error before interpreting
  an extrapolated singularity.

See sampled histories (external reference `src/tests/test_kinetic_outputs.py`) and
paired protocols (external reference `src/tests/test_kinetic_protocols.py`) for small numerical
controls.

## Directed motion and spatially resolved diagnostics

The opt-in functions in [impact.py](impact.py), [shock.py](shock.py)
and [field_analysis.py](field_analysis.py) leave the ordinary fixed-step
MD task unchanged. Use Cartesian row coordinates in Å and velocities in m/s.
The integrator converts velocities to Å/fs internally. The rigid drives
assume two periodic in-plane vectors and the positive normal a × b.

- `adaptive_md` accepts two half steps after checking the excursion, position,
  velocity and local energy error. Use the returned times. Step doubling
  costs three extra force evaluations per trial, including rejected trials.
- `irradiation_scan` requires a stationary LJ test lattice, ordered energies
  and a common observation time. Missing or repeated threshold crossings
  yield no bracket. Validate any physical short-range interaction separately.
- `deposit` schedules injections before each named step. Reassemble equal
  absolute times using the step and trace index. Use `surface_diffusion`
  on a fixed resident cohort in the substrate frame. Its fitted coefficient
  is null if the existing MSD checks cannot identify diffusion.
- `piston_drive` and `shear_drive` prescribe wall velocities without a thermostat.
  Report external work separately from wave and bulk stress. A constrained
  `hugoniostat` endpoint can satisfy H=0 without a stationary shock.
- `shock_balance` expects unwrapped depths and downstream internal energy
  after streaming subtraction. Supply compression-positive normal pressure.
  Optional storage uses a front-following control volume. A lab-fixed
  energy derivative cannot be substituted.
- `cooperative_hops` groups edges sharing a site in a frame. Spatial fields
  require supplied extensive tensile stress-volume and nonconvective
  atomic heat currents. The finite-lag estimate assumes three dimensions.

[Input decks and acceptance limits](../../examples/analysis_controls/README.md#dynamics-and-campaigns)

## CPU trajectory analysis

With [automatic scheduling](../core/README.md#single-node-execution), small
MSD and VACF column blocks can run in the caller. Each block retains the
full time axis. Larger blocks or explicit local multiprocessing use workers.

A [CPU thread budget](../core/README.md#native-openmp-kernels) can enable
private radial histograms for RDF and coordination. Frame cells and
periodic image shifts remain distinct. Only the zero translation of a site
paired with itself is removed. Direct MSD partitions lags. For a component
$x$ and lag $k$, sum $[x(t+k)-x(t)]^2$ over all $N-k$ time origins and
divide by $N-k$ before any requested atom average. The result is in Å².

For large FFT arrays the optional power product computes $X X^*$ in place
before inverse transformation. GNU OpenMP retains NumPy for this step
because long-trace timings showed no reliable gain. VACF and total current
keep their existing lag normalization and charge conventions. The archived
AgI comparison checks all eight signed and total curves against independent
correlations and cumulative integrals. It does not assess sampling quality.

## Extrapolation monitoring

The [shared risk policy](../validation/README.md#online-risk-monitoring)
checks initialization, equilibration and production at `risk_interval`.
On a pause, retain the checkpoint and journal. Inspect the archived
geometry first. To replay with the same physical inputs, set a reviewed
policy, for example `risk_action = warn`, and use the normal resume path.
The latest saved integration boundary may precede the trigger. A new model
requires a new run.

Optional `risk_temperature_max_k` and `risk_pressure_abs_gpa` test the
instantaneous kinetic temperature and absolute 3D hydrostatic pressure.
Choose limits for the system size and ensemble. An instantaneous spike
is not a calibrated force error. See [site and MD controls](../validation/README.md#site-risk-and-md-limits).

For adaptive shadow checks in a validated MACE task sequence, see
[online deployment checks](../validation/README.md#online-deployment-checks).
The alert frame can follow the last committed MD step. Recover from
the integrator checkpoint with its matching history.
