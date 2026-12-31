# Isothermal free energies and enhanced sampling

From [the example directory](../../examples/free_energy/) run
`canvas --run task.in`. Inspect `sample_free_energy.json` and
`sample_pmf.pdf`. No potential file, structure or PyMBAR is required.
Supply energies in eV per simulated system at one positive temperature
in kelvin and a consistent phase-space measure. Use equilibrated ordered
samples, matching atom identities, constraints, ensembles and energy zeros.

```python
from canvas.free_energy import estimate

data = estimate(dict(estimator="bar", temperature_k=300,
                     forward_ev=[0.2, 0.2], reverse_ev=[-0.2, -0.2]))
print(data["delta_f_ev"])  # 0.2 eV for a constant shift
```

`estimate(params)` is in memory. `run_free_energy(params)` writes JSON and
a separate TI or PMF plot when enabled. Set `output_prefix` and use
`[plot]` with `auto_plot = false` to skip plots.

![Equilibrium free energies — Select an estimator for the available state data, check diagnostics and report free-energy differences.](figures/free_energy.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Ordered equilibrium samples] --> B[TI or exponential averaging]
    A --> C[BAR or MBAR]
    D[1D potential] --> E[Biased MC windows]
    E --> M[MBAR reweighting]
    M --> F[Overlap and reweighted PMF]
    D --> G[Adaptive bias or metadynamics]
    G --> I[Update bias from accumulated samples]
    I -->|Continue sampling| G
    I --> H[Provisional PMF]
```

</details>

## Estimators

Write β = 1/(k_B T). Differences use final minus initial states.

- `ti` requires `lambda_grid` from 0 to 1 and `derivatives_ev`, one series
  of ∂U/∂λ per coupling. Integrate the means by trapezoids. The signed
  difference from a coarser grid is a sensitivity check.
- `frenkel_ladd` assumes λ = 0 is the pinned classical Einstein reference.
  Supply one positive `reference_thz` frequency per unconstrained normal
  mode in cycles/ps. F_ref = k_B T Σ ln(hν/k_B T). Add the TI difference
  to obtain the pinned endpoint free energy. Match the constraints on
  both endpoints. For the optional equivalent-site correction and
  size extrapolation, see below.
- `fep` takes `forward_ev` = U_B − U_A sampled in A. Compute
  −β⁻¹ ln ⟨exp(−β ΔU)⟩. `bar` adds `reverse_ev` = U_A − U_B sampled in B.
  Two-state MBAR solves the Bennett equations with unequal counts.
  The forward and backward FEP sum estimates closure error.
- `mbar` uses a K by ΣN matrix `energies_ev` and `sample_counts` in
  source-state order. For reduced energies u and offsets f, solve
  exp(−f_i) = Σ_n exp(−u_in)/Σ_j N_j exp(f_j − u_jn), fixing f_0 = 0.
  All K states require samples. Offsets are returned in eV.
- `umbrella` expects `windows` containing center, stiffness and samples
  in a common coordinate. With bias k(x−c)²/2 in eV, the shared unbiased
  potential cancels. Reweight to zero bias, sum probability per interval
  in `bin_edges`, and compute −k_B T ln(probability/bin width) relative to
  the minimum. Bins include the left edge and the last bin includes the
  right endpoint. Empty bins are null. The reported ΔF refers to the
  last versus first biased window, not a PMF barrier.

## Generating samples

For short LJ windows, [automatic scheduling](../core/README.md#single-node-execution)
can avoid a cold process pool. Each window retains its independent random
seed and complete equilibration and production history.

![Biased Monte Carlo sampling — Reweight umbrella windows with MBAR or update an adaptive bias during Monte Carlo sampling.](figures/free_energy_bias.svg)

`sample_umbrella`, `metadynamics` and `abf` operate on a single Cartesian
coordinate with flat measure. Supply an ordered `potential_curve` of
[coordinate, eV] pairs, `bin_edges` within the curve and a positive
`proposal_width`. A cubic spline interpolates energy. Metropolis moves
are uniform in ±width and outside proposals are rejected. Defaults are
10000 production steps and seed 0. These walks have no physical time.
They do not bias an atomistic MD engine or account for hidden coordinates.

- `sample_umbrella` takes center and stiffness only, with a separate
  20% warmup per window. Check equilibration and overlap.
- `metadynamics` adds Gaussian hills of `hill_height_ev` and standard
  deviation `hill_width` every `bias_interval` steps (default 100).
  The negative final bias estimates the relative PMF. Check boundary
  effects, hill size, resolution and independent walks.
- `abf` averages the spline derivative by bin and integrates it to give
  the PMF. The negative integral biases subsequent moves, ramping each
  bin's estimate up to full strength after `bias_interval` observations.

The adaptive estimates are provisional even when every bin was visited.
The overlap spectral gap and inverse squared weight sums diagnose MBAR
support. A gap below 1e-8 or failure to converge stops the estimate.
Statistical inefficiency uses autocovariances through the first positive
sequence of lags for each derivative, coordinate or state energy contrast.
Constant or very short series return null. Weight counts do not include
time correlation. Neither diagnostic proves equilibration. Use block
analysis and independent replicas before quoting uncertainties.

For the [atomistic CPU windows](../atomistic/README.md#independent-cpu-windows),
seeds depend on the sampling seed and window index. The estimator receives
completed windows in input order. Unfinished windows restart from their
own seed. Keep a distinct output prefix for each thermodynamic system.

## Absolute solid free energy

Run `canvas --run task.in` in [anchor](../../examples/atomistic/anchor/)
for an analytic case, or use [atomistic TI](../atomistic/README.md) to
generate the integrands with a potential. Python callers pass the same
section to `estimate` or `run_free_energy`. Without the following inputs
the original pinned result is preserved.

For `estimator = frenkel_ladd`, supply `site_count` N, `volume_a3` V,
`anchor_mass_amu` m and exactly 3(N−1) frequencies. The
[Einstein molecule convention](https://doi.org/10.1063/1.2790426) fixes
one particle and restores the translation and momentum of the anchor.
For N equivalent sites of identical atoms in a 3D crystal,

\[
\Lambda=h/\sqrt{2\pi m k_BT},\qquad
F_N=F_{\rm pinned}-k_BT\ln[V/(N\Lambda^3)] .
\]

Both V and the thermal wavelength use Å units. The factor 1/N accounts
for the assignment of indistinguishable particles to equivalent sites.
Use a single crystal basin with no exchange or diffusion. This expression
excludes substitutional disorder, inequivalent sites and orientational
multiplicities. The returned absolute energy is classical and shares
the potential energy zero. It includes any static offset in the supplied
derivative. Read `absolute_free_energy_ev` or `free_energy_ev_atom`.

Optional `size_series` adds other [N, F/N] pairs at the same T, density,
composition, potential and shape family. CANVAS fits \(F_N/N=f_\infty+c/N\)
by least squares including the current cell. Inspect `infinite_size_ev_atom`
and residuals. Two points only determine the line. Check multiple sizes
and sensitivity to logarithmic corrections before using an extrapolation.

## Fixed-pressure melting

Copy [melting](../../examples/atomistic/melting/) and run
`canvas --run task.json`. The constructed example gives 72.2222 K in
`sample_free_energy.json`. With `estimator = melting` give one of two tables
in increasing positive kelvin, in eV per atom at common pressure and
composition. Use the same energy and entropy reference for both phases.

- `gibbs_table` contains [T, G_solid, G_liquid]. Interpolate the difference
  linearly between adjacent samples.
- `enthalpy_table` contains [T, H_liquid − H_solid]. Supply
  `reference_delta_g = [value]` at the first T. Integrate
  \(d(\Delta G/T)/dT=-\Delta H/T^2\).
  For \(\Delta H=aT+b\), subtract
  \(a\ln(T/T_i)+b(1/T_i-1/T)\) from \(\Delta G_i/T_i\).
  This requires independently established reference data.

Positive ΔG favors the solid. `crossings_k` records resolved sign changes.
Only a unique solid-to-liquid crossing gives `melting_temperature_k`.
Multiple, unbracketed or boundary-only roots leave it null. Never infer
an independent melting point by integrating from an assumed melting point.
Optional `growth_rates` rows contain T followed by independent solid growth
speeds in m/s. The [coexistence](../coexistence/README.md) estimator needs
at least three accepted speeds per endpoint for its 95% sign test.
Its velocity bracket and comparison are separate from the Gibbs root.

![Melting estimates — Check Gibbs differences or integrate enthalpy differences from an anchor. Optionally compare with a coexistence bracket.](figures/free_energy_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Paired Gibbs values] --> C[Liquid minus solid Gibbs energy]
    B[Enthalpy differences and anchor] -->|Integrate| C
    C --> R{Unique positive-to-negative crossing?}
    R -->|Yes| D[Melting temperature]
    R -->|No| X[Unresolved]
    E[Optional growth speeds] -.-> F[Coexistence bracket if resolved]
    F -.-> G[Compare at fixed pressure]
    D -.-> G
```

</details>

See paired checks (local archive `benchmark/phase4a_20261213/README.md`).

## Two-dimensional surfaces

Run `canvas --run task.json` in [fes](../../examples/enhanced_sampling/fes/).
Read `sample_free_energy.json`, `sample_heatmap.pdf` and `sample_contour.pdf`.
Use `estimator = fes` with positive `temperature_k`, two arrays in
`bin_edges`, N pairs in `cv_samples`, optional dimensionless `log_weights`
and optional `periodic_axes` (two booleans, both false by default).
Periodic edges must span exactly 2π. The grid uses [first CV, second CV].
Give unbiased observations or precomputed log weights. Raw biased samples
require reweighting first. [Atomistic umbrella](../atomistic/README.md)
performs this reweighting directly from the restrained windows.

With per-sample log weight l, the bin probability is
\(p_b=\sum_{n\in b}\exp(l_n)/\sum_n\exp(l_n)\).
For [MBAR](https://doi.org/10.1063/1.2978177) the unbiased weight is
proportional to \([\sum_k N_k\exp(f_k-\beta B_k)]^{-1}\), where B is the
harmonic bias and f is the dimensionless state offset. The density PMF is
\(-k_BT\ln(p_b/\Delta A_b)\) shifted to zero at its minimum. Empty cells
are null. Heat maps preserve cell widths. Contours use supported centers.
`minima` contains zero-based indices, with one representative per connected
flat minimum. The barrier from the global minimum is the least possible
maximum energy along a face-connected grid path minus the starting energy.
Disconnected minima have null barriers. Test grid and support sensitivity.
A histogram barrier is not a transition-state search.

## Block uncertainty

Run [uncertainty](../../examples/enhanced_sampling/uncertainty/) using
`canvas --run task.in`. Pass ordered signed eV observations per independent
cycle leg to `cycle_series_ev` with `estimator = uncertainty`. The closure
is the sum of leg means. This requires additive increments whose means
estimate each leg, not raw nonequilibrium work. For M complete blocks with
means b, the standard error is \(s_b/\sqrt M\) with sample standard deviation.
Trailing observations are excluded only from block means. The report also
includes the existing autocorrelation diagnostic.

Set `bootstrap_replicates` to at least two (default 0, disabled),
`block_size` in observations (default 1) and `sampling_seed` (default 0).
Each replicate draws independent circular blocks per source, keeps all
state evaluations of each configuration together, trims to the original
length and recomputes the statistic. The interval uses the 2.5% and 97.5%
quantiles. At least two blocks per source are required. For data-only TI,
Frenkel–Ladd, FEP, BAR and MBAR the resampled statistic is ΔF. Prefer
blocks longer than the measured correlation time and check stability across
lengths and independent seeds. The interval excludes systematic errors.

![Reweighted profiles — Reweight umbrella windows for profiles and barriers. Separately resample ordered blocks for uncertainty intervals.](figures/free_energy_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  A[Window samples] --> B[MBAR weights]
  B --> C[Density and free energy]
  C --> D[Minima and grid barriers]
  E[Ordered series] --> F[Circular blocks by ensemble]
  F --> G[Recomputed estimator and interval]
```

</details>

Independent comparisons and limitations (local archive `benchmark/phase4b_20261213/README.md`)

## Ordered references, switching work and isotope effects

`canvas.free_energy.solid.ordered_crystal` adds an independently integrated
pinned free-energy difference to the classical Einstein reference.
Supply site masses in amu, spring stiffness in eV/Å² and one sublattice
label per translational orbit. The release factor is V divided by the
number of equivalent translations and by the cube of the anchor thermal
wavelength. Check the full zero-based site history. Any site exchange
terminates the segment. The formula assumes a fully ordered bulk crystal.

`canvas.free_energy.work.switching_work` accepts equal numbers of independent
equilibrium-start trials from `canvas.atomistic.driving.pull`. Match
temperatures and boundary conditions and reverse the center schedule.
Supply the minimum effective count for exponential weights and a bootstrap
replicate count and seed. Check the two signed Jarzynski estimates,
dissipation and the bootstrap interval for the Crooks likelihood fit.
Nonoverlapping ranges or a low effective count withhold the combined
estimate. Compare independent speed series and equilibrium TI or BAR
before choosing a protocol. An interval alone cannot rule out missed tails.

Both ring samplers report centroid-virial kinetic energy estimates.
`ring_polymer.isotope_fractionation` integrates minus the kinetic energy
over log mass on the same grid in each phase. Pass one row per bead count
and one column per isotope mass for the substituted nucleus. The reported
log ratio is heavy-to-light enrichment in A relative to B. Examine bead
changes, mass-grid quadrature, autocorrelation and independent samples.

## Comparing recorded pulling speeds

Import **compare_switching** from **canvas.free_energy**. Supply a list of
protocol groups, each with **system_id**, **forward** and **reverse**.
Every direction contains independent equilibrium-start records from the
same physical model. Give each schedule a distinct name and unique trial
seeds, the same endpoints, thermostat, time step, trial count and cell.
Choose **minimum_effective**, **bootstrap**, **seed** and **max_duration_fs**
before examining results.

Each schedule retains its own two Jarzynski estimates, Crooks fit,
overlap, effective counts and bootstrap interval. The mean excess work is
half the sum of mean forward and reverse works in eV. Selection requires
at least two qualified schedules inside the time budget, a common
interval intersection and nonnegative excess work. Ties favor shorter
durations. A null selection leaves the raw diagnostics intact. Confirm
preparation, use independent holdouts and examine the tails before
drawing a physical conclusion.

The paired-speed example (external reference `src/tests/test_kinetic_protocols.py`) includes
the reversible reference and an intentionally inadequate fast protocol.

## Exchange on a bounded one-dimensional landscape

[replica_sampling](exchange.py) takes an ordered energy table in eV, increasing
temperatures in K, histogram edges and a proposal half-width in the coordinate
unit. Adjacent temperature slots alternate exchange attempts. A shared hill
history may be grown from the cold slot. It freezes before the equilibration
interval. Only subsequent cold-slot samples receive exp(B/kT) weights.
Changing the curve, temperatures, seed or bias schedule invalidates a restart.
Pass `checkpoint` and the number of **additional** sweeps to continue.
Weight ESS excludes time correlation. This method estimates populations,
not physical rates. [Runnable input](../../examples/analysis_controls/replica_sampling/README.md)
