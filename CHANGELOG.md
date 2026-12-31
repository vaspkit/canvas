# Changelog

## CANVAS Version 1.1.0 (01 Feb. 2027)

### Added

- Added optional [HyFF inference](src/potentials/README.md#hyff) for isolated
  structures and fully periodic cells, including energy, forces and periodic
  stress. Adapted [PR #4](https://github.com/vaspkit/canvas/pull/4) by
  [mintleaf84](https://github.com/mintleaf84) to the 1.1.0 potential registry,
  workflow and CPU worker interfaces. MACE and HyFF can share PyTorch 2.7
  on Linux x86-64 with Python 3.11 or 3.12.

- Live quick and standard model benchmarks, target- and time-constrained
  recommendations, source-held-out alarm audits and live property bands.
- Ordered evaluation reuse for reviewed serial scans, expanded task coverage,
  and bounded validation-driven training adjustments in adaptive campaigns.
- Task-specific property evidence, signed sliding energies, calibrated property
  bands and bundled material comparisons with original acceptance criteria.
- Reviewed training snapshots, adaptive multi-round acquisition planning and
  opt-in portable deployment checkpoints for MD, NEB and SSNEB.

- Reviewed MD and NEB deployment restarts, stress and pressure diagnostics,
  committee diversity and environment drift monitoring.
- Periodic training-label comparisons, versioned split exports and source-level
  uncertainty calibration with material holdouts.
- Costed production audits, inference packages, VASP retry accounting and
  nine task-specific model assessment presets.

- Adaptive online MACE checks with per-site alerts, separate image histories
  and controlled pauses for deployed calculations.
- Potential diagnostics with Cartesian Hessians, cell repetition and vacuum
  tests, plus versioned dataset reviews with grouped split proposals.
- Joint active-learning stopping criteria, validation history replay and
  failure-specific retry limits for static VASP labels.
- Grouped uncertainty audits with held-out calibration, source resampling,
  correlated sampling errors and paired property covariance.
- Task-level MACE model selection with domain checks, model locks, shadow
  predictions, isolated fallback runs and reusable failure history.
- Archived and live material benchmarks with version comparisons, model
  recommendations and JSON, Markdown and PDF reports.
- Shared label and cost budgets for risk-triggered learning, with resumable
  multi-event acquisition and retained feedback across rejected proposals.
- Physical validation of isolated pairs, cutoff regularity, strained and
  disordered structures, phase ordering and short-time NVE drift.
- Live acquisition and acceptance probes for phase, surface, GSFE, tension,
  hopping rates, QHA, TOEC and group velocities. Matched member archives
  support regression limits, event branching and activation-energy fits.

- Site-level force calibration, MD temperature and pressure limits, and
  isolated property scans in risk-triggered active learning.
- Cost-adjusted promotion vetoes, acquisition switching and stopping rules.
- Label audits, low-dimensional stiffness and curve training objectives,
  bulk QHA and TOEC committee propagation, and validation-gated inference.

- [Local confidence](src/validation/README.md#local-confidence) with MACE
  features, grouped calibration, common-error diagnostics and scan screening.
- [Training target generation](src/active_learning/README.md#generating-property-training-targets)
  from independent labels, cost-aware selection and per-round benefit reports.
- [Adaptive MACE training](src/train/README.md#adaptive-mace-training) with
  gradient balancing, conflict projection, replay and property monitoring.
- [Extended propagation](src/validation/README.md#extended-member-propagation)
  from live committees or matched archives, plus reversible local model
  promotion and recommendation using independent property evidence.
- [Property-directed active learning](src/active_learning/README.md#property-directed-learning)
  with independent property references, regression and retention checks,
  grouped uncertainty calibration, automatic acceptance and candidate
  selection by estimated variance reduction.
- [Member-specific uncertainty propagation](src/validation/README.md#member-specific-geometry)
  for relaxed EOS, elastic, phonon and defect calculations and independently
  optimized NEB and SSNEB paths.
- [Material-property training](src/train/README.md#fitting-energy-curves-full-stiffness-spectra-and-defects)
  for relative EOS energies, full clamped bulk stiffness, commensurate
  phonon spectra, neutral defects and bidirectional migration barriers.
  Compare training predictions and validation errors before and after tuning.
  Committee propagation now includes EOS curves, SJEOS fits and defect energies.
- [Local model registry](src/validation/README.md#model-registry-and-recommendation)
  with content-addressed benchmark records, matched label and timing checks,
  threshold-based recommendations and shared JSON and Markdown reports.

- [Risk-triggered production](src/active_learning/README.md#risk-triggered-production)
  for MD, relaxation, NEB and SSNEB. Source-group splits, joint condition
  checks, calibrated energy, force and stress alerts, validation tails and
  energy contrasts support committee decisions. Fixed candidate pools can
  opt into one-batch label prefetch and bounded parallel VASP retries.

- [Sample and retrain automatically](src/active_learning/README.md#sample-and-retrain-automatically)
  with monitored MD, committee selection, verified labels, validation gates,
  frozen test reporting and fresh-process checks of exported MACE members.
  [Periodic campaigns](src/active_learning/README.md#periodic-campaigns-and-risk-snapshots)
  support shared multi-condition NPT acquisition, screened state carryover,
  risk snapshot replay and stress-aware training and promotion.
  Existing trajectory-based campaigns retain their defaults.

- Propagate [committee disagreement](src/validation/README.md#automatic-property-uncertainty)
  to matched phonon frequencies, clamped elastic constants, forward and
  reverse fixed-path barriers and fixed-window Green–Kubo tensors.

- Resume [relaxation](src/relax/README.md#optional-risk-monitoring),
  [NEB and SSNEB](src/neb/README.md#optional-risk-monitoring) after a
  monitored risk pause with validated trial or band state.

- Support [MACE heat currents](src/md/README.md#green-kubo-heat-transport),
  mixture and sheet responses, [paired HNEMD and dual-bath NEMD](src/atomistic/README.md#driven-heat-transport),
  spectral currents and grouped mode conductivities. Reduce heat-current
  memory for two-layer ScaleShiftMACE by reusing periodic graph features. Use site energy
  derivatives for EAM heat transport while preserving the stress partition.
- Add [model inspection, export and independent verification](src/validation/README.md#mace-deployment-and-verification),
  deployment benchmarks, online risk archives and held-out committee diagnostics.
- Support [MACE property targets](src/train/README.md#property-targets-for-mace)
  and an optional [committee deployment gate](src/active_learning/README.md#verify-deployment-before-accepting-a-committee).

- Accelerate frozen CPU float64 MACE inference with sparse symmetric
  contractions, fused equivariant message aggregation and analytic
  first derivatives. Reuse the sparse contraction for Cartesian Hessian
  products. Unsupported operations retain their Torch path.

- Reuse [MACE neighbor lists and static tensors](src/potentials/README.md#repeated-mace-inference)
  for compatible MD, relaxation, NEB and FC2 evaluations. Reduce unsampled
  MD snapshot copies and accelerate large-cell relaxation overlap checks.

- Reuse CPU workers across compatible calculations, dispatch independent
  [QHA volumes](src/qha/README.md#cpu-workers-in-a-volume-sweep), and split
  MACE batches by graph size. Automatic scheduling avoids process startup
  for short offline MSD/VACF analyses and small LJ sampling jobs.

- Added optional [MPI task distribution](src/core/README.md#mpi-task-distribution)
  for independent CPU calculations, hybrid OpenMP and q-point scheduling,
  and volume-specific QHA displacement checkpoints.

- Added [optional CPU OpenMP kernels](src/core/README.md#native-openmp-kernels)
  for empirical potentials, lattice dynamics, phonon unfolding and offline
  MD analysis. They use the existing per-process thread budget.

- Added [single-node scheduling](src/core/README.md#single-node-execution)
  for independent force evaluations, strain and volume samples, NEB images,
  lattice dynamics, stochastic replicas and offline trajectory analysis.
  CPU workers return ordered results and share the workflow CPU budget.
  Unchanged inputs retain serial execution.

- Extended [automatic verification](src/validation/README.md#check-a-batch)
  to all 190 analysis tools. Reports distinguish independent input reductions,
  result identities, discrete checks and metadata contracts. Replay checks
  stored outputs without running the original simulations.

- Added opt-in adaptive Verlet steps, directed LJ impact scans, scheduled
  deposition, prescribed piston and shear drives, compressed-state projection
  and separate checks of wave fronts and jump conditions.
- Added residence-filtered surface diffusion, simultaneous hop networks,
  spatial fields, defect histories, thermal window comparisons, flow curves,
  hysteresis and restartable replica exchange with optional bias buildup.
- Added scan planning, diagnostic flags, budgeted analysis batches, verified
  archive queries, Markdown observations and registered reference reductions.
  See the [22 runnable controls](examples/analysis_controls/README.md#dynamics-and-campaigns).

- Added [thermal and coupled-response examples](examples/analysis_controls/README.md)
  for anisotropic thermoelasticity, centroid stability, phonon gap refinement,
  surface spectra, event-resolved heat transport and thermal emission.
- Added constrained core relaxation, glide mobility, connected crack tracking
  and stress-dependent hydrogen capture and separation.
- Added matched wall-path kinetics, rotated piezoelectric tensors, nonlinear
  dielectric fits, layered SH waves and registry reconstruction diagnostics.
  All use the existing `analyze` request and workflow transform.
- Added opt-in [convergence ladders](src/convergence/README.md), trial
  settings and replica provenance. Inactive derivative steps and DOS meshes
  on fixed band paths no longer produce convergence recommendations.
- Added [target-specific model checks](src/validation/README.md), local
  environment alerts, independent holdout confusion counts and matched
  committee spread diagnostics.
- Added the shared `derivative_method` selector for phonons, third-order
  force constants, elastic and piezoelectric response, stability analysis
  and saddle searches. Existing inputs retain `finite_difference`.
  [The Ar example](examples/phonon_Ar/README.md) demonstrates `autodiff`.
  Use `auto` to select the method during backend preflight.
- Extended the selector to QHA and unfolding IFC extraction. Eligible FC2
  calculations reuse symmetry-related Hessian products. Third-order AD
  groups requests by Hessian row. Workflow FC2 ports preserve the resolved
  derivative method.

- [Free PbTiO3 twin migration](examples/wall_migration_PbTiO3/README.md)
  checks both relaxed polar variants and both wall endpoints with fixed-cell
  Gamma phonons before CI-NEB. Ordered pre-relaxed endpoints can be supplied
  as a pair. The benchmark (local archive `benchmark/polar/README.md`) verifies phonon
  checkpoints, barrier normalization, convergence and five interface records.

- Added [portable analysis requests](examples/analysis_controls/README.md)
  for response tensors, modes, transport, mechanical histories, structure
  mapping, data selection, training reviews and physical comparisons.
  Python, direct CLI, INI, JSON, MCP and workflow nodes share the registry.
- Added signed-curvature checks for constrained ribbons and buckling,
  periodic interpolation of supplied out-of-plane polarization maps,
  and NEP4 element expansion with a held-out training check.
- Use the exact SI energy per area conversion for hydrogen separation work
  at fixed content or fixed chemical potential. Existing stress conversions
  are unchanged.
- Added branch-aware tensile refinement, pressure-dependent slip analysis
  and group-deletion diagnostics for shifted Lennard-Jones refits.
- Preserved JSON overrides on preflight replay. Nested rendering settings
  now invalidate plots separately from their underlying calculations.
- Corrected the sheet NAC diagnostic for rotated periodic subspaces and
  skew vacuum vectors. Retained the bulk reciprocal-space convention.

- Added [offline trajectory checks](examples/md_analysis/controls/README.md)
  and a [seven-node Ar workflow](examples/workflow_profile_Ar/README.md)
  with restart and an independent energy reference.
- Added [worked examples](examples/README.md) for powder
  diffraction, frozen-mode coupling, acoustic waves, displaced harmonic
  emission, binary pair cluster expansion, Markov kinetics, microkinetics,
  hydrogen occupancy and dislocation energy profiles. Their input assumptions
  and the scope of the comparisons are documented with each example.
- Added per-frame single-point evaluation and restart, receipt queries,
  physical comparison records, joint scan diagnostics, workflow property
  ports, a materials overview and explicit recalculation decisions.
- Extended trajectory identity checks, stress-based viscosity analysis,
  electrical response diagnostics, training holdout checks and defect analysis.
  Native ExtXYZ exports now preserve the ensemble across reloads. Geometry
  operations retain supported boundary metadata and warn about intentional
  legacy constraint resets.

- [Adaptive kinetic Monte Carlo](src/akmc/README.md)
  discovers off-lattice jumps from a single starting structure, verifies
  both endpoints, and samples a versioned event catalog with constant or
  Vineyard prefactors. It supports ordered CPU searches, resumable
  residence-time sampling and tracer, collective and vacancy diagnostics.
  Bidirectional barrier windows, per-center repeat diagnostics and
  two-offset connectivity checks help audit candidate jumps. Optional
  periodic saddle seeds and multi-direction descent detect branching
  without counting the same saddle twice. In the [four-well example](examples/akmc_Ar_four_well/README.md),
  independent EON searches matched all 16 observed directed channels.
  The largest relative difference in total escape rate across the four
  basins was 0.01684%. See the [four-well example](examples/akmc_Ar_four_well/README.md).

- [Neutral ferroelectric walls](src/ferroelectricity/README.md) now support
  matched 180° and 90° cells, signed excess energies, layer profiles and
  constrained CI paths. The `domain_wall` benchmark checks five execution
  routes on BaTiO3 and PbTiO3 and distinguishes a path maximum from a
  verified constrained saddle.

- [Finite-temperature ferroelectricity](src/ferroelectricity/README.md)
  now supports branch-resolved phase diagnostics and electrocaloric
  integration, isolated field ramps with matched controls, thermal grid
  replay without weights and individual plots. The `phase_ec` benchmark
  checks both modes through all five interfaces.

- [Ferroelectricity](src/ferroelectricity/README.md) now supports independent
  polar MD replicas, stored or recomputed frame dipoles, conditional
  pyroelectric fits, and local ABO3 polarization with periodic domain and
  wall diagnostics. Use `python benchmark/run.py polar_md` with a replay
  archive or an explicit compute request.

- [MACE-Field transfer](examples/train_field_transfer_ZnO/README.md) now supports
  piezoelectric strain slopes, initial gradient balancing, selective unfreezing,
  joint checkpoint heads with force replay, and separate material diagnostics.
  Use `python benchmark/run.py field-transfer` for the five-route regression.

- Added [joint MACE-Field response fitting](src/train/README.md#native-mace-field-fine-tuning)
  for clamped piezoelectric coefficients, Born charges and electronic
  permittivity, with material-balanced losses and per-property RMSE curves.
- Added [MACE-Field fine-tuning](examples/train_field_ZnO/README.md) on
  proper clamped-ion piezoelectric coefficients, with grouped validation,
  an epoch-zero baseline and a separate, reload-checked native checkpoint.
- Added the AlN and ZnO P0 electrical benchmark (local archive `benchmark/polar/field_heads/README.md`)
  and fixed the extraction of undisplaced forces and band gaps for
  finite-displacement VASP response records.
- [Quasistatic field loops](src/ferroelectricity/README.md) with ordered
  continuation, restart, adaptive switching brackets and closure checks.
- [Piezoelectricity](src/piezoelectricity/README.md) with fixed and relaxed
  ions, bulk and sheet response, direct and converse coefficients, dielectric
  boundaries, coupling and signed directional plots. Includes ten polar
  examples and a five-route numerical regression (local archive `benchmark/polar/README.md`).

- Added [field relaxation and sliding CI-NEB](src/ferroelectricity/README.md),
  separate field and registry plots, low-energy NEB reporting, and the
  bias regression (local archive `benchmark/ferroelectricity/README.md`).

- Added [chain and sheet polarization](src/polarization/README.md),
  [vector sliding maps](src/gsfe/README.md) and the `sliding` benchmark.
  The field backend reports a cell polarizability for open boundaries.
  Existing three-dimensional response units are unchanged.

- Added native MACE-Field inference, finite-difference electrical response
  tests, full BORN export, directional Γ frequencies, ionic permittivity,
  polar mode distortions with workflow ports, fixed-strain Landau fitting
  and curvature-checked CI-NEB switching. Run the
  field regression (local archive `benchmark/ferroelectricity/README.md`) via
  `python benchmark/run.py ferroelectricity`.

- Added the [MACE-Field backend](src/potentials/README.md#electric-fields),
  [bulk polarization](src/polarization/README.md) and
  [frozen polar paths](src/ferroelectricity/README.md) with optional Born charges.

- Extended [MACE replay training](src/train/README.md#multiple-downstream-heads)
  to additional downstream heads with independent input pairs, per-head
  validation losses and restart checks for every partition.

- Added [native two-head MACE fine-tuning](src/train/README.md#joint-fine-tuning-with-local-replay)
  with local pretraining replay, masked missing replay stress, separate
  validation losses and restart checks for both data sources.

- Extended the scientific benchmarks (local archive `benchmark/validation/README.md`)
  to 33 registered tasks with atomistic, battery, database, diffusion, dimer,
  free-energy and potential-validation checks.

- Added one-command T01–T14 tensile regression (local archive `benchmark/vasp/tensile_validation/README.md`)
  with verified VASP records, offline solver replay and numerical difference reports.

- Added [free shear at fixed uniaxial extension](src/tensile/README.md#free-shear-under-fixed-uniaxial-extension)
  for 3D joint L-BFGS and its nested fallback. Enable with `relax_shear = true`.
- Added optional `gpw_kmesh` sampling for [periodic silicon](src/potentials/README.md#silicon-gpw-reference)
  single points and relaxation. Existing inputs keep Gamma sampling.

- Added [joint ionic and transverse L-BFGS](src/tensile/README.md#native-transverse-relaxation)
  as the default for free lateral lengths. The nested inverse-BFGS method
  remains available explicitly and on joint nonconvergence.
- Made the [tensile stress-drop stop](src/tensile/README.md#stress-drop-stopping-rule)
  configurable. The default remaining fraction and peak thresholds are unchanged.

- Added compression-positive sheet pressure in N/m and axial force in nN
  to MTK NPT and PR NPH. See the [two Ar inputs](examples/md_Ar/README.md#sheets-and-wires).
- Added an [SSCHA full-spectrum diagnostic](src/sscha/README.md) for
  signed acoustic roots in historical archives. Sampling continues to use
  the translation-free subspace.

- Added [tensile stability plots](src/tensile/README.md#stability-plots)
  for minimum Gamma curvature and signed phonon frequencies. Mark the
  first flagged sample on the stress curve independently of its maximum.

- Added opt-in [tensile stability checks](src/tensile/README.md#fixed-cell-stability-during-loading)
  for the internal Gamma Hessian and commensurate finite-q phonons.
  See the Al VASP comparison (local archive `benchmark/vasp/README.md`).

- Added the optional [Python GPW adapter](src/potentials/README.md#silicon-gpw-reference)
  for periodic Si single points and structural relaxation, with
  [five-route checks and endpoint replay](examples/gpw_si/README.md).

- Added [paired examples](examples/entry_points/README.md) for the installed
  Python and C++ engines, including prescribed velocities, silicon single
  points and short MD, and a seven-volume argon QHA test.
- Added [SSCHA iteration recovery](src/sscha/README.md#resume-an-interrupted-ensemble)
  and separate harmonic and MD checkpoints for TDEP. The
  validation index (local archive `benchmark/scenarios/r6/README.md`) distinguishes
  numerical comparisons, file compatibility and experimental context.

- Added the [VASP static backend](src/potentials/README.md#static-vasp)
  for single points, relaxation, EOS and finite-displacement phonons.
  Added verified recovery, local MPI, mixed MACE workflows, authorized
  MCP execution and optional live Si campaign labeling.

- Added evidence checks for [EOS](src/eos/README.md),
  [SOEC](src/soec/README.md), [TOEC](src/toec/README.md),
  [NEB](src/neb/README.md), [Dimer](src/dimer/README.md),
  [GSFE](src/gsfe/README.md), [Crystor](src/crystor/README.md),
  [unfolding](src/unfolding/README.md), [MC](src/mc/README.md),
  [training](src/train/README.md) and [campaigns](src/active_learning/README.md).
  Missing evidence stays visible, including archived phonon data without bands.
- Added [scan advice and budget previews](src/convergence/README.md),
  [artifact identity and versioned review](src/io/README.md),
  explicit [workflow predicates](src/workflow/README.md),
  read-only [MCP quality queries and report details](src/mcp/README.md),
  [reference checks and uncertainty propagation](src/validation/README.md).
  The [AgI example](examples/md_analysis/README.md) demonstrates why a high
  fit score alone cannot establish diffusion. No production calculation was
  added to the R11–R30 offline audit (local archive `benchmark/audit/r11-r30-u3VBnr/README.md`).

- Added [R01–R10 scientific quality reporting](src/io/README.md#reading-scientific-quality-checks)
  to calculation logs, controller results and task receipts. The additive
  `scientific_diagnostic.quality` record separates numerical criteria, input
  geometry, model metadata and provenance. Native status fields remain intact.
- Added checks for active elastic stiffness and fit residuals, signed phonon
  modes, translation sums, physical DOS weight, QHA EOS sensitivity and
  thermal identities, IFC3 image ambiguity, transport closure, MD sampling,
  diffusion fit blocks and physical relaxation tolerances. Preflight uses
  the same explicit periodicity override as execution.
- Extended existing convergence scans to finite displacement and Gaussian
  broadening. Offline acceptance and five-route comparison (local archive `benchmark/audit/quality.9vr8JN/README.md`)
  retain the historical tolerances and distinguish sensitive or untested
  material settings from software regression results.
- Added [scientific convergence checks](src/convergence/README.md#scientific-checks-in-native-scans)
  for harmonic supercells, QHA volume sampling, conductivity meshes and
  IFC3 pair and triplet ranges. Native recommendations require both the
  scalar plateau and matching scientific profiles. Cached observations
  include the profile in the integrity check.
- Added a zero-pressure QHA endpoint refit from stored free energies and
  heat capacities, plus single-run warnings and receipt diagnostics.
  See the offline verification (local archive `benchmark/audit/confidence.IXhTDb/README.md`).
- Added progress updates for [relaxation](src/relax/README.md),
  [MD](src/md/README.md) and [phonon calculations](src/phonon/README.md).
- Added `paper_single` and `paper_double` [plot presets](src/io/PLOT_CONFIG.md)
  for fixed-size figures. Both omit titles and rasterize dense PDF meshes.
- Added ordered batch energy evaluation for independent
  [Monte Carlo](src/mc/README.md) trials in supported modes.

#### Reaction paths and transition states

- Extended [NEB](src/neb/README.md) with variable-cell solid-state NEB
  (SSNEB) for 2D and 3D structures, adaptive image insertion (AutoNEB),
  dynamic image relaxation (DyNEB) and multiple climbing images (Multi-CI).
  See the [GeSe transition](examples/neb_GeSe/README.md).
- Added [Dimer saddle searches](examples/dimer_Ar/README.md), bidirectional
  downhill checks and local Hessians selected by atom, element or radius.
  Vibrational analysis now separates rigid translations and rotations for
  free molecules, including linear molecules. A local Hessian establishes
  the saddle index only within the selected degrees of freedom.
- Added forward and reverse Vineyard and quantum harmonic transition-state
  rates, isotope masses and the Wigner tunnelling correction. Added MACE
  committee screening of path images for active learning.
- Added constrained CI-NEB examples for an [Al vacancy](examples/neb_Al_vacancy/README.md),
  [H in BCC Fe](examples/neb_FeH/README.md) and a
  [graphene vacancy](examples/neb_graphene_vacancy/README.md). Each includes
  equivalent Python, INI and JSON inputs. The surrounding atoms are fixed.

#### Diffusion and ionic transport

- Added an [offline transport example](examples/md_transport_AgI_Li3N/README.md)
  with six archived trajectories for α-AgI and lithium-deficient Li₃N.

- Added the [diffusion task](examples/diffusion_Li/README.md) for site and
  hop enumeration, symmetry reduction, reversible jump networks and
  kinetic Monte Carlo. The Python `run_orbits` helper solves one NEB path
  per symmetry orbit and reuses completed paths on restart.
- Added directional diffusion tensors, independent-replica uncertainty,
  trajectory-length diagnostics and Arrhenius fits. The
  [Li₃N example](examples/diffusion_Li3N/README.md) uses illustrative rates.
- Added [2D sheet conductance](examples/diffusion_Li_2D/README.md) in S,
  independent of the vacuum spacing. Set `effective_thickness_angstrom`
  to a positive physical thickness for an additional result in S/m.

#### Free energies and quantum sampling

- Added automatic umbrella windows, parallel sampling and reuse of completed
  windows. Extended [WHAM](examples/wham_double_well/README.md) with periodic
  coordinates, nonuniform bins, geometric corrections and uncertainty
  estimates. Added HILLS import and bias reweighting.
- Added fixed-end and finite-temperature string searches, including adaptive
  image spacing and importance sampling of normal hyperplanes.
- Added fixed-cell [path-integral MD](examples/pimd_Ar/README.md) for
  distinguishable nuclei and [periodic instantons](examples/instanton_double_well/README.md)
  for symmetric one-dimensional double wells. Instanton output includes
  the Euclidean action, a semiclassical prefactor and a warning when the
  rate estimate is sensitive to the integration limits.

#### Monte Carlo sampling and adsorption

- Added continuous-space grand canonical Monte Carlo (GCMC) through
  `mc_mode = "gcmc"` and the Python classes `GCMCEngine` and `GCMCResult`.
  The [GCMC examples](examples/gcmc_Ar/README.md) cover atomic and rigid
  molecular guests, mixtures, restricted exchange regions, multi-trial
  insertion and hybrid MC/MD moves.
- Added activity and [pressure scans](examples/gcmc_Ar/pressure/task.in)
  for pure gases and mixtures. Use the ideal-gas default or supply
  [fugacity coefficients](examples/gcmc_Ar/fugacity/task.in).
  [Dissociative adsorption](examples/gcmc_Ar/dissociation/task.in) uses
  the molecular reservoir chemical potential to exchange individual atoms.
  See the [MACE Pd–H example](examples/gcmc_PdH/README.md).
- Added adsorption isotherms, absolute and mass-based loadings, mixture
  selectivity and signed working capacity (last minus first scan point).
  Multicomponent isosteric heats use particle-number and energy fluctuations
  for ideal, nonreactive feeds. The estimator flags ill-conditioned or
  singular covariance matrices.
- Added Widom test-particle insertion on the initial configuration for
  excess chemical potentials and, at zero loading, Henry coefficients.
- Added [temperature replica exchange](examples/gcmc_Ar/exchange/task.in)
  at fixed activity or fixed atomic chemical potential. Checkpoints retain
  all replicas. Diagnostics report swap acceptance and walker round trips.
- Added `GCMCResult.summary()`, `isotherm()`, `export()` and `plot()`,
  archived plot replay and [workflow output ports](src/mc/README.md).
  Block statistics flag insufficient sampling when a standard error
  cannot be estimated.
- Added `canvas.mc.kmc.sample_log_rates` for kinetic Monte Carlo event
  selection and residence times. It accepts natural log rates and reports
  a numerical error if the waiting time falls outside floating-point range.

#### Workflows and diagnostics

- Added [active learning](src/active_learning/README.md) campaign audits,
  batched validation, frozen test-set reports and figure provenance.
- Added [MCP](src/mcp/README.md) tools for planning and recovering workflows,
  reviewing Slurm accounting records and reading ExtXYZ trajectories by page.
- Added offline input checks, archived model comparisons and joint assessment
  of [convergence scans](src/convergence/README.md). Scans support early
  stopping and scheduling budgets.

### Changed

- Use `canvas --model ACTION` for model commands. Existing scripts can still
  use `canvas model ACTION`.
- Use `canvas --model assess` and the `assess` action for model reliability
  checks. Existing `doctor` commands, inputs and Python imports still work.

- Reduced MPI collective overhead for small LJ tasks and phonon mesh
  blocks. Short MACE batches now use available ranks within the configured
  frame limit. Signed FC2 pairs stay together.

- [90° twin migration](src/ferroelectricity/README.md#constrained-migration)
  can anchor only the registry-invariant plane or run with all ions mobile.
  Existing two-plane clamps remain unchanged. Endpoint checks reject
  inconsistent anchors and rigid drift. The polar and B-site cage
  profiles must both confirm a one-layer twin hop before band creation.

- Preserve raw VASP piezoelectric tensors and apply the issue 119 PAW
  correction once for supported OUTCAR files. The field-119 benchmark
  separates corrected response, raw-only fields and Berry references.

- Renamed the [ferroelectricity task](src/ferroelectricity/README.md), its
  package, configuration section, CLI options, Python entry point and output
  suffixes to `ferroelectricity`. Use `canvas.run_ferroelectricity` and
  regenerate older inputs. The previous task name has no alias.

- Grouped [potential backends](src/potentials/README.md#backend-layout)
  under `empirical`, `dft` and `mlip`. Preserved existing input names, Python
  imports and restart identities for the relocated implementations.

- The [nested tensile solver](src/tensile/README.md#native-transverse-relaxation)
  reuses ionic curvature across nearby cells and scales the transverse
  inverse stiffness from the first positive update. This also applies
  to automatic fallback from joint L-BFGS.
- The [CLI](src/cli/README.md) generates help from registered options
  and sends the welcome banner to standard error.
- [Output preflight](src/io/config_paths.py) checks declared destinations
  against inputs, checkpoints and the overwrite policy. EOS now checks
  split figure names and configured formats before sampling.
- Moved shared task, parameter, potential, JSON and selector logic out of
  individual task adapters. Task symbols load lazily. Removed shadowed
  k-path methods and the global phonon patch to `Structure`.
- Separated EOS fitting and publication. A failed export retains the fit
  and records the failed stage. Retry with `engine.publish()`. SOEC prepares
  directional properties before export. Phonon and Crystor reports no longer
  depend on reading back saved text. MD keeps its result before export.

- Added an optional C kernel for nonperiodic Lennard-Jones calculations
  with a NumPy fallback.
- Isolated MCP workers on Linux and WSL2 and limited reads of saved files.
  Campaigns retain label reservations across reconnects and require separate
  approval before training on imported labels.
- Extended model compatibility checks to nested convergence tasks.

### Fixed

- Preserve training group labels when reading curated references.
- Keep archived calculation receipts available after the first campaign round.
- Support full MACE-Field TorchScript export and reload with the original
  field couplings, forces, stress and first and second electric derivatives.

- Restore full TorchScript export for ordinary ScaleShiftMACE checkpoints
  that have no electric-field layers.

- Added [local MPI failure detection](src/core/README.md#mpi-task-distribution)
  on Linux to end a blocked collective after another local rank exits.
  Restart still uses the last complete atomic checkpoint.

- Aligned [MACE-MH-1 fine-tuning](src/train/README.md#fine-tuning-a-mace-mh-1-head)
  with single-head MACE 0.3.16 training, including readout normalization,
  batch order, weight decay and clipping. Exports retain all heads. Start
  a new run from the eager model for older NumPy-shuffled checkpoints.

- Corrected [native MACE training on mixed-size configurations](src/train/README.md#scratch-initialization-and-restart).
  Force errors now use all Cartesian components in each batch. Shuffled
  scratch Adam and AdamW follow the MACE 0.3.16 training batch policy.
  Validation honors `valid_batch_size` and retains every frame.

- Aligned [native MACE scratch training](src/train/README.md#scratch-initialization-and-restart)
  with the residual block, train-only scaling, seeded batch order and AdamW
  controls of the MACE 0.3.16 reference fit. Older scratch optimizer states
  require a fresh run or fine-tuning from the saved eager model.

- Restored [periodic contacts in relaxation plots](src/relax/README.md#periodic-contacts-in-the-final-structure-plot)
  for skewed cells and slabs, preserving nonperiodic coordinates.

- Prevented unnecessary joint L-BFGS backtracking when a stationary
  tensile trial meets both tolerances within a bounded energy fluctuation.
  See the triclinic Si test (local archive `benchmark/vasp/results/tensile_triclinic_Si/README.md`).
- Corrected [extension stress in skew cells](src/tensile/README.md#native-transverse-relaxation)
  to match the loaded lattice rows. Added an optional joint iteration
  limit that leaves the fallback ionic budget intact. Preserved the
  starting periodic image for cache reuse at the solver transition.
- Fixed [MACE training with EMA](src/train/README.md) when e3nn caches a
  TorchScript spherical-harmonic function. The moving-average weights are
  independent of the optimizer state.

- Preserve the [initial ionic geometry](src/relax/README.md#initial-ionic-evaluation)
  during fixed-cell optimization to avoid redundant force evaluations from
  scaling roundoff. Ordered VASP relaxation journals retain their trial order.
- Updated [native tensile transverse relaxation](src/tensile/README.md#native-transverse-relaxation)
  to estimate coupled lateral stiffness from stress changes, reuse converged
  evaluations and relax the ions after the final lattice update.

- Use one input symmetry dataset for the 3D phonon path and primitive
  cell. This prevents a second symmetry search on the idealized geometry
  from changing the centering and doubling the phonon branch count.
- Use the trace of each degenerate subspace for tetrahedron atomic PDOS
  at band crossings. Rotating the eigenvectors within that subspace no
  longer changes the atomic spectrum. Frequencies and total DOS are unchanged.

- Enabled [VASP third-order elasticity](examples/nonlinear_Al_vasp/README.md).
  Tensile recovery respects completed stress-drop stops. Three-dimensional
  reports distinguish sampled peak strain from failure and suppress elastic
  slopes without enough small-strain samples.

- Enabled VASP for [elastic stiffness and loading curves](examples/soec_Al_vasp/README.md).
  Excluded process-specific VASP state from native checkpoint identities.
  Clamped axial slopes and endpoint maxima now have explicit labels in
  3D loading reports and plots.

- [Relaxation reports](src/relax/README.md) identify the
  active convergence criteria and mark inactive fixed-cell stress and
  cell-only atomic force residuals as unavailable. Numerical results
  and thresholds are unchanged.

- Protect [fracture outputs](src/fracture/README.md) before starting the
  calculation when replacement is disabled, including solute, relaxation
  and plot files. A collision no longer leaves partial results.
- Refine the [UBER fit](src/fracture/README.md) at fixed
  separation work when numerical differentiation leaves a small slope.
  The fitted strength and RMSE now use the same refined length.
- Resolve roundoff ties in [AutoNEB](src/neb/README.md) by path order.
  Keep translated [GSFE paths](src/gsfe/README.md) ordered during string
  refinement and retain distinct saddle points.
- Complete the converging pair-symmetry and translational sum-rule projection
  for [harmonic force constants](src/phonon/README.md). Apply the original
  residual tests to the corrected tensor.
- Read [Arrhenius inputs](src/md/README.md) from either a table or explicit
  temperature and diffusion arrays. Reject conflicting input sources.
- Preserve the original bytes of locked [active-learning](src/active_learning/README.md)
  validation and test sets when appending training examples.
- Report periodic contact images in [input diagnostics](src/io/README.md),
  reject truncated [POSCAR records](src/core/README.md) and expose the
  [dimer](src/dimer/README.md) transition-state structures to workflows.
- Reduce fit noise when comparing trimmed [EOS](src/eos/README.md) windows.
- Use the declared Fe–Cr and Ni–Cr pair energies in the fixed-lattice
  Monte Carlo demonstration for either ordering of the atoms. Production
  interatomic potentials and their parameter files are unchanged.

- Treat a null trajectory interval as omitted and preserve an explicit zero.
  Align log paths and empty phonon paths across relocated configurations.
- Check potential subclasses on registration or lazy loading. Warn on
  replacement and support explicitly registered no-argument plugins.
- Use the inverse ExtXYZ velocity conversion on import. Improve bounded
  BM3 fit precision with complex-step derivatives and a tighter gradient
  stopping criterion. Keep the original acceptance tolerances.
- Include saddle verification and diffusion fit scope in result receipts.
  Track per-property reference provenance and validate approval scope.
  Correct the training test fixture and CLI template regression checks.

- Applied the requested ZBL correction in workflows. Recheck old workflow
  results computed with ZBL radii. Refresh edited calculation inputs and
  share structure output ports. Block serial use of failed relaxations.
- Preserve nonperiodic POSCAR coordinates, validate flags and copy masks.
  Retain checkpoint geometry metadata and normalize training-frame velocities.
  `to_extxyz(energy=None)` preserves an existing label or leaves it absent.
  Replicated cells discard stale physical labels.
- Align trajectory properties by ID. The default continuation policy is
  now `None` for automatic endpoint checks. Explicit booleans retain the
  original drop or keep behavior. Stage batch writes before replacement.
- Defer opening relaxation outputs until execution. Respect automatic
  plotting preferences and protect derived plots. Record summary omissions
  and snapshot array values before receipt generation.
- Preserve Cartesian optimizer coordinates across fixed-cell NEB restarts.
  Existing fractional-only checkpoints remain readable.

- Fixed downhill endpoint matching across periodic boundaries. Fixed-cell
  paths with `use_mic=false` use unwrapped coordinates to distinguish
  equivalent sites in different cells.
- Separated rigid translations affected by roundoff at Γ from other modes
  in harmonic phonon and unfolding calculations.
- Stabilized fourth-order Birch–Murnaghan fits with a scaled polynomial
  and a bounded nonlinear fallback.

### Documentation

- Added [Dimer](src/dimer/README.md) and [Diffusion](src/diffusion/README.md)
  guides. The 15-item audit follow-up (local archive `benchmark/audit/acceptance.md`)
  and ledger (local archive `benchmark/audit/audit15.yIwjvo/resolution.tsv`) record ten
  scoped passes, four sampling or convergence limits and one pending
  reference review. The report records the GCMC integration budget overrun.

- Recorded the phases 2–5 audit (local archive `benchmark/audit/acceptance.md`) and
  original findings (local archive `benchmark/audit/findings.tsv`), separating installed
  tests, historical evidence, and scientific sampling limits.

- Recorded the Phase 1 architecture audit (external reference `docs/development/canvas-audit-phase-1.md`)
  and reproduction cases (local archive `benchmark/audit/phase-1/evidence.md`) for the
  pre-repair tree. The repair ledger (local archive `benchmark/audit/phase-1/repair-20261226/README.md`)
  maps all 21 findings to checks and limitations. See the Python patch (local archive `benchmark/audit/phase-1/repair-20261226/phase-1.patch`)
  and file hashes (local archive `benchmark/audit/phase-1/repair-20261226/files.tsv`).
  The installed wheel passed 80 focused checks. The separate legacy CLI
  checks and their original failures are reported in the ledger.

## [1.0.1] - 2026-12-17

### Changed

- Included six native machine-learning backends in the default installation
  alongside classical potentials. Added the `deepmd` and `all` installation
  extras and automatic dependency resolution in the installation script.
- Unified parameter registration and preflight checks across Python, CLI,
  INI, JSON and MCP, including CLI aliases and MD trajectory controls.
- Combined the five invocation guides into one
  [CANVAS skill](.agents/skills/canvas-for-user/SKILL.md).

## [1.0.0]

### Added

#### Interfaces and structures

- Added direct [CLI](src/cli/README.md) options, Python `run_task`, INI,
  JSON and MCP requests with schema validation and workflow support.
- Added built-in structure operations and file I/O in `canvas.geometry`.
  Existing `Structure` imports and serialized objects remain supported.
- Added `auto_plot=false` support for GSFE, QHA, TOEC and NEB.

#### Interatomic potentials and training

- Added CPU [Stillinger–Weber and Tersoff models](src/potentials/README.md)
  with analytical forces and stresses for LAMMPS metal-unit parameter files.
  These models do not provide heat currents.
- Added screened MEAM support for selected parameterizations, including
  second-neighbor interactions and diamond reference structures.
- Added native inference for MACE, NEP4, CHGNet, SevenNet, MatterSim and
  ORB v2 without requiring ASE. Added precision selection and batched
  evaluation of independent structures.
- Added MACE training from scratch, head-specific fine-tuning, committee
  predictions, checkpoint recovery and TorchScript export.
- Added NEP4 text model import and export, CPU training with Adam, AdamW
  or SNES, and inference on Metal and CUDA.
- Added checkpoint fine-tuning for additional models, including DeePMD,
  with dataset splits, early stopping and held-out error reports.

#### Model validation

- Added [potential validation](src/validation/README.md) for energy
  derivatives, symmetry, stress, energy drift and applicability limits.
- Added model comparisons for relaxed structures, equations of state,
  elastic constants, phonon spectra and projected densities of states.
- Added paired convergence scans with replica uncertainty and reuse of
  completed trials.

#### Lattice dynamics and thermal transport

- Added symmetry-reduced displacements for harmonic and cubic force
  constants, Fourier interpolation of cubic force constants and
  symmetry reduction of three-phonon triplets.
- Added [phonon](src/phonon/README.md) mode localization, polarization,
  angular momentum, Grüneisen parameters and one-phonon infrared, Raman,
  neutron and X-ray spectra.
- Added MD spectral comparisons with harmonic and TDEP modes. Unresolved
  peaks leave linewidths and lifetimes undefined.
- Added [thermal conductivity](src/anharmonic/README.md) tensors from
  relaxation-time and iterative Boltzmann transport calculations, with
  mode contributions, cumulative conductivity and boundary scattering.
- Added small-grid four-phonon calculations using external fourth-order
  force constants and Green–Kubo heat transport with uncertainty estimates.
- Added directional elastic moduli, sound velocities and finite-temperature
  elastic constants from stress fluctuations.

#### Free energies, phases and structure search

- Added [free-energy calculations](src/free_energy/README.md) using
  thermodynamic integration, FEP, BAR, MBAR, umbrella sampling,
  metadynamics and adaptive biasing forces. Added two-dimensional free
  energy surfaces, cycle closure checks and block bootstrap uncertainties.
- Added [phase equilibria](src/phase/README.md) from Gibbs energy convex
  hulls, phase fractions, decomposition products and phase boundaries.
  Added adaptive solid–liquid coexistence sampling and NPH simulations.
- Added genetic, particle-swarm and hybrid searches in Crystor, with
  geometric duplicate detection, SQLite restarts and stability screening.
- Added [battery analysis](examples/battery/README.md) for Li and Na
  insertion, voltage, capacity, expansion and vacancy transport.

#### Defects, interfaces and fracture

- Added [local structure analysis](src/local_structure/README.md) for
  coordination, common neighbors, strain, nonaffine displacements, site
  occupancy, clusters and grains. Optional OVITO analyses include template
  matching, Voronoi tessellation and dislocation extraction.
- Added neutral defect formation, binding and segregation energies,
  coherent interfaces, surface energies and layer separation.
- Added rigid and relaxed [mode-I fracture](src/fracture/README.md),
  traction–separation curves, adaptive loading and restart support.

### Changed

- Integrated tetrahedron DOS and projected weights over frequency bins
  in phonon and unfolding calculations while retaining the pointwise API.
- Accelerated EAM and MD neighbor searches using shared periodic neighbor
  lists. Added half-list evaluation for EAM and Finnis–Sinclair models.
- Batched force-constant transformations and three-phonon scattering.

### Fixed

- Preserved nonzero frequency spans at or below 1e-10 THz in tetrahedron
  integration for three-phonon scattering.
- Stopped stress-free force-constant calculations when preliminary
  relaxation fails.
- Preserved periodic boundary conditions when loading NEB endpoints
  from POSCAR files.
- Corrected SevenNet coupling tensor dtype and device handling.
- Fixed MD neighbor-list invalidation after changes to atom counts,
  radii or cutoffs and prevented reuse after a failed rebuild.
- Improved ExtXYZ coordinate precision for fracture restarts.
