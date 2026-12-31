# Crystor reliability fixes

The existing public classes, methods, parameter names/aliases, result object and
default 80-bin RDF array API are retained. Correctness checks are stricter:

- File-based quenching requires a real model file. An explicitly supplied model
  path is checked exactly; it is not replaced by a same-named model elsewhere.
- Failed/nonconverged quenches remain in the trial log but are excluded from
  polymorph ranking. Final energy, force and active stress residuals are checked.
- Geometric-only generation (`relax_atoms=False`) remains available. Its IDs
  are not thermodynamic ranks and missing energies are not replaced with zero.
- Native `Structure` subclasses inside Crystor preserve 0D/2D boundaries and the
  z-periodic 1D convention through native copy and optimization operations.
- Wyckoff expressions use a validated affine parser, including implicit `2x`.
  Rod groups 42--75 use the matching hexagonal transverse basis.
- Steric filtering includes exact closest lattice images and nonzero self images.
- Deduplication combines chemical pair RDFs with species-preserving geometry
  matching. Periodic single-atom structures, primitive/supercell representations,
  low-dimensional vacuum changes and rigid rotations are handled. Geometrically
  distinct enantiomers are not intentionally merged.
- Multi-species occupations backtrack across alternative bounded Wyckoff
  partitions. Randomized traversal reduces the old fixed first-50 search bias;
  it is not a uniform sampler or a guarantee of the global minimum.
- 3D negative pressure uses H=E+PV as positive pressure does. Low-dimensional
  nonzero hydrostatic pressure raises ValueError: an appropriate surface stress
  or axial-load thermodynamic potential has not been defined by this API.
- The legacy LJ potential gets a private Crystor adapter for selective PBC,
  periodic images and self interactions. Other modules' potential code is unchanged.

## Wyckoff sampling and composition compatibility

The 3D generator samples free Wyckoff parameters over the full fractional
unit interval. A special position's affine map supplies its fixed components.
The generator rejects degenerate orbits before applying physical contact limits.
An identical seed and input reproduce a run within this version. Older releases
may generate a different sequence.

The search filters group and formula-unit pairs for a joint Wyckoff
occupation before generating lattices. A fixed site can be used by only one
species. Each feasible pair keeps its relative weight proportional to
`Z**(-z_bias_power)`. For 3D space groups, `formula_units` counts the
conventional cell. For example, diamond in group 227 takes eight C atoms in
the conventional cell. The report separates infeasible pairs, candidate
generation rejections, and failed quenches. It also records geometry matching
calls and total deduplication time.

## Low-dimensional convergence and fixed-budget search

Rod groups sample a disk in Cartesian space and use the transverse cell
basis to recover the Wyckoff parameters. A one-parameter transverse site
samples the allowed line segment. The orbit and its nonzero periodic images
still undergo the minimum-distance checks.

For variable-cell quenches, set `in_plane_stress_tol` in N/m for slabs or
`axial_force_tol` in nN for wires. These optional settings use zero external
load and replace the GPa stopping tolerance for that calculation. The
surface residual is the largest absolute principal stress projected onto
the allowed in-plane strain space and multiplied by the effective height.
The wire residual is the absolute axial stress times the effective cross
section. Relax reports the physical residual alongside the legacy GPa
diagnostic. Omitted options retain the existing convergence criterion.

Set `stop_on_target_phases = false` in `task.in` or use a JSON boolean
in `task.json` to spend the full evaluation budget when generation permits.
`target_phases` still caps the output, and failed quenches spend one
evaluation each. The trial log includes the running best energy or enthalpy,
attempted and accepted counts by group and Z, and the termination reason.
A relaxed group appears in the corresponding log column only after its
symmetry has been verified.

## Optional local search and provisional rankings

AIRSS remains the default. To share the same evaluation budget with basin
hopping, set the following in the Crystor section:

```ini
search_strategy = airss_basin_hopping
basin_hopping_fraction = 0.5
basin_hopping_step = 0.15
basin_hopping_temperature = 1000.0
stop_on_target_phases = false
```

The hybrid uses an AIRSS structure until a converged state is available.
Each formula multiplicity has its own state. A local hop perturbs Cartesian
positions and checks physical contact distances and explicit confinement
before quenching. Invalid perturbations fall back to AIRSS. A converged
uphill hop may replace its parent using a Metropolis probability based on
the total enthalpy change. At zero search temperature only downhill and
equal hops replace the parent. The search temperature is an algorithm input.
The trial log names the origin and parent. The selected symmetry groups
govern AIRSS seeds, since the local perturbation can break their symmetry.

For broader initial coverage, set `group_sampling = stratified`.
Each round visits every occupied combination of Z and general-position
multiplicity band (1–4, 5–16, or above 16). Groups within each stratum are
sampled without replacement until its list is exhausted. The weight
`z_bias_power` applies to `group_sampling = random`.
Use `search_strategy = airss_staged_basin_hopping` to reserve the first
half of the evaluated budget for AIRSS. The second half uses the configured
hop probability with converged parent structures from the initial trials.
Use a fixed budget to ensure that the search reaches the second half.

For fixed-budget AIRSS set `num_workers = 2` in `[execution]` or use the
legacy `quench_workers = 2` in `[crystor]`. Non-unit counts must agree.
Use `stop_on_target_phases = false`, `relax_atoms = true` and random
or stratified sampling. Adaptive sampling depends on earlier outcomes
and requires one worker. Each worker uses
its own built-in MACE or Lennard-Jones potential, and the coordinator
writes candidates in trial order. Each MACE worker requires a model
instance in memory. In Python scripts, call the engine under the usual
`if __name__ == "__main__":` guard when using multiple workers.

The periodic matcher can rule out a pair when its exact distance
distributions violate the allowed strain and atomic displacement bounds.
The positive primitive-cell shortcut verifies every original atom and
reserves enough displacement tolerance for that verification. Common-cell
enumeration remains available for other cases.

If an individual mapping exhausts its budget, the remaining comparisons
continue. The summary labels the retained list provisional and the log
identifies the unresolved trial pairs. An additional
`*_ranked_candidates.extxyz` preserves every converged candidate in energy
or enthalpy order. The early phase quota is disabled for the rest of a run
once uncertainty is encountered. Standalone `same_structure` and
`PolymorphDeduplicator.deduplicate` retain their strict exception behavior.
The engine caches conclusive matches for exact geometry pairs across
clustering passes. At final ranking it retries up to four unresolved
comparisons involving output finalists, starting with the lowest rank
number. The default `mapping_retry_budget` gives each retry 4,000,000
mapping steps. Set it to zero to disable retries. The position and strain
tolerances stay the same, and remaining uncertain pairs stay provisional.

## DFT review of bulk candidates

Quenched 3D searches write `*_candidate_audit.json` in model rank order.
The audit flags periodic contacts shorter than 75% of the sum of known
covalent radii. With at least five representatives and completed
deduplication, it also flags volumes per atom outside 0.75–1.50 times
the median and energy or enthalpy scores below the median by more than
the larger of 0.25 eV/atom and four scaled median absolute deviations.
These heuristics can flag physical structures, including compressed phases.
Every candidate retains its original geometry and model ranking.

Set `review_candidates = 5` to export up to five 3D candidates for
fixed-geometry VASP single points. The first model-ranked candidate takes
the first slot. Flagged candidates then receive priority, with more flags
first and model rank breaking ties. When peer statistics are available,
they receive priority only in the low-score half of the cohort. Remaining
slots follow model rank. The manifest records review priority alongside
model rank, flags, trial identifiers, model energies, volumes and minimum
periodic distances. It specifies the
alphabetical POTCAR element order and hashes the input geometry and settings.
The default settings are PBE with 600 eV ENCUT and 0.20 inverse Angstrom
KSPACING. To include an external reference or change the DFT settings, use
`python -m canvas.crystor.review prepare --help`.

```sh
python -m canvas.crystor.review run REVIEW_DIRECTORY --vasp /path/to/vasp_std --potcar /path/to/POTCAR
python -m canvas.crystor.review collect REVIEW_DIRECTORY
```

Use `run --resume` after a failed job to reuse valid single points and
preserve failed attempts. Collection checks completion, input geometry,
effective INCAR and shared PBE POTCAR. It reports a separate DFT rank when
all candidates have valid results. Use DFT relaxation and convergence
checks when drawing conclusions about close phases or mechanical stability.

## Boundary and symmetry interpretation

ExtXYZ contains actual per-axis PBC. POSCAR has no standard nonperiodic boundary
field; the comment includes a hint, but the consumer must configure boundaries.
The shared `canvas.core.structure.read_extxyz` currently ignores PBC attributes;
that reader is outside this Crystor patch. If loading these low-dimensional files
through another module, explicitly restore boundaries or use a PBC-aware reader.
Do not infer a correct round trip from the lattice or number of vacuum axes.

Low-dimensional group labels describe the initial generated group; relaxed
point/rod/layer groups are not independently certified. Reports disclose this.
The initial database operations and every special orbit are checked against full
group action in regression tests. This does not replace an authoritative database
comparison or a dynamical stability calculation for a predicted phase.

## Verification

From the source directory, using the scientific Python environment:

```bash
python -B tests/test_crystor.py -v
```

Tests cover all 441 groups and 2773 sites, affine parsing, metric preservation,
special-orbit group action, known FCC Al/diamond generation, low-dimensional PBC,
closest images, chemical/isomer distinction, primitive/supercell equivalence,
multispecies backtracking, failed-quench exclusion, pressure and LJ consistency,
and an actual analytic-potential geometry optimization. They do not load MACE or
establish physical accuracy/global-search convergence for any trained model.


## Optional staged quenching

The existing API and default single-optimizer behavior are preserved. To opt in,
add these keys to the existing Crystor parameter dictionary (or RelaxEngine params):

```python
relax_method = "fire_lbfgs"  # default: "single"
fire_steps = 50                 # maximum FIRE updates per warm-up/recovery segment
fire_fmax = 0.5          # eV/Angstrom; stage switch, not final convergence
relax_restarts = 1                # number of additional recovery attempts
relax_steps = 300                 # shared total update budget, including recovery
```

For dictionary input, use the equivalent `{"relax_method": "fire_lbfgs", ...}`.
The budget is shared across the initial attempt and the reserved recovery attempts;
FIRE is capped by `fire_steps` and switches early once the atomic force falls below
`fire_fmax` AND active cell stress is below `10*stress_tol` (when relaxing the
cell). This is only a warm-up switch; final convergence still requires
`stress_tol`. Initial warm-up uses at most one fifth of the attempt allocation;
recovery uses at most 10 updates (5 after an energy-change termination), always
bounded by `fire_steps`. A recovery segment takes at least one FIRE update when
its budget permits. Stalling uses the
maximum force/stress residual divided by its final tolerance and also requires
negligible enthalpy progress before interrupting an attempt. Recovery starts at the
last accepted geometry, resets L-BFGS history and FIRE velocities, and reduces the
FIRE timestep and displacement cap. It never relaxes the final physical tolerances.
`sd_steps` and `optimizer_type` select the legacy single strategy and are not used
for staged dispatch; `precon_type` can still precondition the FIRE segments.

The iteration budget limits accepted updates, not the number of force evaluations;
line searches can make several calls per update. `RelaxResult` now includes defaulted
`termination_reason`, `potential_calls`, `stages`, and `final_stress_residual` fields.
Reports show stage boundaries and termination reasons. Crystor failures include
final residuals and the per-trial report path. Initial, intermediate, and final
potential exceptions propagate rather than creating a zero-energy/zero-force success.

Regression coverage uses analytic potentials and controlled failure/stall cases;
a targeted real-MACE speed comparison is recorded below; broad search success
rates have not yet been benchmarked. Install or
load this source version before using the new parameters: a separately installed
`site-packages/canvas` copy does not automatically receive source edits.


Legacy input names remain valid aliases: `quench_strategy` -> `relax_method`,
`max_iters` -> `relax_steps`, `switch_force_tol` -> `fire_fmax`, and
`max_restarts` -> `relax_restarts`. If both names are explicitly supplied, the new
canonical name takes precedence. The advanced stall controls retain their internal
defaults and normally need no user adjustment.


### Geometry-safe relaxation

The relaxation objective no longer limits volume to 0.4--3 times its initial
value. Such a bound incorrectly prevented oversized random cells from reaching
valid dense structures. Singular/ill-conditioned cells, handedness reversals,
and severe atomic or periodic self-image overlaps remain inadmissible.
`min_distance` (default 0.5 Angstrom) sets the geometry safety distance and can be
passed through Crystor to Relax. It is a numerical guard, not a universal bond
length or a physical stability criterion; choose it appropriately for the system.

L-BFGS and CG now use a geometry-aware Armijo backtracking implementation through
SciPy's custom-method interface. Invalid geometries shorten the trial step before
potential evaluation; no penalty with a fake zero derivative is returned. Native
FIRE/QuickMin/SD steps also backtrack to feasible geometry. Model errors still
propagate. Accepted-step budgets and existing method names remain compatible,
but numerical trajectories can change. The final force/stress test remains the
authority on convergence. Exact planar stationary candidates are not automatically
perturbed or certified dynamically stable by this repair.


A targeted real-model validation reoptimized the previously failed MoS2 trial 5
with `mace-mh-1.model`, head `omat_pbe`, CPU float64, and the same initial geometry.
It converged in 153 accepted updates to a 1H-type geometry: in-plane lattice
parameter 3.190666 Angstrom, final/initial volume ratio 0.35630249, force maximum
0.00534304 eV/Angstrom and active stress residual 0.0116231 GPa. This validates
crossing the removed volume wall in this case; it is not a full search benchmark
or a proof of dynamical stability. The original 30-trial search was not rerun.


### Relaxation evaluation reuse and scheduling

For a fixed deterministic potential during each run, a four-entry exact-key cache
reuses energy, force, and stress evaluations between objectives, accepted-step
callbacks, and the next iteration. Keys include calculator/compute identity,
elements, PBC, lattice and fractional-coordinate bytes; coordinates are never
rounded. Results are copied on return, failed evaluations are never cached, and
the cache is cleared at run entry and on optimization errors. Do not modify model
weights or calculator settings during an active relaxation.

L-BFGS step limiting uses maximum atomic Cartesian displacement and incremental
cell strain rather than the norm of all 3N coordinates. Recovery no longer halves
the L-BFGS displacement limit on every restart. Armijo search makes at most 20
trial evaluations per update before handing a failure to recovery. Geometry
backtracking, the total accepted-step budget, and final convergence criteria remain
in effect. Reported potential calls count actual compute invocations, not cache hits.


A sequential CPU float64 benchmark (2 Torch threads, `omat_pbe` head) used the same
frozen original MoS2 trial-5 geometry and unchanged 0.01 eV/Angstrom force and
0.1 GPa stress criteria. Before/after: 153/46 accepted updates, 350/96 actual model
calls, 36.54/20.29 seconds of relaxation wall time (model startup excluded). The
new result remains 1H-type, a=3.189768 Angstrom, force maximum 0.00042638 eV/Angstrom,
and stress residual 0.0101747 GPa. These are single-candidate measurements; elapsed
time depends on host load and does not establish a universal speedup.


### Deduplication of residual strained candidates

Absolute-distance RDF histograms can shift substantially when shells cross bin
boundaries, even for the same structure with small residual lattice strain.
`similarity_tol` therefore prioritizes likely comparisons but cannot veto a
verified geometric match. The energy/enthalpy window remains an independent
clustering condition. For periodic cells, the lattice matcher determines the
allowed strain without a separate 8% morphology cutoff.

Periodic matching allows at most 3% logarithmic homogeneous lattice strain and
0.05 Angstrom residual atomic displacement after alignment. Only periodic
components are strain-aligned; open directions keep physical Cartesian lengths,
so vacuum changes remain harmless without hiding slab-thickness differences.
This is tolerance-based candidate clustering, not an assertion of exact geometric
identity or a proof that all members occupy the same thermodynamic phase. Tiny
symmetry-breaking order parameters below these tolerances require separate study.

Recorded MoS2 regressions merge ranks 1--3 and 4--5 while keeping the planar rank 6
separate, including a test assigning identical energies to all geometries so that
different coordination cannot be separated by the energy filter alone. The
recorded 19-hit population reduces to three representatives with counts 8, 5, 6.


### Fingerprint and matching module

`fingerprint.py` owns RDF and element-pair descriptors, canonicalization, and
species-preserving geometry matching. `dedup.py` owns energy/morphology gates,
cluster membership, lowest-energy representatives, hit counts, and ranking.
`plotter.py` obtains descriptors directly from `fingerprint.py`. Periodic image
and distance primitives live with the matching implementation in `fingerprint.py`;
`geometry.py` retains PBC adapters and compatibility exports.

Call flow: `engine -> dedup -> fingerprint`. Existing descriptor imports from
`dedup` and geometry/matching imports from `geometry` remain compatibility
exports. The fingerprint module does not import the caller or adapter modules,
so initialization has no circular dependency.
The descriptor/matcher functions can be tested independently of a potential.
General integer-cell mapping has subsequently been added in this module; the
position and strain tolerance conventions remain unchanged.


`geometry.py` contains the native Structure boundary adapter and geometry exports.
`potential_adapter.py` contains Crystor's Lennard-Jones periodic-image adapter;
it does not duplicate the public potentials package. These filenames replace the
former private `_geometry.py` and `_potentials.py` names. Public engine APIs and
input parameters are unchanged; project imports use the new module names.


### General periodic cell mapping and atomic assignment

`same_structure(first, second, tolerance=0.05, strain_tolerance=0.03,
max_search=2000000)` now supports general integer periodic basis transformations,
non-diagonal supercells, and non-nested supercells with a common periodic cell.
It preserves the previous call arguments and adds only an optional search budget.

1. Validate finite geometry and composition, align periodic-axis slots, and apply
   LLL reduction to periodic basis rows while tracking exact integer transforms.
2. Enumerate lattice vectors inside reciprocal-coordinate bounds implied by the
   allowed singular strain, prune incompatible Gram products, and verify indices
   with exact integer determinants. There is no fixed [-1,1] coefficient cutoff.
3. Enumerate row Hermite normal forms for common finite-index sublattices. Use the
   native StructureBuilder for expansions and restore unwrapped open coordinates.
4. Use proper rotations and bounded periodic strain; open Cartesian distances
   remain unscaled. Rods use candidate azimuth alignments followed by angular
   interval pruning when necessary.
5. Find species-preserving bijections. Hungarian assignment is a fast path;
   ambiguous assignments and periodic images receive bounded explicit search.
   Global translation is checked with a minimum-enclosing-ball calculation, so
   feasibility uses maximum displacement rather than only total or mean distance.

Every supplied atom is verified. The matching decision does not rely on symmetry
idealization or primitive-cell averaging, which can hide a real small defect.
The retained `_canonical` helper is a compatibility utility, not the final match
criterion. Geometry-only matching does not encode magnetic order or other
non-geometric state variables.

Search is finite but can become combinatorial for large ambiguous cells.
`MappingSearchLimitError` reports budget exhaustion, excessive numerical range,
or an unresolved angular/translation boundary. Such cases are explicitly
unresolved and must not be caught and reinterpreted as inequivalent. This is not
an unlimited-resource mathematical uniqueness claim. Default position/strain
thresholds still define tolerance-based candidate equivalence; small genuine
order parameters below those thresholds require stricter settings.

The model-free mapping tests include large unimodular coefficients, randomized
basis changes and rotations, handed basis choices versus physical mirrors,
manual/non-diagonal/noisy supercells, nested and non-nested common cells,
relabelled periodic axes, rod azimuths, vacuum changes, and negative motifs.
Additional adversarial tests cover a minimum-sum assignment that violates the
maximum-displacement limit, uneven translation residuals, and tiny supercell
defects. Translation centering is cross-checked against an independent convex
optimization calculation; HNF counts are checked against known sublattice counts.

## Population search and composition screening

```ini
[crystor]
target_formula = Cu
additional_formulas = ["Ni","CuNi"]
search_strategy = airss_genetic
relax_atoms = true
quench_workers = 1
basin_hopping_fraction = 0.5
basin_hopping_step = 0.15
random_seed = 73
```

Use a single potential valid for all elements. AIRSS remains the default.
`airss_genetic` and `airss_pso` mix independent starts with serial,
quenched moves. Both reuse the probability and displacement cap (Å) shown
above. Each Z keeps at most eight particles. Match equal species by minimum
summed periodic distance in the parent cell. Genetic moves combine a random
half of matched sites with Gaussian mutations. PSO uses
$v'=0.7v+1.4r_1(p-x)+1.4r_2(g-x)$ with personal and population enthalpy
minima. Both remove collective translation, cap the largest displacement,
check confinement and collisions, and fall back to independent generation.
Cell variation comes from AIRSS and relaxation. The search cannot certify a
global minimum.

![Structure search — Exclude failed relaxations before structure matching and ranking.](figures/crystor.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Formula and seed] --> B[AIRSS or population proposal]
    B --> C[Geometry checks and quench]
    C --> D[Converged population and deduplication]
    D --> E[Independent ranking per formula]
    E --> F[3D phase table with pure references]
```

</details>

`CrystorEngine(...).run()` returns the primary result. With additional
formulas, `result.metadata["screening"]` and `*_screening.json` store
per-formula counts and seeds. Each additional formula gets its own
directory and seed offset. Only retained quenched bulk cells populate
`phases`. When elemental references are present the same pressure is
used for the provisional hull. Review missing and failed competitors.

### Search validation

Run `python examples/research/p1_search.py OUTPUT/search` from the project
root, then `python examples/research/p1_compare.py OUTPUT` and
`python examples/research/p1_retention.py OUTPUT`. Use a fresh directory
and the LAMMPS Python distribution with alloy tables, ASE and spglib.
The trial log identifies both genetic parents, PSO updates and basin hops.
See Al and Cu results (local archive `benchmark/p1_20261213/README.md`) for
symmetry priors, phase hits and every retained LAMMPS energy.

## Covalent search models

For serial relaxation, pass a [native SW or Tersoff calculator](../potentials/README.md)
or configure `potential_type` and `potential_file`. Use a table covering
all target species. Existing multi-worker restrictions still apply.

## Independent composition and seed searches

Start with [the Ar example](../../examples/screening_Ar/README.md). For an
Al-Cu EAM potential supporting both species, use these Crystor settings
with a compatible potential and full three-dimensional relaxation.

```ini
[crystor]
target_formula = "Al"
composition_elements = ["Al", "Cu"]
formula_atom_limit = 2
formula_units = "2"
search_seeds = [73, 74]
group_sampling = "adaptive"
max_trials = 4
stop_on_target_phases = false
relax_method = "fire_lbfgs"
relax_atoms = true
relax_cell = true
output_directory = "results"
resume_search = true
save_database = true
screen_tasks = ["soec", "phonon"]
```

The grid contains nonzero nonnegative integer count vectors with greatest
common divisor one and count sum at most the limit (default 4). The example
gives Al, Cu and AlCu. Use `additional_formulas` instead of a grid for a
manual list. Each formula and seed has its own trial budget. No trials
transfer between compositions. Check that Z and atom limits permit the
desired cells. The primary result remains available and
`result.metadata["screening"]` holds the combined report.

Adaptive sampling first covers untried feasible group/Z pairs. Subsequent
weights are proportional to (A+1)/[(N+2) sqrt(1+N)] for A accepted trials
in N attempts. The default sampling mode is unchanged. Optional controls:

- `skip_duplicates` skips identical wrapped inputs before relaxation.
  Relaxed structures still undergo geometry matching across seeds.
- `search_patience` (default 0, disabled) stops on repeated accepted
  basins after each feasible pair has an acceptance. Unresolved matches
  reset the count. Symmetry coverage measures repeatability across seeds,
  not the probability of finding the global minimum.
- `energy_window_ev_atom` filters the retained ranking relative to its
  lowest enthalpy per atom within one composition. The default -1 disables it.
- `resume_search` reuses complete matching runs with matching settings,
  potential and source identity. Interrupted relaxations are repeated.

![Search recovery — Recover or run each search and build a hull only with all pure references.](figures/crystor_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  A[Formula and seed] --> B{Matching finished run?}
  B -->|No| C[Generate and relax]
  C --> D[Rank and save]
  B -->|Yes| E[Merge equivalent candidates]
  D --> E
  E --> F[Bulk hull with elemental references]
  F --> G[Optional property checks]
  G --> H[Report and optional database]
```

</details>

See [property checks](../workflow/README.md) and [records](../database/README.md).

## MEAM campaign identity

Keep the parameter file, library and resolved element order fixed when
resuming a campaign. CANVAS checks both file digests. A library change
requires a new campaign. See [MEAM inputs](../potentials/README.md#meam-on-cpu).

## ML campaign inputs

Use a trusted local [ML checkpoint](../potentials/README.md#optional-ml-checkpoints)
for 3D periodic candidates. The campaign records the model type, file
digest and optional head. A model suitable for single-point evaluation
still requires independent validation for structure search.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Use `diagnostic("crystor", vars(result))`. Accounting checks precede
interpretation of ranks. Generated trials must equal accepted plus failed
trials. Duplicates are counted before the output cap and energy window.
Trial IDs link ranked structures to the recorded quench disposition.
Quenched rankings use ascending enthalpy per atom in eV/atom. Unresolved
mapping pairs keep the phase count provisional. A hit fraction does not
measure global search coverage.

### Comparing search costs

`result.statistics["all_trial_records"]` includes measured force requests
and rejection reasons, including failed quenches and final filtering.
Use `canvas.crystor.budget.rank_trials(records, diagnostics, force_budget=500)`
on chronological records. Supply a mapping from integer trial ID to
`{"stability": 1.2, "disagreement": 0.01}` with consistent definitions
and units across the campaign. Pareto fronts minimize enthalpy per atom
and disagreement and maximize stability. They cover all completed quenches
in the budget prefix, before final filtering. Unscored trials remain listed.
Costs count force-bearing calculator calls, including the final check.
Parallel speculative calls after the prefix and elapsed times are separate.

### Targeted follow-up

`canvas.crystor.budget.next_batch` proposes untested IDs from a fixed
candidate pool by Gaussian-process expected improvement. Supply finite
`features` and measured objective values by ID. Each candidate must have
`energy_ok`, `stable`, `phonon_ok`, and `target_supported` set explicitly
to true. The current acquisition uses a standardized isotropic kernel
and pointwise ranking. Evaluate proposed candidates independently
before adding observations to a new round.
