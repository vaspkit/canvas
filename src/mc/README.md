# Monte Carlo sampling

Sample occupations or anneal configurations using the requested move set.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/mc_CuAu/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/mc_CuAu/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/mc_CuAu
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task mc --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("mc", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Exchange Monte Carlo — Trial exchange, Energy change, MC state, Occupations](figures/mc.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Current occupations] --> B[Propose exchange]
    B --> C[Compute trial energy difference]
    C --> D{Accept under Metropolis rule?}
    D -->|Yes| E[Adopt trial occupations]
    D -->|No| F[Retain current state]
    E --> G[Sample according to schedule]
    F --> G
    G -->|More steps| A
    G -->|Done| H[Analyze occupations]
```

</details>

$$
A=\min[1,\exp(-\Delta E/k_BT)]
$$

This expression assumes symmetric proposals at fixed composition. In a semi-grand ensemble include chemical work. Read energies in eV and record the temperature schedule.

Compare independent seeds and block averages. An annealing trajectory is not an equilibrium ensemble.

For semi-grand sampling the chemical work enters
$\Delta\Psi=\Delta E-\sum_i\mu_i\Delta N_i$ in eV. The acceptance rule
includes the reverse-to-forward proposal ratio for asymmetric moves.
The final Warren–Cowley analysis excludes vacancy placeholders. A zero
entry may also indicate an empty shell or absent species. Check for an SRO
warning before interpreting a zero tensor returned after an analysis error.

![Semi-grand sampling — Propose the next move from the current state after either acceptance or rejection.](figures/mc_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Semi-grand updates change site occupations before the final short-range order analysis.
    A["Specify species, chemical potentials and temperature"] --> B["Propose transmutation or an enabled vacancy hop"]
    B --> C{"Valid move?"}
    C -->|No| D["Retain the current occupations"]
    C -->|Yes| E["Compute the energy change, chemical work and proposal ratio"]
    E --> F{"Accept the move?"}
    F -->|No| D
    F -->|Yes| G["Update occupations and energy"]
    D --> H{"More steps?"}
    G --> H
    H -->|Yes| B
    H -->|No| I["Report composition and exclude vacancies from pair counts"]
    I --> J{"Warren–Cowley analysis successful?"}
    J -->|Yes| K["Report the final shell statistics"]
    J -->|No| L["Warn and return a zero tensor"]
```

</details>

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `mc` | Prefix prepended to generated trajectories, movie files, plots, and reports.  |
| `cooling_schedule` | str | `exponential` | Temperature scheduling scheme: 'exponential' (geometric), 'linear', or 'isothermal'. exponential / linear / isothermal |
| `initial_temperature_k` | float | `1500.0` | Initial annealing temperature in Kelvin. [Active only when cooling_schedule in ('exponential', 'linear')].  |
| `temperature_k` | float | `300.0` | Target simulation temperature (final T for simulated annealing, constant T for isothermal MC and KMC).  |
| `total_steps` | int | `5000` | Total number of Monte Carlo trial swap iterations or KMC transition events to perform.  |
| `swap_mode` | str | `hybrid` | Site exchange trial strategy: 'random' (global), 'neighbor' (Kawasaki local), or 'hybrid'. random / neighbor / hybrid |
| `hybrid_ratio` | float | `0.2` | Probability fraction of non-local global swaps attempted. [Active only when swap_mode='hybrid'].  |
| `neighbor_cutoff` | float | `3.2` | Maximum radial cutoff distance (Angstroms) defining nearest-neighbor connectivity graph.  |
| `relax_substeps` | int | `0` | Ionic relaxation steps per accepted trial (0: Rigid-lattice MCMC, >0: Relaxed basin-hopping).  |
| `force_tol` | float | `0.05` | Atomic force tolerance (eV/Angstrom) for local coordinate micro-relaxation. [Active only when relax_substeps > 0].  |
| `sample_interval` | int | `10` | Cadence of thermodynamic state recording and trajectory streaming (steps).  |
| `sro_interval` | int | `100` | Cadence of Warren-Cowley Short-Range Order (WC-SRO) evaluations (steps).  |
| `shell_cutoff` | float | `None` | Pairwise distance cutoff (Angstroms) for 1st coordination shell (leave 'none' for auto).  |
| `sro_cutoffs` | list | `None` | Ascending sequence of radial cutoff radii (Angstroms) defining multi-shells [r1, r2, r3].  |
| `tempering_replicas` | int | `4` | Number of parallel temperature replicas for replica exchange simulations.  |
| `tempering_swap_interval` | int | `10` | Cadence of inter-replica configuration swap attempts (steps).  |
| `tempering_temperatures` | list | `None` | Explicit list of temperature setpoints (K) across the replica ladder (e.g., [300, 500, 800, 1200]).  |
| `population_size` | int | `24` | Total number of candidate crystal supercell configurations maintained in GA pool.  |
| `total_generations` | int | `50` | Total number of evolutionary generations for genetic algorithm search.  |
| `crossover_rate` | float | `0.8` | Probability rate of spatial cut-and-splice crossover per mating trial.  |
| `mutation_rate` | float | `0.15` | Probability rate of stochastic site-exchange mutation applied to offspring.  |
| `mutation_swaps` | int | `2` | Number of pairwise site exchanges performed during a mutation event.  |
| `elite_count` | int | `2` | Number of lowest-energy structures directly preserved into the next generation.  |
| `tournament_size` | int | `3` | Number of candidate individuals sampled in tournament selection.  |
| `chemical_potentials` | dict | `None` | Relative chemical potentials Delta mu (eV) per species for SGCMC (e.g., {'Ni': -0.15}).  |
| `enable_vacancy_hopping` | bool | `False` | Restrict trial moves strictly to vacancy nearest-neighbor exchanges.  |
| `vacancy_element` | str | `Vac` | Placeholder chemical element token representing an empty lattice vacancy site.  |
| `wl_energy_bounds` | list | `None` | Total potential energy bounds [E_min, E_max] (eV) for Wang-Landau sampling.  |
| `wl_bins` | int | `100` | Discretization bin count partitioning the Wang-Landau energy window.  |
| `wl_flatness` | float | `0.8` | Histogram flatness convergence ratio required before refining ln(f).  |
| `wl_f_final` | float | `1e-07` | Stopping threshold for modification factor ln(f) in Wang-Landau sampling.  |
| `kmc_mode` | str | `vacancy` | KMC migration mechanism: 'vacancy' (hops into vacant sites) or 'exchange' (direct pair swaps). vacancy / exchange |
| `attempt_frequency` | float | `10000000000000.0` | Harmonic transition state theory attempt frequency nu_0 in s^-1 (typical Debye scale: 1e12 to 1e13).  |
| `base_barrier` | float | `0.65` | Reference baseline migration barrier E_0 in eV for the Bell-Evans-Polanyi (BEP) principle.  |
| `bep_alpha` | float | `0.5` | Bell-Evans-Polanyi linear transfer coefficient alpha in [0.0, 1.0] scaling reaction heat Delta E.  |
| `max_time_s` | float | `None` | Upper physical simulation time threshold (seconds) terminating KMC trajectory.  |
| `random_seed` | int | `None` | Integer random seed for deterministic pseudo-random trajectory reproducibility.  |
| `print_interval` | int | `10` | Cadence of stdout terminal progress reporting (steps).  |
| `traj_interval` | int | `100` | Cadence of ExtXYZ structural movie snapshot dumping (steps).  |
| `mc_mode` | str | `sa` | Monte Carlo workflow; independent of the atomic swap_mode. sa / canonical / sgcmc / gcmc / wang_landau / pt / ga / kmc |

Shared controls are listed by `canvas --task mc --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/14_mc.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

## Open systems with variable guest count

Select `mc_mode = "gcmc"` at fixed positive temperature and volume.
[Six examples](../../examples/gcmc_Ar/README.md) use the ordinary MC registry.
The Python entry is `GCMCEngine(struct, potential, params).run(resume=False)`.
Use `GCMCResult.production` for rows after equilibration. Columns are attempt,
total energy in eV, then counts in the order given by `species`. The final
structure can be absent for a completely empty physical cell.

- Supply one map, either `activity_a3_inv` in Å⁻³ or `reservoir_mu_ev` in eV
  per atom. The latter uses z = exp(μ/kBT)/Λ³ with Λ = h/√(2πmkBT).
  Match the energy zero to the potential. Rigid guests require activities
  including the chosen internal partition function.
- The initial structure is the host except for one-based atomic
  `guest_indices`. The exchange volume is the absolute cell determinant
  times the product of the three fractional widths in `exchange_region`
  (xmin, xmax, ymin, ymax, zmin, zmax). Center bounds are half open.
  Partial PBC still samples a three-dimensional volume.
- Species are drawn uniformly. For insertion with K = `trial_count`, the
  probability ratio is zV/(N+1) times the delete/insert move weight ratio
  times the mean of exp(−ΔU/kBT) across K uniform proposals. Deletion uses
  the inverse with the removed configuration and K−1 fresh proposals.
  Null attempts and rejections remain in the observation clock.
- Use `rigid_guests` with symbols and Cartesian positions in Å. Orientations
  are uniform on SO(3). Molecular centers are mass weighted. The potential
  includes internal interactions. No flexible chain growth is performed.
- Atomic hybrid proposals refresh Maxwell velocities on free Cartesian
  components every `md_interval` attempts. `md_steps` Verlet steps of
  `md_timestep_fs` each are accepted using the Hamiltonian change.
  `mobile_host` enables unfrozen host motion. These paths sample equilibrium
  and do not define physical transport times.
- Common positive `activity_factors` shift atomic μ by kBT ln(f). Each
  point has its own burn-in and RNG stream. `scan_restart` carries the last
  geometry forward. The log-activity response is the row sum of the guest
  count covariance. Compare repeated factors via `return_minus_first`.
- The block length is the ceiling of five autocorrelation times in sampled
  steps. Fewer than eight blocks or no measurable spread yields
  `insufficient_sampling`. Review `*_summary.json`, `*_moves.dat`,
  `*_samples.dat`, `*_histogram.dat` and the variable-size ExtXYZ file.
  Each accepted molecule carries a parent ID and a zero-based site index.
  Workflow ports are `mc_result` and `final_structure`. A lowest-energy
  configuration across different particle numbers has no ranking role.

## Pressure-driven adsorption

Start with the [pressure example](../../examples/gcmc_Ar/pressure/task.in).
Use `pressures` in Pa, kPa, MPa, bar (default) or atm with either
`guest_species` for a pure gas or `feed_mole_fractions` for a mixture.
The latter must sum to one. Replace the activity or chemical potential
map when choosing pressure. Pressure inputs default to an ideal gas.
To prescribe nonideal fugacities set `reservoir_model = "fugacity"` and
provide positive `fugacity_coefficients` keyed by guest, one value or
a list matching the pressure grid. CANVAS consumes these coefficients.
It does not fit a gas equation of state. No CoolProp installation is needed.

For component i the fugacity is fᵢ = P yᵢ φᵢ. In pressure mode the classical
activity is fᵢ/(kBT) times exp(Eᵢ⁰/kBT) with SI volume converted to Å³.
Use `guest_reference_ev` for nonzero isolated guest energies such as
intramolecular interactions. With explicit activity or chemical potential
the input is already on the potential's energy scale. Reference energies
then affect only Widom and heat reporting.

For diatomic dissociation enable `dissociative_adsorption`, name X₂ and X
with `reservoir_species` and `guest_species`, and give `standard_mu_ev`
per molecule at 1 bar. μX = (μ°X₂ + kBT ln(fX₂/1 bar))/2. Never substitute
an uncorrected electronic energy for a thermal standard state in a material
prediction. [Pd–H example](../../examples/gcmc_PdH/README.md).

- `calculate_loading` reports absolute counts, mmol per gram of dry host
  and guest/host mass ratio where the host has nonzero mass. Mixture
  selectivity is (⟨Ni⟩/⟨Nj⟩)/(yi/yj). Zero denominator means undefined.
  The signed last-minus-first capacity uses the supplied grid order.
  Absolute loading includes any free gas in the sampled volume.
- Pressure and activity scans write an isotherm automatically. Explicit
  `calculate_isotherm` requires a grid. Each point has a numbered prefix.
  All properties use production samples including rejected attempts.
- `calculate_isosteric_heat` gives positive heat for exothermic uptake.
  For an ideal nonreactive reservoir the vector in eV is
  kBT + E⁰ − cov(N,N)⁻¹ cov(N,U), converted to kJ/mol. A singular or
  badly conditioned count covariance is flagged. This estimate is not
  valid for a dissociative reservoir or an unspecified real-gas enthalpy.
- `widom_trials` draws uniform positions and orientations on the initial
  snapshot per component. For an empty guest region the Henry coefficient
  in counts/Pa is V/(kBT) times the mean insertion Boltzmann weight.
  For initially occupied states report only the conditional excess chemical
  potential. A single flexible host configuration is not an ensemble average.
- `replica_exchange` uses `tempering_temperatures` and
  `tempering_swap_interval` at fixed activity or fixed atomic chemical
  potential. The lowest temperature is the production slot. Neighbor
  swaps alternate odd/even pairs. Check interface attempts, accepted swaps
  and round trips in the exchange JSON. All temperature streams are saved.
  The exchange kernel advances slots serially. Independent runs may use
  separate workers. Pressure scans and per-move tracing are excluded from
  this mode. Enable `trace_moves` on ordinary chains for detailed log ratios.

## Equilibrium extensions

See [small input decks](../../examples/mc_ensembles_Ar/README.md).
Use `run_mc_workflow(struct, potential, params)` with `mc_mode` set to
`vcsgc`, `npt` or `gibbs`. These return an `EnsembleResult`. Read the
`columns` field before indexing `samples`. All rows are post-equilibration
attempts at the requested stride, including rejected states. Gibbs boxes
retain their identity, and an empty box has no structure object.

For fixed schedules use `resume_calc=True` with a named `extension_id`
and positive `extend_steps`. Preserve the initial budget. Changing a
schedule requires a fresh run. The workflow journal is separate from
direct low-level solver calls. Auto convergence runs independently
seeded replicas. It returns the first replica with a separate convergence
record. Inspect that record before interpreting precision.

Set `num_workers = 2` and `parallel_backend = multiprocessing` in
`[execution]` to require two local workers for seeded replicas
of a fixed-state `auto_convergence` run (GCMC, VCSGC, NPT or Gibbs).
With `auto`, short built-in LJ VCSGC chains can run in the caller.
Each chain keeps its own checkpoint. Diagnostics consume an entire batch
in seed order before deciding whether to continue. Keep `inference_batch = 1`
for replica parallelism. Multiple-try GCMC may instead batch insertion
energies. Candidate evaluation in KMC finishes before the coordinator
chooses a hop and advances physical time. Individual Markov moves remain
sequential.

Python analysis entry points include `mc.order.ordering`, `mc.order.clusters`,
`mc.events.path_events`, `mc.events.event_graph`, `mc.windows.sample_windows`,
`mc.windows.combine_repeats`, `mc.adsorption_grid.site_map`,
`free_energy.mc.path_uncertainty`, `free_energy.mc.multistate` and
`phase.mc.tie_lines`, all under the `canvas` package. These helpers do not
add standalone CLI operations. Use the validation inventory (local archive `benchmark/mc-m1-m11/cases.tsv`)
for coverage and limitations.

### Pressure and replica analysis

The default NPT proposal changes the common scale. Independent log stretches
and reduced shear coordinates use a bounded flat strain measure. Specify
`cell_shape`, `strain_bound` and optionally `rigid_group_ids` (unwrapped input).
The Jacobian counts molecular centers. Use `record_boxes` for labelled Gibbs
archives. The pressure and test-particle analysis in `mc.coexistence` is
limited to one monatomic species. Check transfer counts and insertion overlap.

Use `mc.statistics.temperature_scan` for separately seeded equilibrium
replicas and `residence_blocks` to average pre-jump values in physical time.
Use `mc.events.diffusion_catalogue` to import explicit hop decks,
`phase.mc.phase_intervals` for whole-curve replica resampling and
`mc.adsorption.working_capacity` for paired loading differences.
`mc.growth.grow_chain` is a discrete conformer helper requiring explicit
fragment energy increments. It does not infer those energies from a force field.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Use `diagnostic("mc", vars(result))`. Inspect the energy half means,
effective sample count and temperature schedule before averaging. For a
reversible finite-state control, supply `equilibrium_probabilities` with a
row-stochastic `transition_matrix` or zero-diagonal `rates_per_second` in
`extra_metadata`. The residual is $\max|p_i T_{ij}-p_j T_{ji}|$. Use
`balance_limit` in probability or inverse seconds. An MC index has no
physical time unit. Provide independent replica and size comparisons
before drawing equilibrium conclusions.

## Chemical order and discrete chain exchange

`canvas.mc.order.chemical_order(actual, expected, bonds)` takes binary
occupations on ordered parent sites and zero-based undirected bonds.
Unmapped sites use `None`. Local counts remain available but global
order requires complete mapping and unchanged composition. Long-range
order is the difference in occupation of the first species across its own
and the other sublattice. Warren–Cowley order uses conditional neighbor
fractions. `size_statistics` compares scalar order samples across system
sizes with common bin edges, reporting probability masses and
$1-\langle m^4\rangle/(3\langle m^2\rangle^2)$.

`canvas.mc.growth.chain_exchange` uses full discrete branch support for
growth and retracing. The insertion ratio is activity times volume times
the Rosenbluth product divided by N+1. For deletion choose one of N
chains uniformly and supply its branches as `delete`. Evaluate both
proposals in the same environment excluding that chain. Use equal move
priors. A single rigid branch recovers the Boltzmann insertion factor.

**canvas.mc.growth.chain_ensemble** samples independent discrete chains.
Each input row lists a branch prefix and all available child energy
increments in eV. The root prefix is empty. Include every child at the
next depth until all paths terminate together. Use a positive thermal
energy in eV and dimensionless activity times volume. Set a step budget,
burn-in count and random seed. Inspect the returned particle counts,
energies and accepted moves in both directions. In this limit the
expected count is activity times volume times the internal partition
sum. See the rigid and flexible analytical limits (external reference `src/tests/test_kinetic_integrations.py`).
