# Adaptive kinetic Monte Carlo

Start with only a configuration near a local minimum and a force calculator.
Use the [three-atom example](../../examples/akmc_Ar/) for the first run.
It requires no model weights. Copy the directory to a fresh location, enter
the copy and run **one** of the following.

```sh
canvas task.in
canvas --run task.json
python run.py
```

Check `results/akmc_report.json` for `status`, `steps` and `time_s`. With the
distributed Ar input the three jumps take about 2.30825 ps in total. The
two basins have the same energy. In `results/akmc_events.dat`, the forward
and reverse activation energies are both about 0.120178 eV. See the
[four-well example](../../examples/akmc_Ar_four_well/), [FCC example](../../examples/akmc_FCC_vacancy/)
and [Al example](../../examples/akmc_Al_vacancy/).

## Choosing a calculation

Use `akmc` for off-lattice Dimer discovery on a time-independent conservative
potential at fixed composition, cell and temperature. The method assumes fast
equilibration within each basin relative to escape. Use `mc` with its KMC
mode for a predefined lattice process, or `diffusion` for a known network.
In particular, an incomplete search cannot establish a physical absolute
escape rate. No equilibrium or diffusion claim follows from the short examples.

To generate input, use `canvas --template akmc --format json`. Query
`canvas --describe akmc --json` for the installed settings. The public
Python engine accepts a Structure, a calculator and a flat dictionary.
The following code runs from another fresh copy of the same Ar case.

```python
import json
from pathlib import Path

from canvas import AKMCEngine, LennardJonesPotential, read_poscar

request = json.loads(Path("task.json").read_text())
params = {**request["akmc"], **request["execution"]}
model = LennardJonesPotential(epsilon=0.2, sigma=1.0, cutoff=3.0)
result = AKMCEngine(read_poscar("POSCAR"), model, params).run()
print(result.status, result.steps, result.total_time_s, "s")
print(result.barriers, "eV")
print(result.transport["status"])
```

The API returns an `AKMCResult`. The CLI, JSON, INI and authorized MCP
`execute_request` use the same Controller. In a workflow with node ID
`akmc`, request `@akmc.akmc_result` and `@akmc.final_structure`.
There is no validated structural output if the initial state is unstable.

## What the clock measures

1. Relax the initial state with the selected coordinates intersected with
   the input mask. Check stationarity and the internal Hessian. For every
   attempt start at the same stored minimum. Rotate the perturbation center
   among mobile sites. Record the seed, direction, iterations and failure.
2. Verify one negative mode at the saddle. Release both signs of that mode,
   validate both minima and require a labeled return. Recheck borderline
   connections at half the downhill step. Retain the actual unwrapped jump
   and its reverse. Site indices in `participants` and `center` are zero-based
   offsets into the report's `atom_ids`. Input atom selections are one-based.
3. Keep distinct saddles and periodic windings. Repeated discovery increases
   hits only. A reverse entry does not count as a search. Revisit a catalog
   only for the same run identity. If a new exit affects prior draws, check
   `revisions` and the affected step numbers before using the trajectory.
   The engine records history and does not retroactively change those draws.
4. After each center has been attempted, require at least `min_searches`
   validated hits, with the last `repeat_window` hits all known. This is an
   empirical stop rule. It gives no bound on undiscovered exit rates.
5. For each direction compute k = ν exp[−(E‡−E)/(k_B T)] in s⁻¹. Choose the
   event with probability k/Σk and wait −ln(U)/Σk seconds for independent
   uniform U. The `constant` prefactor uses `attempt_frequency` in Hz. In
   `vineyard` mode, ν is the product of stable initial frequencies divided by
   the product of stable saddle frequencies. All spectra use the same
   constrained space. A missing mode or unresolved rate stops sampling.

## Search coverage and connectivity

Existing inputs keep the empirical repeat window, unlimited barriers and
the original downhill checks. For a stricter run, add any of these keys to
the existing `[akmc]` section or its JSON equivalent. These numbers are
examples for a test potential. Choose the window for your own model.

```ini
max_barrier_ev = 10.0
search_confidence = 0.80
verify_connectivity = true
```

- `max_barrier_ev` is optional and positive. Compute both barriers in eV
  from the saddle and the two stored basin energies. If either exceeds
  the limit, exclude **both** directions. Equality is in range. Each
  excluded attempt still uses search budget and appears in the history
  as `outside_barrier_window`. It adds no rate, valid hit or repeat.
  This filters verified connections after the search. It cannot save
  saddle-search effort. A high barrier alone does not imply a small rate.
- `search_confidence` lies strictly between 0 and 1. It adds a threshold
  on the empirical score `repeat_score` and requires a verified repeat
  from every active center since the latest exit was added to this basin.
  The original `min_searches` and `repeat_window` still apply. For R
  verified rediscoveries since that addition the score is zero for R ≤ 1,
  otherwise 1 − 1/R. Adding a reverse exit also resets R. The score
  follows [EON's uncorrected old formula](https://github.com/henkelmangroup/eon/blob/db8bca9e1e579b24e17fc3a05561182165c92cf1/eon/akmcstate.py).
  The two engines can count different hits. A score of 0.8 requires five
  repeats and gives no guarantee of finding 80% of the rate.
- `verify_connectivity` defaults to false. When true, release both signs
  of the negative Hessian mode at `downhill_step` and half that offset in Å.
  Require an initial decrease in energy, stationary minima at both ends,
  the same return side, consistent unwrapped jump and saddle image within
  `position_tol`, and product energies within `energy_tol`. Check
  `branch_status` and the per-attempt `branches.json` on failure. Even
  a small force can occur at a higher-order saddle. Near a bifurcation,
  compare the actual release directions before interpreting two catalogs.

Read `search_statistics` for each state. `unconfirmed_reverse` lists exits
without a direct local hit. `balanced_repeats` is the smallest repeat count
over the N active centers. With j outgoing channels and m balanced repeats,
`unseen_hit_upper_95` bounds the mean chance that another verified, in-window
proposal from a uniformly chosen center would find a new exit. It assumes
independent, stationary proposals per center conditional on acceptance.
If these assumptions do not apply, treat the value as diagnostic only.

For center $i$, let $p_i$ be its conditional probability of discovering
a new channel and $\bar p$ the average across the $N$ centers. For $m$
verified trials per center, the probability of no discovery satisfies

$$
P_0 = \prod_{i=1}^N(1-p_i)^m \le (1-\bar p)^{Nm}.
$$

With $j$ outgoing channels, use the following error allocation and upper
limit for positive $j$ and $m$.

$$
\alpha_{jm} = \frac{0.05}{j(j+1)m(m+1)},\qquad
U_{95} = 1-\alpha_{jm}^{1/(Nm)}.
$$

Both sums telescope, controlling repeated looks within one basin. The
upper limit is 1 if either count is zero. This bounds the hit probability.
The fraction of missing physical rate and the number of unobserved
exits remain unknown. Inspect failed and excluded attempts separately.

Changing any of these controls requires a fresh calculation. Earlier
checkpoints can migrate only under compatible legacy settings with
matching code, inputs and journal integrity.

## Multi-direction descent

For an example with shallow periodic saddles, see the
[four-well LJ cage](../../examples/akmc_Ar_four_well/). Its task file
includes these settings in addition to its original force and search limits.

```ini
[akmc]
periodic_seeds = true
branch_angle_deg = 7.0
max_iters = 2400
```

Both options are opt-in. Leaving the angle unset keeps axial descent.
An angle strictly between 0 and 90 degrees enables two-offset connectivity
checks even when `verify_connectivity` was false. The example settings
are specific to this landscape.

- `periodic_seeds` defaults to false. Try one half-cell displacement per
  active atom and periodic lattice vector compatible with the Cartesian
  constraints. Remove permitted rigid translations. Refine each proposal
  by a step-limited Newton solve in the active subspace and check that
  the projected Hessian has exactly one negative eigenvalue. A midpoint
  in a flat region may fail the curvature test. These probes consume
  `max_searches` and can discover exits. They do not contribute random
  rediscoveries or evidence that all centers have been sampled. Leave
  enough budget for the subsequent random Dimer trials.
- With `branch_angle_deg`, start from the unit unstable mode $u$ and
  also test $d=u\cos\theta+t\sin\theta$ for each sampled unit transverse
  direction $t$ and both signs of the angle and its half. Use the
  projected return to the source to orient the transverse frame. If
  two transverse directions are available, use both diagonals of that
  frame. One, two and three or more internal degrees of freedom give
  1, 5 and 9 axes respectively. Release both signs along every axis at
  two offsets. The saddle frequencies still come from the unmodified
  Hessian. Full- and half-angle launches on the same side must confirm
  an off-axis recovery when the axial launch fails.

Inspect `directions.json` and the per-axis `branches.json` in the search
journal. `bifurcation` indicates different stable endpoints on one side
under the tested perturbations. `selected_direction` is the zero-based
index in `direction_checks`. The report lists `split_attempts` and
`recovered_attempts` separately. A split can involve a different source
basin. Several directions confirming one labeled hop count once. Conflicting
verified products for the same source and saddle give `branch_ambiguous`,
and a missing angular confirmation gives `angle_sensitive`. Neither adds a
rate. Conflicts with an existing channel stop sampling as `rate_invalid`.
These diagnostics cannot determine branching probabilities, recrossings
or absolute catalog completeness. Changing either option requires a new run.

## Inspect and resume

| Output or status | How to use it |
| --- | --- |
| `*_catalog.json` | Labeled states, directed channels, reverse IDs, images, hit histories and versions. Energies are total eV. |
| `*_events.dat` | Committed events in order with frozen rates, times in seconds and directional barriers. |
| `*_trajectory.extxyz` | Relaxed start and one unwrapped frame per jump with IDs and cumulative Cartesian offsets in Å. |
| `*_report.json` | Stop reason, model identity, attempts, failures, occupation times and transport diagnostics. Force counts cover recorded attempts. Speculative calls are separate. Work lost before an interruption may be absent. |
| `completed`, `time_limit` | Step target reached or final residence censored. A censored event remains pending for extension. |
| `no_verified_event`, `search_incomplete` | No verified exit or insufficient evidence. Increase `max_searches` without changing the search distribution. |
| `initial_invalid`, `rate_invalid`, `clock_unresolved` | Inspect the initial curvature, barrier, prefactors and time resolution. Use a fresh run after changing physical settings. |

Keep `checkpoint.json` and the adjacent `checkpoint.json.akmc/` together.
Use `canvas --run task.json --resume` from the same working directory.
Increase the step limit, time horizon or search budget as needed. The
journal references checksummed catalog and event records. Recovery follows
only the committed pointer. A pending jump survives extension without
another random draw. CPU workers perform independent searches in isolated
folders. The coordinator commits hits in attempt order and keeps the
clock stream separate from search seeds. Use one inference per Dimer call.
A restart may change `num_workers`, `cpu_threads` and `parallel_backend`
without invalidating the physical checkpoint. For two CPU search workers
set `num_workers = 2` in `[execution]` and keep `inference_batch = 1`.

`auto_plot` or `result.plot_all()` exports the available properties.
Use the standard plot configuration and `export_plot_data = true` to replay
archives with `--plot-only`. Tracer and collective second moments include the
actual residence intervals. Enable `single_vacancy` only for one conserved
vacancy, where minus the sum of atomic jumps is a useful proxy. A fitted
tensor is reported in m²/s only for an identifiable window. Inspect
`insufficient_sampling` and `finite_window_only` before interpreting it.

The initial EON cross-check (local archive `benchmark/akmc-validation/eon-r2/REPORT.md`)
matched the FCC exits with a 10 eV window. For a periodic four-well model,
both optimizers agreed on the endpoints given identical launches, but the
two independent searches populated different catalogs.
With the optional probes, the follow-up (local archive `benchmark/akmc-validation/eon-r3/REPORT.md`)
matched 16 directed channels and all four escape rates against independent
EON searches. Individual near-symmetric launches remain sensitive to
the force stopping test.

See acceptance evidence (local archive `benchmark/akmc-validation/AKMC_IMPLEMENTATION_REPORT.md`).

## Sensitivity to the search budget

Use `canvas.akmc.rates.observed_rate_coverage(reference_rates, discoveries)`
for a fixed basin and temperature. Give independently matched channel IDs
and reference rates in inverse seconds, then a map of random seeds to lists
of observed IDs. The diagnostic sums unique matched rates once and divides
by the reference total. Unknown IDs and missing reference IDs remain visible.
Match signed displacements, saddle, active space and potential first.
The fraction measures coverage of this reference table only. Rarely found
saddles can dominate the physical escape rate.

## Escape from a known transient basin

```python
from canvas.akmc.rates import basin_escape
out = basin_escape([[0, 4], [6, 0]], [[1, 0], [0, 2]], entry=0,
                   exit_jumps_a=[[1, 0, 0], [-1, 0, 0]])
print(out["exit_probability"], out["mean_s"], out["renewal_diffusion_a2_s"][0,0])
```

Rows are source states. The first table contains internal off-diagonal
rates in inverse seconds. The second contains exit channels. Each exit has
probability one half and the mean waiting time is 0.75 s. If each exit
lands in an equivalent translated copy of state zero, the longitudinal
diffusivity is 2/3 Å²/s. Other reset rules require retaining additional
states. Supply two independent uniforms to invert the survival probability
and then sample the exit conditional on that time. The helper operates on
a supplied table and does not discover or merge states in live AKMC runs.
