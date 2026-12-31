# Stochastic self-consistent harmonic approximation

Estimate effective harmonic force constants from a thermal ensemble.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/sscha_Al/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/sscha_Al/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/sscha_Al
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task sscha --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("sscha", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Self-consistent harmonic fitting — Update effective stiffness and optional centroid positions until convergence or the iteration limit.](figures/sscha.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Trial force constants] --> B[Draw thermal configurations]
    B --> C[Evaluate forces and fit effective constants]
    C --> D[Mix and check fixed point]
    C -.->|If enabled| F[Update centroids from mean forces]
    F --> D
    D -->|Continue| B
    D -->|Converged or iteration limit| E[Report final status and residual]
```

</details>

$$
\mathcal F[\rho]=\mathrm{Tr}(\rho H)+k_BT\mathrm{Tr}(\rho\ln\rho)
$$

This variational functional defines the physical target. Check the fitted effective IFCs in eV/Å² and mean forces in eV/Å. Effective frequencies alone do not establish free-energy curvature.

Repeat with independent seeds, larger ensembles and larger cells. Check the harmonic limit and translational invariance.

For a historical full-matrix spectrum, call
`SupercellCorrelationMatrix.full_spectrum_thz()` on the exact Hessian used
at diagonalization. The diagnostic returns all signed frequencies, including
the small numerical translation roots. Near zero, taking the square root
amplifies solver roundoff. Matching an old spectrum requires the same mass
order, pre-export Hessian and eigensolver. Sampling and thermal correlations
continue to use only the internal subspace. The diagnostic does not change
the sampled modes.

## Parallel ensembles

For CPU force evaluations, set `[execution] num_workers` above one.
Use `inference_batch` above one only for a compatible batch calculator.
The parent draws the ordered displacements, collects every force and
updates the trial matrix once per completed iteration. A restart restores
the saved random state before drawing more samples. Worker count and
force batch size can change across an iteration checkpoint.

## Resume an interrupted ensemble

Keep the trial IFC checkpoint and its sibling `<checkpoint>.sscha.npz` in
the run directory. Continue with `canvas --run task.json --resume` or the
corresponding INI command. The extra state records completed updates, the
sampling state and the current reference geometry. An interrupted update
restarts at the last committed boundary. The code verifies the geometry,
force model, options and stored arrays before reuse. A calculator without
a stable fingerprint cannot resume. Start a new run if the sample count
or force model changes.

Resume on the engine that wrote the state. Equal seeds do not define
identical Python and C++ normal draws. Compare spectra, translational
projectors and fitted force constants with a matched ensemble. For
independent ensembles, report the sampling uncertainty. The
[argon control](../../examples/calculation_modes/sscha_converged-ifc3/README.md)
and r6 index (local archive `benchmark/scenarios/r6/README.md`) give the terminal
replay and interruption checks separately.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `CANVAS` | Prefix prepended to generated SSCHA force constants, summary plots, and reports.  |
| `supercell_matrix` | list | `[3, 3, 3]` | Diagonal repetitions [Nx, Ny, Nz] or 3x3 expansion matrix for quantum ensemble supercells.  |
| `auto_relax` | bool | `False` | Automatically relax 0 K internal atomic coordinates prior to SSCHA trial initialization.  |
| `force_tol` | float | `0.0001` | Atomic force and centroid mean-force convergence tolerance in eV/Angstrom.  |
| `init_disp_delta` | float | `0.01` | Displacement step in Angstroms for 0 K trial harmonic Hamiltonian initialization.  |
| `seed` | int | `42` | Random seed for Gaussian quantum thermal displacement ensemble sampling.  |
| `temperature_k` | float | `300.0` | Target thermodynamic temperature in Kelvin for Bose-Einstein thermal/quantum variance.  |
| `num_samples` | int | `100` | Number of supercell displacement configurations sampled per self-consistent iteration.  |
| `max_iters` | int | `15` | Maximum allowed self-consistent SSCHA iterations.  |
| `mixing_alpha` | float | `0.4` | Damping parameter (0 < alpha <= 1) for updating effective FC2 between iterations.  |
| `freq_conv_tol` | float | `0.02` | Root-mean-square frequency shift convergence tolerance (THz) across all supercell modes.  |
| `cutoff_freq_thz` | float | `0.05` | Trial sampling frequency floor (THz) for zero or imaginary internal modes. Positive modes use their own frequencies.  |
| `relax_positions` | bool | `False` | Enable mean atomic position relaxation along free-energy gradient -grad_R F = <f>.  |
| `lr_positions` | float | `0.02` | Step size for internal coordinate updates. [Active only when relax_positions=True].  |
| `extract_fc3` | bool | `True` | Extract compact finite-temperature 3rd-order force constants from converged ensemble.  |
| `asr_iters` | int | `20` | Number of iterative projections for 3rd-order acoustic sum rule enforcement.  |
| `calculate_scattering` | bool | `False` | Solve 3-phonon Boltzmann Transport Equation (BTE) using renormalized FC2 and IFC3.  |
| `qpoint_mesh` | list | `[10, 10, 10]` | Monkhorst-Pack q-point mesh for BTE Brillouin-zone integration. [Active only when calculate_scattering=True].  |
| `smearing_width` | float | `0.1` | Gaussian smearing width in THz for 3-phonon delta energy conservation. [Active only when calculate_scattering=True].  |
| `output_report` | str | `None` | Destination path for formatted ASCII SSCHA diagnostic report (defaults to {prefix}_report.txt).  |
| `output_plot` | str | `None` | Base filename for per-property diagnostic figures. Defaults to `{prefix}_summary.pdf`. |
| `relax_cell` | bool | `False` | Allow variable-cell mean-structure relaxation.  |

Shared controls are listed by `canvas --task sscha --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/11_sscha.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

## Comparing independent seeds

Run the same task with distinct seeds and output directories. Pass the new
second-order NPZ files to the offline reader.

~~~python
from canvas.sscha import seed_intervals
report = seed_intervals(["s1/force_constants_2nd.npz", "s2/force_constants_2nd.npz"])
print(report["status"], report["intervals"])
~~~

The reader checks the checkpoint identity excluding the seed, together
with the actual trial IFC2 digest. Unverified models and repeated seeds are
rejected. Fewer than two runs or any unconverged trial prevents inference.
Each seed contributes its minimum signed auxiliary frequency in THz after
removing the three exact translations, and its final maximum absolute
component of the centroid mean force in eV/Å. The minimum may switch mode
identity. The two-sided 95% interval for each sample mean is
$\bar x \pm t_{0.975,n-1}s/\sqrt n$ using the sample standard deviation.
It assumes independent trials and an approximately normal sampling law.
Sparse or skewed runs, especially nonnegative maxima, need more seeds.
The interval measures seed variation and cannot establish thermodynamic
stability or quantify systematic model errors. See the
[interval checks](../tests/test_transport_intervals.py) and
harmonic limit (external reference `src/tests/test_sscha.py`).

## Directional free-energy curvature

For **centroid_curvature** supply independently constrained free energies
(eV/cell) in [seed,step,3] order for negative, zero and positive centroid
displacements. Use the same normalized Cartesian direction, ensemble
definition, temperature and optimization criteria at every point. Distinct
seeds must be independent, while samples within a triplet may be paired.
At least two increasing positive steps in Å and two seeds are needed.
The output gives signed curvature in eV/Å², seed-wise Student intervals,
and an extrapolation linear in squared step on the first two levels.
The auxiliary THz value is separate. One directional result cannot establish
a positive-definite free-energy Hessian.
Analytic double well (external reference `src/tests/test_centroid_topology.py`).


## Follow an internal stability loss

Use relaxed centroid free energies indexed by temperature, independent replica and
probe. Each replica follows the same temperature grid and orthonormal internal
coordinates in Å. The signed eigenvalues of the fitted free-energy Hessian are in
eV/Å². A bracketed zero of the lowest eigenvalue marks a local instability. A unique
crossing in each leave-one-out curve permits a jackknife standard error. One curve
cannot estimate sampling noise.

Run the [centroid_stability request](../../examples/analysis_controls/centroid_stability/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
