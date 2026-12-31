# Interatomic potential validation

Copy [the two-file Ar example](../../examples/validation/) into a fresh
directory. From that directory run `canvas --run task.in`. It needs the
CPU package and plotting dependencies, with no external potential file.
Open `out/validation_report.txt` or `out/validation_summary.json`. The two
energy traces cover the same 20 fs. A smaller integration step should
usually reduce the maximum energy excursion in this smooth example.

The same task accepts JSON, direct CLI, MCP and Python. For example, with
the installed package and the example POSCAR, run the following.

```python
from canvas import Structure
from canvas.potentials import get_potential
from canvas.validation import run_validation

result = run_validation(
    Structure.from_poscar("POSCAR"),
    get_potential("lj", cutoff=5.5),
    dict(check_stress=True, output_dir="checks"),
)
print(result["consistency"])
```

Use `canvas --task validation --system.input-structure POSCAR --potential.potential-type lj --potential.compute-device cpu --validation.check-stress true`
for the corresponding CLI controls. The JSON task block is `validation`.
MCP uses the same document with `execute_request`. Only load trusted models.

Compare direct forces and stress with the energy derivatives of the same model.

## Target and structural coverage checks

Use [the analytic dimer](../../examples/validation_Ar2/README.md) to run
the checks with the same settings across Python, CLI, INI, JSON and MCP.
The optional controls belong in the validation section.

```ini
[validation]
reliability_target = forces
reference_file = labels.extxyz
domain_reference = reference.extxyz
domain_holdout = holdout.extxyz
environment_cutoff = 4.0
environment_threshold = 0.2
```

Set `reliability_target` to `energy`, `forces`, `stress`, `md`, `neb`,
`phonon`, `soec`, `piezoelectric` or `dielectric`. The default `none`
keeps the original diagnostics. Missing required model declarations stop
evaluation before the probes. For a stress target enable `check_stress`.
MD additionally requires `check_nve` for a complete screen. The optional
screen uses `energy_tolerance` (eV/atom), `force_tol` (eV/Å) and
`stress_tolerance` (eV/Å³) as absolute limits. An available electrical
response still needs independent response validation.

Read `reliability_screen` in `validation_summary.json`. A failed
residual or reference limit yields `failed`. A local alert yields
`out_of_domain` if no check failed. The report retains both findings.
Incomplete checks give `insufficient_evidence`. Without reference labels,
a successful screen is `consistency_only`. The status
`passed_on_supplied_labels` applies only to the supplied labels and
checked identities. It does not establish a barrier or phonon accuracy.

The optional bank uses species-specific local radial and angular histograms
(16 bins, default cutoff 4 Å). For the nearest Euclidean histogram distance
$d$, the score is $d/\sqrt{1+d^2}$, or 1 for an unseen central species.
One atomic score at or above `environment_threshold` triggers a warning.
The holdout must be independently sourced and use ExtXYZ
`config_type=in_domain` or `config_type=out_of_domain`. The loader rejects
duplicate geometries in the same cell including reordering and periodic
wrapping. Keep structures from the same source trajectory on one side
of the split. The geometry test cannot infer provenance. Absent classes
have undefined error rates, recorded as JSON null.

With explicit committee members and reference labels, inspect
`committee_calibration` for frame-level counts of hits, misses and false
alarms. Force spread and error both use the largest atomic vector norm
statistic. The independent accuracy table retains component errors.
Matched `compare_files` property rows with the same source, condition,
coordinate, reference and tolerance can be reviewed through
`property_disagreement`. The member population standard deviation is
computed after each property evaluation. It measures model dispersion.
Numerical and sampling errors remain unknown unless assessed separately.

![Derivative consistency — Energy slopes, Direct outputs, Matched terms, Discrepancies, Diagnostics](figures/validation.svg)

Independent labels test prediction accuracy on matched structures.

![Independent reference labels — Predictions, Reference data, Aligned samples, Prediction errors, Validation report](figures/validation_labels.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Input structure and model] --> B[Check requested capabilities]
    B --> C[Energy derivatives and transformations]
    B --> D[Optional labeled ExtXYZ]
    B --> E[Two optional NVE trajectories]
    B --> F[Static volume scan, SOEC and Gamma modes]
    C --> G[JSON, report, tables and separate plots]
    D --> G
    E --> G
    F --> G
    B --> X[Direct forces and stress if available]
    X --> C
    Y[Energy differences for displaced or strained cells] --> C
```

</details>

## Precision and physical applicability

For a quick check, copy the Ar example above and append the following
lines inside its existing `[validation]` section. Run `canvas --run task.in`.
The example already enables stress. For a nonperiodic structure omit
`stress_steps` and disable `check_stress`.

```ini
check_precision = True
force_steps = [0.0005, 0.002]
stress_steps = [0.0001, 0.001]
```

Read `consistency.model_precisions` and `consistency.step_sensitivity` in
`out/validation_summary.json`. The text report contains the same values.
The precision list describes backend or parameter precision. Mixed
intermediate operations and training-label precision can differ.

![Derivative sensitivity — Derivative test, Largest error, Step scan, Error trend](figures/validation_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Inspect model and committee members] --> B[Warn for direct heads]
    B --> C[Run existing checks at input steps]
    C --> D{Additional steps enabled?}
    D -->|Yes| E[Recheck worst component at each distinct step]
    E --> F[Write original errors and sensitivity curves]
    D -->|No| G[Write original errors]
```

</details>

Use `displacement` in Å and `strain_step` as dimensionless strain for
the full check. Each optional list adds steps to that baseline. Duplicate
steps are evaluated once. A positive force step requires `check_forces`.
Stress steps must lie in (0, 1) and require `check_stress`. Omit both lists
when using `check_precision = False`.

For float32, including mixed committees containing float32, an empty list
automatically probes $4h,16h$ if $16h$ is at most 0.01 Å or 0.005 strain
respectively. Otherwise it probes $h/2,h/4$. Float64 and unknown precision
require explicit lists for extra evaluations. Each additional step costs
two energy calls per selected property. The original maxima are preserved.

For each enabled quantity the probe fixes the zero-based index with largest
baseline absolute error. The force index denotes atom and axis, and the
stress index denotes two axes. For the derivative $D(h)$ defined below,
`absolute_errors` gives $|D(h)-y|$ for the predicted component $y$.
`derivative_spread` gives $\max D-\min D$ over sampled steps.
`smallest_sampled_error_step` only identifies the closest sampled value
for this component. It never changes the input step. Rounding, truncation,
cutoff crossings and model inconsistency can all affect the curve.

For JSON and MCP pass the same keys in the validation object, with numeric
arrays and JSON booleans. For Python pass them in the existing parameter
dictionary. The direct CLI accepts `--validation.check-precision true`,
`--validation.force-steps '[0.0005,0.002]'` and
`--validation.stress-steps '[0.0001,0.001]'`. See the
CPU comparisons (local archive `benchmark/p0/README.md`).

## Controls and interpretation

- `check_forces` and `check_symmetry` default to true. Full central
  differences require 6N energy evaluations. Set `displacement` in Å
  (default 0.0001). Compare Cartesian force with
  $-[E(x+h)-E(x-h)]/(2h)$. Try several increments near a cutoff.
  Rigid translations, a proper rotation and a simultaneous reversal of
  species and positions test energy invariance and force covariance.
  The net force norm is reported in eV/Å.
- `check_stress` defaults to false. For periodic inputs with full-cell stress, deform the
  lattice and Cartesian positions together at fixed fractional coordinates.
  Compare tensile stress with $[E(+h)-E(-h)]/(2hV)$ for six strains,
  using half the engineering shear in each off-diagonal entry.
  `strain_step` defaults to 1e-5. Rotated stress should equal $R^T S R$
  in the row-vector convention. Stresses use eV/Å³.
  In 1D and 2D the normalization includes vacuum. The virial residual
  is $V\max_{ij}|\sigma_{ij}-\sigma^{FD}_{ij}|$ in eV. No intrinsic
  surface or line stress is inferred.
- Set `inference_batch = 2` in `[execution]` to stream two independent
  labeled ExtXYZ frames at a time. CLI uses `--execution.inference-batch 2`,
  JSON and MCP use `"execution": {"inference_batch": 2}`, and Python
  accepts `inference_batch` in the `run_validation` parameter dictionary.
  Batches stop at changes in requested force or stress labels.
- Add `reference_file` for ExtXYZ accuracy. With `check_accuracy` enabled
  (default), every frame needs at least one of total energy, Cartesian
  forces or stress/virial. The reference dataset is independent of the
  structure used for derivatives. Compare like energy zeros and units.
  For each residual vector $d$, report count, $\sqrt{\langle d^2\rangle}$,
  $\langle |d|\rangle$ and $\max |d|$. Energy errors use eV per atom and
  equal frame weights. Force errors pool Cartesian components. Stress
  uses six independent entries and $S=-W/V$ for virial input.
  `group_metrics` groups by config_type and `element_metrics` groups
  forces by species. Both default to true. Parity PDFs use at most the
  first 50,000 observations per property. Tables use all observations.
- `check_nve` defaults to false. Specify `temperature` in K, `time_step`
  in fs and `md_steps` (defaults 300, 1 and 100). Use at least two atoms.
  [Velocity Verlet](../md/README.md) uses identical initial velocities
  (seed 42) at dt and dt/2. Report the maximum absolute change of
  $(K+U)/N$ and the regression slope versus time in ps. Short trajectories
  diagnose integration errors only.
- `volume_scales` contains positive V/Vinput values. With at least five
  distinct ratios, the [SJ EOS](../eos/README.md) estimates an interior
  minimum and $B=VE''(V)$. The shape and fractional positions stay fixed.
  Optional `check_elastic` uses [SOEC](../soec/README.md) clamped-ion
  stress derivatives at ±0.05% and ±0.1%. Optional `check_phonon` uses
  [IFCs](../phonon/README.md) and returns signed input-cell Gamma modes in
  THz. `phonon_supercell` defaults to [1,1,1]. Check the initial forces,
  pressure, displacement and supercell convergence separately.
- `committee_files` adds checkpoints to the primary model. Optional
  `committee_types` lists their types, otherwise the primary type is
  used. Use single-file models with consistent species, heads, energy
  zeros and units. Python also accepts an explicit
  [EnsemblePotential](../potentials/README.md). Statistics use population
  deviations. Predictions use the mean. A small spread alone cannot
  establish accuracy.

Use a fresh output directory for each run. Set `auto_plot = False` in
the plot section to skip figures. A successful task produces diagnostics.
Choose physical acceptance tolerances appropriate to your application.
See reproduction and measured errors (local archive `benchmark/validation_general/README.md`).

## Optional FP32 versus FP64 diagnostics

In a fresh folder, copy examples/validation/POSCAR and save this as task.in.
Run `canvas --run task.in` from that folder.

~~~ini
[system]
task_type = validation
input_structure = POSCAR
[potential]
potential_type = lj
lj_cutoff = 5.5
[validation]
compare_precision = True
check_stress = True
check_symmetry = False
output_dir = out
~~~

Inspect `out/validation_summary.json` under `precision`, or the matching
TXT report. The separate precision.dat and precision.pdf show absolute
errors and ratios to budgets. Plotting respects auto_plot and the shared
format settings. Reuse the validation keys in JSON, MCP or the params
mapping of run_validation. CLI accepts `--validation.compare-precision true`.
For the supplied Ar pair expect about −0.00693413 eV per cell in FP64.

Comparison defaults to false. Setting it to true requests forces even
when check_forces is false, which skips only the full force derivative
check. The calculation needs two compatible model instances. It may
double weight memory. DeepMD and MPS cannot supply this pair. Use a
single precision validation there. For Python inputs use unmodified
built-in models with their original local files.

| Validation input | Default | Absolute budget |
|---|---:|---|
| energy_tolerance | 0.00001 | eV/atom for energy, its change and each EOS point |
| force_tol | 0.001 | eV/Å for force discrepancy and residual screening |
| stress_tolerance | 0.00001 | eV/Å³ for stress components |
| stiffness_tolerance | 0.5 | GPa for clamped stiffness and SJ bulk modulus |
| frequency_tolerance | 0.05 | THz for sorted signed Gamma frequencies |

All budgets must be finite and positive. Set them for your target
observable. These defaults are screening choices, not experimental
uncertainties. For the same input geometry, force disagreement is
$\max_i\|F_i^{32}-F_i^{64}\|_2$. The residual is the largest atomic
force norm over both runs. A small disagreement cannot establish a
converged geometry. The energy resolution probe compares
$[E(R+h e_j)-E(R)]/N$ at displacement h along the largest absolute
FP64 force component j. A flat FP32 response to a resolved FP64
increment blocks the FP32 recommendation.

Each derivative probe uses the largest baseline error component in
its own precision. Three adjacent steps in ascending order must have
both derivative range and maximum error within the budget. The suggested
step is the center of the eligible window with the smallest center
error. A missing window is unresolved. These local energy-derivative
steps do not determine an optimal force-constant or strain-fit step.
Use [paired observable scans](../convergence/README.md) for that.

FP32 is preferred only when the compared errors fit the budgets and
the enabled derivative tests pass at the baseline with stable probes.
Otherwise FP64 is considered using its derivative checks. Direct heads,
unresolved FP64 energy changes or EOS fits, and excessive forces in a
Gamma test withhold advice. A null result requires inspection. Neither
choice modifies the active calculator or the user's input.

Gamma screening compares sorted spectra without eigenvector matching.
Negative minima within tolerance remain visible. An excessive residual
calls for relaxation first. Persistent negative frequencies require
displacement and supercell checks before assigning a physical instability.
See the measured examples (local archive `benchmark/d24/README.md`).

## Optional material references (D25–D36)

For a minimal CPU comparison, copy the [distorted two-atom Si
cell](../../examples/manybody/POSCAR) and the LAMMPS potential files
`Si.sw` and `Si.tersoff` into a fresh directory. Save this as `task.in`.

```ini
[system]
task_type = validation
input_structure = POSCAR

[potential]
potential_type = sw
potential_file = Si.sw
tensor_dtype = float64

[validation]
property_file = refs.json
compare_files = ['Si.tersoff']
compare_types = ['tersoff']
check_forces = False
check_symmetry = False
output_dir = out
```

Save the following as `refs.json`. The energy references apply only to
the matching D12 (local archive `benchmark/d12/README.md`) cell and potential files.

```json
{
  "elements": ["Si"],
  "limits": {"coordination": [4, 4]},
  "cutoff_A": 2.8,
  "properties": [
    {"key": "energy_eV_atom", "model": "primary", "source": "LAMMPS D12 sw",
     "reference": -4.292094576853361, "tolerance": 1e-9},
    {"key": "energy_eV_atom", "model": "model_1", "source": "LAMMPS D12 tersoff",
     "reference": -4.597731419006661, "tolerance": 1e-9}
  ]
}
```

Run `canvas --run task.in`. Inspect `out/properties.dat` for two pass rows.
The TXT and JSON validation reports retain sources, conditions, raw values
and domain checks under `material`. With plotting enabled and at least one
available comparison, `properties.pdf` shows absolute error divided by
tolerance. An unavailable row never counts as a pass.

![Property references — Reference targets, Results, Matched cases, Property errors, Tables](figures/validation_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Shared task schema] --> B[Read optional references and limits]
    B --> C[Evaluate primary and independent models]
    C --> D[Collect requested EOS, stiffness and Gamma values]
    B --> E[Reduce archived energies or curves]
    D --> F[Compare each observable with its own reference]
    E --> F
    F --> G[TXT, JSON, DAT and optional PDF]
```

</details>

All three additions are optional. The same keys work under JSON
`validation`, MCP execute_request, direct CLI flags
`--validation.property-file`, `--validation.compare-files`,
`--validation.compare-types` and the Python `run_validation` parameter
dictionary. Supply JSON arrays for CLI lists and absolute paths or
paths relative to the current directory in Python. File-based decks
resolve relative paths from the deck directory. The existing
`reference_file` remains the labeled ExtXYZ dataset.

- `property_file` defaults to `none`. Each property requires a unit-bearing
  key, a source (DFT, experiment, LAMMPS or user provenance), a finite
  reference and a strictly positive absolute tolerance in the same unit.
  The test is $|x-x_{ref}|\leq\epsilon$. Specify a model for any
  energy-zero-dependent reference. Omitted model applies to every model.
- `compare_files` and `compare_types` default to empty lists. Match one
  single-file potential type to each path. Additional models are named
  `model_1`, `model_2`, etc. They share the input geometry and requested
  static checks. No averaging or ranking is performed. Run committee,
  precision, dataset and NVE diagnostics separately for additional models.
- Optional `limits` are inclusive [minimum, maximum] pairs. Volume per
  atom uses 3D periodic cells only. Coordination counts periodic neighbors
  within a positive pair cutoff in Å. Supply `temperature_K`, `pressure_GPa`
  and dimensionless `strain` in `state` for matching limits. Missing values
  give null. These checks describe the input and user-defined domain only.

### Direct values and screens

Input values include `energy_eV_atom`, `volume_A3_atom`, `a_A`, `b_A` and
`c_A`. Supply `isolated_eV` by model and element for positive binding
`cohesive_eV_atom`, $(\sum_i E_i^{atom}-E_{cell})/N$ at the input geometry.
At least five distinct volume ratios in `volume_scales` enable the existing
SJ fit. An interior minimum gives `bulk_modulus_GPa`, $B=V E''(V)$, and
the energy, volume and three lengths prefixed with `equilibrium_`.
Lengths scale as $(V_0/V)^{1/3}$ with fixed shape and fractional coordinates.

With `check_elastic`, use `C11_GPa` through `C66_GPa`. The smallest eigenvalue
of $(C+C^T)/2$ in engineering Voigt notation is `min_stiffness_GPa`.
Positive definiteness is a clamped-ion zero-load screen. With
`check_phonon`, use `gamma_min_THz`, `gamma_max_THz` or one-based sorted
`gamma_1_THz`, etc. Count signed frequencies below minus
`frequency_tolerance` (default 0.05 THz). Check residual forces, stress,
cell size and the full dispersion before drawing stability conclusions.

### Reusing expensive results

For the keys below, supply `model`, a nonempty `condition` describing the
system and protocol, and either `observed` or the indicated `inputs` object.
These comparisons never launch relaxation, defect, slab, QHA or MD runs.
Match reservoirs, area conventions, phase, temperature and pressure yourself.

| Key | Optional inputs and reduction |
| --- | --- |
| formation_eV | defect_eV − perfect_eV − Σ delta_atoms × mu_eV. Use element maps with positive counts for additions. |
| binding_eV | Σ isolated_eV − cluster_eV − (n−1) perfect_eV for n isolated defective cell energies. |
| surface_J_m2, interface_J_m2 | 16.02176634 × (system_eV − reference_eV) / total_area_A2. Sum equivalent areas. |
| adhesion_J_m2 | Reverse the excess sign with joined system and separated reference. |
| alpha_L_K_inv, alpha_V_K_inv | Three increasing temperature_K points and positive values of length or volume. Evaluate the three-point derivative divided by the central value. |
| diffusion_cm2_s | Supply time_ps, msd_A2 and dimension d for a selected linear interval. Fit the slope and multiply by 1e−4/(2d). |
| migration_eV, Cp_J_mol_atom_K, Cv_J_mol_atom_K, melting_K, density_g_cm3, rdf_peak_A, rdf_peak_height, liquid_coordination | Supply observed directly. |

Imported measurements retain their input provenance. A matching scalar
does not validate a trajectory or establish model transferability.
See the small CPU sample (local archive `benchmark/d36/README.md`).

## Comparing potentials (D37–D48)

Start with the [two-atom example](../../examples/validation/comparison/).
Copy its POSCAR, task.in and refs.json to an empty directory. Add the
LAMMPS Si.sw and Si.tersoff tables used by D12 (local archive `benchmark/d12`).
Run `canvas --run task.in` there. Inspect `out/eos_comparison.pdf`,
`out/performance.dat` and `out/validation_report.txt`. The two different
energy references verify implementation agreement only. An empty ranking
is expected. Use a common physical reference to compare accuracy.

For diamond Si, replace the example POSCAR with the **two-atom diamond
primitive cell**, remove the distorted-cell property_file and use the
following advanced settings. Provide the four named files locally.
Choose the actual head of your checkpoint.

```ini
[system]
task_type = validation
input_structure = POSCAR

[potential]
potential_type = sw
potential_file = Si.sw
tensor_dtype = float64
compute_device = cpu

[validation]
compare_files = ['Si.tersoff', 'Si.nep', 'mace-mh-1.model']
compare_types = ['tersoff', 'nep', 'mace']
compare_heads = ['none', 'none', 'omat_pbe']
properties = ['phonon', 'dos']
phonon_supercell = [4, 4, 4]
finite_disp = 0.01
dos_mesh = [8, 8, 8]
relax_each_model = False
check_forces = False
check_symmetry = False
output_dir = out
```

The same keys apply to Python `run_validation(cell, potential, params)`,
JSON and MCP validation objects and CLI options such as
`--validation.properties '["eos","performance"]'`. Python callers should
pass tensor_dtype in params as well as to the primary constructor if
they require a specific comparison precision. Lists are positional.
The primary potential keeps its own dataset_type. Extra single-file
models can select heads with compare_heads, or omit that list entirely.

| Optional setting | Default | Effect |
| --- | --- | --- |
| properties | [] | Select any of eos, elastic, phonon, dos and performance. |
| relax_each_model | False | Independently optimize each copy before its material checks. |
| compare_heads | [] | One entry per comparison file. Use none for no head. |
| finite_disp | 0.01 | Positive IFC displacement in Å. Distinct from the derivative check displacement. |
| dos_mesh | [8,8,8] | Three mesh dimensions of at least two each. |
| spectrum_file | none | Matching fractional q and signed frequencies in THz. Requires phonon. |

The comparison report is enabled by properties or relax_each_model.
Legacy Gamma-only checks and committee behavior remain available.
All new model calculations are opt-in. Precision probes, labeled
ExtXYZ accuracy, derivative checks and NVE checks concern the primary
model. The extra models share the requested material properties.

![Model comparison — Common input, Property tests, Matched cases, Model ranking](figures/validation_4.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[One common input] --> B[Fresh copy per potential]
    B --> C{Independent relaxation requested?}
    C -->|Yes| D[Relax and require convergence]
    C -->|No| E[Fixed geometry]
    D --> F[Selected EOS, SOEC and phonon calculations]
    E --> F
    A --> G[Optional warm single-point timing]
    F --> H[Check path and reference compatibility]
    G --> I[Summarize and recommend eligible models]
    H --> I
    I --> J[Machine-readable tables and independent plots]
```

</details>

### Geometry and physical conventions

- Fully periodic cells relax positions and lattice at zero pressure.
  Other cells relax positions only. The caller retains the input cell.
  Inspect relaxed.vasp in the output root and in each model_N directory.
  A 3D cell containing vacuum needs an appropriate boundary choice.
  Failed relaxation stops the comparison.
- EOS uses the existing SJ fit on seven volume ratios from 0.94 to
  1.06 unless volume_scales supplies at least five distinct ratios.
  Each visual curve subtracts its own sampled minimum. DAT retains
  absolute energies. A missing interior minimum gives no fitted modulus.
- SOEC uses the existing clamped-ion stress fit at strains up to 0.001.
  The universal index is $A_U=5G_V/G_R+K_V/K_R-6$ with Voigt and Reuss
  moduli. An undefined index is omitted. See [SOEC](../soec/README.md).
- Dispersion and DOS require three-dimensional periodicity and at
  least two repeats along each axis. Converge these values for research.
  One central-difference IFC calculation supplies both observables.
  The default dispersion uses a standardized primitive cell and 31 points
  per symmetry segment. A path break disconnects the lines. For independently
  relaxed cells the common horizontal coordinate follows the primary path
  at equivalent fractional points. DAT retains each cell's own distances.
  Incompatible paths fail. The signed count uses frequencies below
  minus frequency_tolerance. A path screen cannot certify the full zone.
- DOS uses the existing Gaussian integrator (0.035 THz width). Element
  projections sum atomic contributions and must recover the total.
  Inspect the stability flag before interpreting the positive spectrum.
  Joint DOS and dispersion use the same phonon cell. DOS alone uses the
  input or relaxed cell. See [phonons](../phonon/README.md).

### References and decisions

Use property_file for sourced scalar values following D25 above.
For experimental, DFT or LAMMPS spectra, supply a whitespace table
with fractional qx qy qz followed by all 3N frequencies in THz, one
point per row in path order. Use # for comments. Phonopy band.yaml is
also supported through PyYAML. Install the optional validation extra
for PyYAML and psutil. Supply the same reciprocal basis, atom count,
units and physical conditions. The reference path replaces automatic
standardization. YAML segment lengths mark path breaks. For a dense
reference at most about 100 points are displayed as open markers.
Statistics use every point. Dense errors use sorted frequencies at each q.
For partial spectra and optional mode tracking see D49–D60 below.

For errors $d_i=x_i-r_i$, the report gives mean absolute error,
$\sqrt{\mathrm{mean}(d_i^2)}$, maximum absolute error and
$100\,\mathrm{mean}(|d_i/r_i|)$ over nonzero references only.
Relative errors close to zero can be misleading. The score is the
root mean square of scalar errors divided by their absolute tolerances,
with one additional term for the complete spectrum RMSE divided by
frequency_tolerance. No absolute total-energy comparison contributes.
A shared target requires identical source, condition, reference value
and tolerance. Data provenance and scientific comparability remain the
user's responsibility. Different model-specific targets, missing values,
out-of-domain states or absent shared targets suppress ranking.

Lower scores are better. Recommendations require all scored tolerances
and requested stability screens to pass. Among eligible models the
smallest score wins unless performance is requested, in which case
the fastest eligible model wins. Wall time is the median of three
energy-and-force calls following one warm-up on the original geometry.
Throughput equals atom count divided by median seconds. Optional
process RSS in MiB is a snapshot including loaded libraries and models.
It does not isolate model memory or measure peak usage.

### Output files

The JSON material.series retains full curves, structures and screening
metadata. TXT summarizes results. DAT files include eos_comparison,
elastic_comparison, phonon_comparison, phonon_dos_comparison,
accuracy_comparison, potential_ranking and performance as applicable.
Header-only files indicate no applicable rows. With auto_plot enabled,
validation_summary.pdf and separate property plots use shared plot
settings, including PLOT.in and ~/.vaspkit. PDOS is separate by element.
See sampled evidence (local archive `benchmark/d48/README.md`).

## Extended model comparisons (D49–D60)

These additions are pending runtime and numerical verification. All
examples below describe inputs. They contain illustrative values only.
The validation schema supplies the same options to INI, direct CLI, JSON,
MCP and Python callers. Use native objects in JSON and Python and a
single-line JSON object for nested options in text inputs.

![Saved comparisons — Operation, Data source, Saved results, Figures, New comparison, Results](figures/validation_5.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Validation settings] --> B{Replot only?}
    B -->|Yes| C[Read saved comparison and render figures]
    B -->|No| D[Read references and convert units]
    D --> E[Prepare independent model and cell]
    E --> F[Reuse eligible stages or compute selected properties]
    F --> G[Match observations at physical coordinates]
    E --> H[Optional convergence scan]
    G --> I[Report evidence and rank comparable targets]
    H --> I
    I --> J[JSON, DAT, TXT and optional figures]
```

</details>

### D49–D50. Scalar references and units

`property_file` accepts JSON, YAML with PyYAML, CSV or whitespace DAT.
Structured files accept the existing object or a list of records. Tables
need a header. Quote fields containing spaces in DAT. For example,

```csv
key,reference,tolerance,unit,source,coordinate
bulk_modulus_GPa,980,25,kbar,illustration,
Cp_J_mol_atom_K,24.0,0.5,J/mol-atom/K,illustration,300
```

For conversion factor $s$, the comparison uses $sr$, $s\\tau$ and
$sx$ for the reference, positive absolute tolerance and supplied
observation. Omit the unit for canonical values. Nested input totals
and coordinates always use their native units. Scalar examples include
kbar to GPa, meV to eV, nm to Å and mJ/m² to J/m². For curves, supply
`coordinate` in the units below. A unique sample within an absolute
distance of $10^{-8}$ is required. Only a one-point series can omit
the coordinate. Missing or multiply matched points remain unavailable.

### D51–D52. Sparse spectra and branch tracking

```ini
[VALIDATION]
properties = ['phonon']
application = phonon
phonon_supercell = [3, 3, 3]
spectrum_file = peaks.csv
sparse_spectrum = true
frequency_unit = THz
track_branches = true
```

```csv
qx,qy,qz,frequency,branch,sigma,unit
0.0,0.0,0.0,510,TO,2,cm^-1
0.1,0.0,0.1,3.0,1,0.05,THz
0.1,0.0,0.1,14.8,,0.1,THz
```

Group consecutive records at identical fractional q. JSON and YAML
also accept a list or a `points` object containing that list. The last
three columns are optional. A row unit overrides `frequency_unit`.
Use THz, GHz, reciprocal centimetres or meV with $E=h\\nu$. Dense
numeric tables contain q followed by all $3N$ modes without a header.

Tracking maximizes the sum of squared overlaps
$|e_i(q)^\\dagger e_j(q')|^2$ of mass-weighted eigenvectors, averaging
over modes degenerate within $10^{-5}$ THz. It restarts at declared
segment boundaries. Supply a continuous sparse path. Within a degenerate
space individual vectors have no unique identity. Integer branch numbers
start at one in the current ordering. Text such as TA or TO is metadata
and cannot establish polarization.

At each q a one-to-one assignment minimizes total absolute frequency
error. An alternative excluding a match within
$\\max(\\sigma_i,\\mathrm{frequency\\_tolerance})$ of the best total marks
that match ambiguous. Sigma controls ambiguity and error bars. RMSE
uses unambiguous matches with equal weights. See `spectrum_matches.dat`
and the saved band overlaps in JSON.

### D53–D56. Native scenarios

Select only required tasks. The following are separate input fragments.

```ini
properties = ['defect']
task_options = {"defect":{"defect_type":"vacancy","supercell":[2,2,2]}}
```

```ini
properties = ['md']
task_options = {"md":{"total_steps":1000,"analysis_selection":"all","rdf_radius_A":4.0}}
```

| Task | Observable | Coordinate |
| --- | --- | --- |
| [defect](../defect/README.md) | formation_eV, binding_eV where available | one-based candidate |
| [surface](../surface/README.md) | surface_J_m2, surface_sum_J_m2 | one-based termination |
| [fracture](../fracture/README.md) | clean_cleavage_J_m2, solute_cleavage_J_m2 | opening in Å |
| [gsfe](../gsfe/README.md) | gsfe_mJ_m2 along explicit path_segments | cumulative slip in Å |
| [qha](../qha/README.md) | Cp_J_mol_atom_K, Cv_J_mol_atom_K, alpha_L_K_inv, alpha_V_K_inv, B_T_GPa | K |
| [md](../md/README.md) | msd_A2, vdos, rdf, diffusion_cm2_s | ps, THz, Å, single fit respectively |

Each task uses its own native settings and physical conventions. Supply
the same chemical reservoirs and confirm candidate and termination
identities across models before comparing indices. Select the defect
family per run. For QHA, molar heat capacities per cell are divided by
the number of atoms in the reference cell. MD requires explicit
`total_steps`. RDF uses the selected atoms on both sides when
`rdf_radius_A` is given. For the three-dimensional Einstein fit,
$D=10^{-4}(d\\mathrm{MSD}/dt)/6$ in cm²/s for Å² and ps. The single
diffusion point stores the fit $R^2$ as its abscissa. Inspect the time
window and trajectory length before interpreting diffusion.

### D57–D60. Scans, ranking, reuse and reporting

- Enable `check_convergence` with a `convergence_options` object containing
  `scan_task`, `scan_parameter`, `scan_values` and `observable`. See the
  [scan settings](../convergence/README.md). The scan applies to that
  observable only. Its recommendation does not change production inputs.
- Choose `application` from general, relax, crystor, eos, elastic,
  phonon or the six tasks above. This filters scoring targets without
  launching calculations. Crystor can use imported relative energies.
  A score is the RMS of tolerance-normalized errors, with the spectrum
  contributing one normalized RMSE. Ambiguous relevant spectra, unequal
  target sets or unresolved requested scans prevent automatic selection.
- `reuse_results = true` enables a per-stage cache in
  `.validation_cache` for individual supported native potentials. Keys
  include code, model, precision, structure and stage settings. Stored
  checksums guard against damaged entries. IFC reuse is independent of
  the DOS mesh. MD, timing, dataset, NVE, precision comparisons and
  convergence scans may still run. Reuse does not restore every raw
  auxiliary file. Use a fresh directory after environment changes.
- With `replot_only = true`, point `output_dir` at a saved
  `validation_summary.json` directory. Comparison figures go into
  `replot/` without entering the validation calculation. A front end
  may still require its usual structure and model settings.
- Inspect `reliability.dat`, the JSON reliability fields and optional
  `reliability.pdf` for reference status, ambiguity count, supplied
  domain limits, sampled stability, scan status and timing separately.
  Unchecked fields provide no evidence of suitability. Each scenario
  quantity has a separate comparison table and optional figure.

## Comparing saved model predictions

Use `canvas.validation.applicability.compare_model_evidence` or the read-only
MCP tool of the same name. Supply a reference dataset SHA-256, frame count
and ordered label arrays. Each candidate supplies a model SHA-256, the same
reference fingerprint, and the predicted components in the same order.
Use eV/atom for `energy_eV_atom`, eV/Å for `force_eV_A`, and eV/Å³ for
`stress_eV_A3`. Flatten forces in atom and Cartesian order. Use the six upper
triangular entries of the symmetric tensile-positive stress for each frame.
The dataset fingerprint records the declared provenance. Verify the ordered
reference and prediction sources before preparing the request.

The energy reference convention must match on both sides. If a model was
calibrated, record the training-only calibration and its provenance. A
missing prediction can carry a reason, such as unavailable stress or
unsupported elements. Per-quantity coverage and errors remain visible.
A submitted vector with a different length is rejected. To compare models
on a subset, create and fingerprint a separate matched dataset.

The report includes component MAE, RMSE, maximum absolute error and rankings
by quantity. Optional `limits` let the caller check eligible candidates
against explicit RMSE ceilings in those same units. Confirm model selection
separately. Load, warm-up and inference times retain their original scope
and are excluded from accuracy ranking. Low error on one held-out dataset
supports only that dataset and its recorded conditions.

The Si replay (local archive `benchmark/c21-c32/batch2/report.md`) compares five
checkpoints. Use native `validate_request` with `model_check="load"` to
inspect the checkpoint's effective head, element support and task
requirements before a new calculation.

## Reviewing saved evidence

Use `canvas.validation.evidence.reference_inventory` with two versioned
case manifests and the original quantity ledger. Consume the full iterator
to detect missing entries. Verification of a numerical contract leaves
reference qualification pending. `route_inventory` separates prior route
records from current discovery.

`canvas.validation.uncertainty.propagate` computes
$\sigma_y^2=g^T\Sigma g$ for a gradient and the covariance of estimators.
Include correlations and specify the output unit, sample count and source.
The two-sided normal interval defaults to 95%. Sensitivity and model spread
receive no confidence interval. An optional `uncertainty_inputs` mapping in
the offline result fields records the same estimate without an acceptance
gate. A missing covariance cannot justify independent errors.

## Independent reductions on the same observations

[cross_verify](dynamics.py) checks one registered observable. The original
15 reductions are listed below. See the [additional 175 rules](checks/README.md)
and the [mixed example](../../examples/analysis_controls/verify_campaign/extended.json).
The evidence type distinguishes same-input reductions from consistency
checks on solver intermediates, discrete invariants and metadata contracts.
Discrete invariants and contracts always require exact equality.
The output reports the quantity, units, arrays, worst index and errors.
The test is |actual-reference| ≤ atol + rtol |reference|. Relative errors
exclude values with |reference| ≤ atol. A missing reference raises an error.
[Example](../../examples/analysis_controls/cross_verify/README.md)

### Check a batch

Start with the [three-tool example](../../examples/analysis_controls/verify_campaign/README.md).
Run `canvas --run task.json --result-file receipt.json` in that directory.
Read `data.result.passed` and `data.result.counts`. In Python, use
`analyze("verify_campaign", payload)["result"]`. The same registration
handles INI, JSON, direct CLI, MCP and workflow transforms.

Each entry in `tolerances` names a tool and supplies finite, nonnegative
`atol` in the indicated unit and dimensionless `rtol`. For element $i$ the
test is $|x_i-r_i| \le a + b |r_i|$ where $a$ and $b$ are the two bounds.
The maximum relative error excludes $|r_i| \le a$. The error's
`worst_index` is zero-based and locates the maximum absolute error. A
scalar has an empty index. Shapes must agree exactly. The table below lists
the original reductions.

| Tool | Compared observable and units | Independent reduction |
| --- | --- | --- |
| shear_response | Signed viscosity, Pa s | Linear regression of each velocity profile |
| cooperative_hops | Collective displacement, Å² | Sum of all displacement pair products per atom |
| interface_windows | Jump, K | Separate regression intercepts at the interface |
| activation_volume | Slope in Å³ | Centered pressure regression with the CANVAS eV/GPa conversion |
| basin_escape | Exit probabilities | Expected visits of the embedded jump chain |
| compute_arrhenius_analysis | Activation energies, eV | Centered weighted regression, sorted phase labels |
| switching_work | Forward and sign-reversed reverse Jarzynski estimates, eV | Shifted exponential averages |
| bending_rigidity | Rigidity, eV | Least squares over both signs of curvature |
| internal_relaxation | Reconstructed stiffness, N/m or GPa | Direct internal-coordinate elimination, requiring force constants and coupling |
| layer_modes | Dimensionless modal weights | Rigid-motion projectors averaged over each degenerate group |
| thermoelastic_tensor | Isothermal stiffness, GPa | Pivoted QR fit in engineering Voigt coordinates |
| centroid_curvature | Each seed and step, eV/Å² | Adjacent free-energy slopes |
| conductivity_decomposition | Frequency-bin tensors, W/(m K) | Per-mode insertion, exact ties in upper bin |
| born_path_contributions | Integrated polarization change, C/m² | Site-wise midpoint quadrature along the fixed-cell path |
| debye_cluster | Finite-cluster intensity, fm² | Pair distances and spherical Bessel functions |

The [reference formulas](reductions.py) use the same observations, masses,
normalizations and physical constants. A match for one column says nothing
about an untested output such as a bootstrap interval, or about sampling,
physical stability or the accuracy of the potential.

Choose one of these modes alongside `tolerances`.

- `requests` follows [run_campaign](../workflow/README.md#budgeted-analysis-batches).
  Optional `budget` counts new attempts. For continuation include the
  saved `archive` alongside the original requests. Unsupported analyses
  and rows without limits consume no attempts. Only an exact cache identity
  can replace a calculation.
- `campaign` takes the complete result of `run_campaign` without a budget.
  It preserves job order, duplicates and non-completed jobs.
- `archive` alone checks saved records in sorted key order, regardless of
  source version. This only assesses the saved records. Both replay modes
  validate digests before comparison and run zero producer jobs.

The `checks` array separates execution from comparison. Only `passed`
counts toward success. Review `outside_tolerance`, `comparison_error`,
`missing_tolerance`, `unsupported`, `invalid`, `failed`, `planned` and
`deferred` individually. A failed integrity check rejects the archive.
The returned Markdown cites the actual and reference arrays in that same
result. Save the JSON alongside the report for reproducibility.

## MACE deployment and verification

Use only trusted checkpoints. From the checkout root in an environment
with the MACE dependencies installed, select a new output directory.
For example, inspect the shipped probe geometry with local weights.

```sh
work=$(mktemp -d)
for action in inspect benchmark export verify
do
  canvas --model "$action" \
    --input-structure examples/field_BaTiO3_fixed/initial.POSCAR \
    --potential-type mace --potential-file models/mace-mh-1.model \
    --dataset-type omat_pbe --validation.output-dir "$work" || break
done
```

The alias dispatches to the usual validation task. In a task file use
`[validation]` with `model_action = export` and `output_dir = deploy`.
The default `none` keeps the original validation suite. In Python use
`run_validation(cell, potential, {"model_action": "export", "output_dir": "deploy"})`.
Read `model_<action>.json`. The same directory is needed for `verify`.

| Action | Evidence and limits |
|---|---|
| `inspect` | File and tensor identities, ordered species and heads, backend, precision, native quantities and requested conditions |
| `benchmark` | First timed call after loading, individual warm samples (`model_repeats` defaults to 3), throughput, directed edges and process peak RSS when available. Entries accumulate in `benchmarks/`. |
| `export` | Compile a copy to TorchScript and independently reload it. Publish `model.pt` only if the deployment checks pass. Existing archives are protected. |
| `assess` | Check physical consistency and task-specific reference limits. See [model reliability assessment](#model-reliability-assessment-and-dataset-versions). |
| `verify` | Read the existing archive in a new interpreter. Inspect the referenced subdirectory for source, probe, worker, NPZ values and checks. |
| `register` | Identify a trusted checkpoint and head in the [local catalogue](#model-registry-and-recommendation). |
| `report` | Compare matched timings, errors and process memory without new inference. |
| `recommend` | Apply explicit accuracy limits and select among eligible measured models. |
| `compare` | Pair `compare_files` with `compare_types` of the same model family. Optionally specify `compare_heads`. The differences are measurements on the same cell. |

For export and verification require equal parameter and buffer hashes,
ordered heads, species, selected head, cutoff, units, device, precision
and runtime identities. Each component must satisfy
$|y-x|\le a+r|x|$ for reference $x$. Both `model_atol` (native units)
and `model_rtol` default to $10^{-8}$. Probe energy, forces and periodic
stress. MACE-Field also evaluates the available electric response at the
same field. A pass covers the supplied probe geometry and model head.

Use `model_conditions = {"temperature_k": 300, "pressure_gpa": 0}`
with a labeled ExtXYZ `reference_file`. The scope summary reads matching
metadata keys and, for MACE-Field, `field_norm_v_a`. Inspect counts,
missing species and the states `outside`, `in_range` and `unverified`.
These are marginal ranges. Joint coverage and actual label errors need
separate checks. Supply `domain_reference` for a local geometry comparison.
For empirical false negatives and propagated spreads see the
[holdout tools](../analysis_tools/README.md#thermal-and-model-diagnostics).

## Online risk monitoring

Use the same keys in `[md]`, `[relax]` or `[neb]`. For example, in a run
with a suitable ExtXYZ reference set:

```ini
risk_action = warn
risk_reference = training.extxyz
risk_cutoff_a = 4.0
risk_distance = 0.2
risk_interval = 1
```

`off` is the default. When enabled supply a reference, an accepted committee
manifest (`risk_committee`), or both. Local distance is dimensionless.
The largest reported site force spread triggers at or above
`risk_force_ev_a` (default 0.2 eV/Å). The interval selects step numbers.
Relaxation may evaluate several trial geometries at one step. Fixed-cell
NEB and SSNEB check the evaluated band before updating images. A warning retains the original
forces. `pause` raises `RiskPause` after recording the event.

Inspect `<prefix>_risk/*.json` for the exact trigger geometry, fractional
site order, identifiers (fallback zero-based), cell, PBC, masses,
constraints, evaluator identity, policy and diagnostics. This archive
does not contain optimizer history. For [relaxation](../relax/README.md#optional-risk-monitoring)
and [bands](../neb/README.md#optional-risk-monitoring), inspect the event
then switch `risk_action` to `warn` and resume from `checkpoint.json`.
The threshold and reference fingerprints must still match. Do not continue under a different model with an old checkpoint.

## Automatic property uncertainty

Use two or more independent models for the same physical target. In an
empty directory with the installed CPU package, this example needs no
model files. It evaluates each Lennard-Jones (LJ) member on the same FCC
geometry. The example tests scaling and does not predict argon properties.

```python
import numpy as np
from canvas import Structure
from canvas.potentials import LennardJonesPotential
from canvas.potentials.ensemble import EnsemblePotential
from canvas.validation import run_validation

a = (2 ** (1 / 6) / np.sqrt(2)) * (1 - np.eye(3))
cell = Structure(a, ["Ar"], [[0, 0, 0]])
models = EnsemblePotential([
    LennardJonesPotential(epsilon=e, sigma=1.0, cutoff=1.43)
    for e in (0.1, 0.121)
])
options = dict(
    output_dir="property_check",
    propagation=dict(
        phonon={"qpoints": [[0, 0, 0], [0.25, 0.25, 0]]},
        elastic={},
    ),
    finite_disp=1e-5, phonon_supercell=[3, 3, 3], strain_step=1e-4,
)
report = run_validation(cell, models, options)["propagation"]
print(report["phonon"]["model_std"][1])  # THz, second q point
print(report["elastic"]["model_std"][0][0])  # GPa, C11
```

For the first transverse mode expect about 0.418 THz of spread. For
C11 expect about 121.1 GPa. In this example one member has a 21% larger
pair energy scale. Frequencies scale with its square root.

For file-based committees, supply the first model in the normal potential
section, then specify the remaining checkpoints in `committee_files`.
Here is a validation section for two MACE checkpoints. Choose any subset
of properties. The barrier and thermal inputs must have the same cell,
PBC and species order as the task structure. Use distinct tasks if these
quantities belong to different cells.

```ini
[validation]
committee_files = ["second.model"]
committee_types = ["mace"]
output_dir = property_check
phonon_supercell = [3, 3, 3]
finite_disp = 0.01
strain_step = 0.001
propagation = {"phonon":{"qpoints":[[0,0,0],[0.25,0.25,0]]},"elastic":{},"barrier":{"path":"images.extxyz"},"thermal":{"trajectory":"nve.extxyz","interval_fs":2.0,"max_lag":4}}
```

Run `canvas --run task.in`. For JSON and MCP, put the same object under
`validation.propagation`. For direct CLI, supply for example
`--validation.propagation '{"barrier":{"path":"images.extxyz"}}'`.
An empty object preserves ordinary validation. A nonempty selection runs
only the property calculation. Run diagnostic suites separately.
Set `reuse_results = true` to cache native member stages by content.
No optimizer, MD production or convergence scan is launched.

Read `validation_report.txt` for the largest component spreads and
`validation_summary.json` for the complete `propagation` object.
For member values x of shape (M, ...), the result preserves the trailing
axes and reports mean, minimum, maximum and population standard deviation
sqrt(sum((x - mean)^2)/M). Member zero is the primary potential.
The deviation describes model disagreement. It cannot detect a common
bias or establish a calibrated confidence interval. Separate measurements
can be passed as `errors` inside each property, for example
`"errors":{"numerical_error":[0.001,0.002]}` for forward and reverse
barriers in eV. The arrays `numerical_error`, `sampling_se` and signed
`size_shift` must match the mean shape and units. Missing estimates are
null. No error sources are added in quadrature.

| Property | Meaning and checks |
| --- | --- |
| phonon | Signed ordinary frequencies in THz, shape (Q, 3N). Default Γ. Use fractional reciprocal q points and a displacement supercell adequate for the interactions. Repeat finite-q axes and leave open axes at one. At each q, align to member zero by mass-weighted eigenspace overlap. Inspect zero-based source indices, groups and projector overlaps. Within groups linked by any member's degeneracy (default `degen_tol` 1e-5 THz), compare ordered frequencies. Low overlaps indicate uncertain assignments. |
| elastic | Clamped-ion stress fits at the common reference structure, using engineering shear. Read `axes` for the Voigt order. Bulk uses GPa, xy sheets N/m and chains nN. Choose a strain step large enough to resolve stress changes at the model precision. |
| barrier | Ordered fixed-cell ExtXYZ with endpoints and at least one interior image. Keep identical atom indexing, including IDs when present. Each member uses its own maximum and both endpoint energies. Read `peak_indices` (zero based), the forward-referenced `profile` and both barriers in eV. An endpoint peak can give zero barrier. This conditional spread excludes changes in the optimized path. |
| thermal | Fixed-cell ExtXYZ with velocities, `CanvasEnsemble=nve` and matching frame spacing. Declare `velocity_unit=m/s` for SI velocities. Use the frame spacing in fs and a positive lag smaller than the frame count. The result is the Green–Kubo tensor at that cutoff on a shared trajectory. Bulk uses W/(m K), including the mass-flux constraint for mixtures. Sheets use W/K unless `thickness_a` in Å is given. A singular mass response at the cutoff is rejected. Member plateau and block diagnostics refer to the native cutoff window. A finite integral alone does not establish convergence. |

See the small-system checks (local archive `benchmark/property-uncertainty-r1/README.md`)
for analytic comparisons and the scope of the shared-trajectory results.

### Joint model conditions

For model actions, `model_condition_widths` opts into a joint neighborhood.
Specify a positive half-width for every requested `model_conditions` key
(`temperature_k`, `pressure_gpa`, dimensionless `strain`, `field_norm_v_a`).
Include the field width for a field model. Optional widths for
`density_g_cm3` and `coordination` use derived bulk density and the mean
neighbor count at `environment_cutoff` in Å. Bulk density requires 3D PBC.
A single labeled frame must match composition, PBC and all bounds.
`scope.joint.index` is zero based. A missing match with complete metadata
is reported as `unverified`. This is a support check only.

### EOS and neutral defect uncertainty

Add either or both selections to `propagation`. Keep the same host for all
members. For example, in a validation task with a monatomic bulk host use

```ini
[validation]
committee_files = ["second.model"]
committee_types = ["mace"]
propagation = {"eos":{"volume_ratios":[0.93,0.97,1,1.03,1.07]},"defect":{"path":"vacancy.extxyz","chemical_potentials":"bulk"}}
```

The EOS stores each member's energy per atom relative to the sample at
V/Vref = 1. Add `"fit":true` inside `eos` for separate stabilized jellium
fits (SJEOS). Use at least four volumes. If any model lacks an interior
stable equilibrium, the fit fails. Otherwise `sjeos` reports the spreads
in volume per atom, bulk modulus and its dimensionless pressure derivative.

Each defect frame shares the host lattice and PBC. For each member take
Edef − Ehost − Σ ΔNs μs, with ΔNs positive for added atoms. Supply chemical
potentials as a JSON map, for example `{"Si":-5.4}` for a changed Si count.
Use consistent energy zeros. For a monatomic bulk reservoir select
`"bulk"` to obtain Edef − (Ndef/Nhost) Ehost from that same member.
The resulting array has one column per frame. No charged-defect correction
or relaxation is performed. Assess the spread after taking energy differences,
retaining correlations between host and defect. For training units and
conventions see [material objectives](../train/README.md#fitting-energy-curves-full-stiffness-spectra-and-defects).

### Model registry and recommendation

Use one output directory per catalogue. Registration records the checkpoint
digest, head, basis, cutoff, backend and checkpoint format. Keep the actual
trusted weights separately. Run the following from the
prepared test folder (local archive `benchmark/model-phase34/accept`) with an
installed CANVAS. The thresholds illustrate filtering only.

```bash
common=(--input-structure host.extxyz --potential-type mace --tensor-dtype float64
        --compute-device cpu --dataset-type default --validation.output-dir my_catalog)
canvas --model register "${common[@]}" --potential-file 301.model
for m in 301.model 302.model
do
  canvas --model benchmark "${common[@]}" --potential-file "$m" \
    --reference-file validation.extxyz --model-repeats 2
done
canvas --model report "${common[@]}" --potential-file 301.model \
  --reference-file validation.extxyz
canvas --model recommend "${common[@]}" --potential-file 301.model \
  --reference-file validation.extxyz \
  --model-limits '{"force_eV_A":0.31,"energy_eV_atom":0.05,"stress_eV_A3":0.02}'
```

Use the same `model_action` and `model_limits` in the validation section
of INI, JSON or an MCP `execute_request`. In Python pass the same settings
to `run_validation(cell, potential, settings)`. The supplied potential
sets the query head, precision, device and backend. A recommendation
reads local records and does not run or install prospective weights.

Benchmarking also registers the model. Each timed record includes the
probe and reference digests, scope, runtime, machine, raw times and
available label errors. Reference stress RMSE uses six independent entries
in eV/Å³. Only records with matching physical inputs and runtime enter the
comparison. A missing requested metric, unsupported condition, or an
exceeded limit excludes the model. Optionally bound `peak_rss_bytes`
(process high-water mark, including other work in the same process).
At least one RMSE limit is required. Among eligible models the smallest
median of pooled warm timings wins, with model ID breaking ties. Inspect
the raw samples before drawing performance conclusions. The chosen model
ID refers to the registry entry. Verify its weight SHA-256 before reuse.

Read `model_report.md` for a comparison and `model_recommend.md` for a
decision. Their JSON companions include excluded record IDs and reasons.
Unbound legacy records stay on disk. An empty eligible set gives
`no_eligible_model` with a null recommendation. Passing thresholds on a
small label set provides no accuracy guarantee for other configurations.

## Member-specific geometry

For an existing validation request with a committee, put the following
fragment under `validation.propagation` to relax each member independently.

```json
{
  "eos": {
    "volume_ratios": [0.97, 1.0, 1.03],
    "relax": {"force_tol": 0.00001, "max_iters": 20}
  },
  "defect": {
    "path": "vacancy.extxyz",
    "chemical_potentials": "bulk",
    "relax": {"force_tol": 0.00001, "max_iters": 20}
  }
}
```

Omit `relax` to retain the original fixed input. Even an empty object
enables internal relaxation at fixed lattice. `force_tol` is in eV/Å.
This also applies to `phonon` before displacement and `elastic` for
relaxed-ion stiffness at the strained cells. A failed minimization stops
the comparison. Compare `values`, `mean` and population `model_std`
in `validation_summary.json` under `propagation`. Each member is evaluated
separately. A spread across minima may include changes of basin.

To propagate barriers, supply `barrier.path` with at least three ordered
images for fixed-path energies. For two endpoints add `barrier.optimize`.
The latter runs a distinct band per member with fixed endpoints at zero
external pressure. It accepts `image_count`, `climb_image`, `interp_method`
(`linear` or `idpp`), `force_tol`, `max_iters`, `variable_cell` for SSNEB,
`stress_tol` and `in_plane_stress_tol` using NEB conventions. An unconverged
member stops propagation. Each barrier is the maximum image energy minus
its own initial or final energy in eV. Read `paths` and zero-based
`peak_indices` to detect path changes. Images across models need not
correspond. A sampled maximum alone does not certify a saddle point.

For selection and validation with these observables, see
[property-directed learning](../active_learning/README.md#property-directed-learning).

## Local confidence

Set validation automation to the confidence action and supply
`{"reference":"train.extxyz","features":"local","cutoff":4.0,"k":2,"ridge":1e-6}`.
The unlabelled bank is fitted separately per central species. Local mode
uses the existing 16-bin radial and angular channels. For `features=mace`
omit the cutoff. The first MACE member supplies its own radius and even
scalar (0e) node features from each interaction. Missing metadata raises
an error. No implicit change to a different descriptor occurs.

The report includes the mean distance to at most k neighbors, PCA scores
(up to two nonzero components), ridge Mahalanobis distance, affine leverage
and one-site log determinant gain. These diagnostics share a centered
covariance with a positive diagonal ridge. Distances have no universal
accuracy threshold. Optionally supply `mahalanobis_limit`. The annotated
`confidence.extxyz` uses −1 for unavailable numeric values and omits
entirely unavailable columns. Consult the JSON status for unseen species.

With a committee, add `calibration_file` (ExtXYZ force labels),
`calibration_groups` (one source ID per frame), `force_limit` (eV/Å)
and optionally `coverage` (default 0.95). Supply `test_file` and
`test_groups` for independent checks. The optional per-frame strings
`calibration_conditions`, `test_conditions` and single `query_condition`
must use the same predefined material, phase and temperature categories.
Repeated geometries and shared calibration/test IDs are rejected. Ensure
that source IDs also exclude trajectories used during training.

Each element and condition uses the worst error minus population spread
per independent source. The nonnegative order statistic at one-based rank
ceil((n+1) coverage) corrects the spread. Unavailable ranks give no bound.
A correction at or above the limit is unsafe. The kNN estimate uses
observed force errors on calibration sites and does not set the bound.
Residual cosine and effective rank diagnose shared errors. A common miss
requires subthreshold disagreement and every member's residual projecting
above the limit along the mean residual. Coverage drift uses the held-out
source Wilson interval, a diagnostic conditional on independent sources.

## Extended member propagation

Use `validation.automation` with `action="extended"`. Choose a live
`properties` mapping or a single `members_file` for replay. Each branch
first evaluates the observable per member and only then reports its
population mean and standard deviation. The leading dimension of
`values` follows `member_ids`. A model standard deviation is neither a
calibrated error bound nor a standard error of a trajectory.

### Live committee

Here are clamped axial strain and group velocity requests for a 3D bulk
committee. Set the supercell and displacement for your specific material.

```json
{
  "action": "extended",
  "properties": {
    "tensile": {"direction": [1, 0, 0], "strains": [0, 0.01, 0.02]},
    "group_velocity": {
      "qpoints": [[0.25, 0, 0]], "supercell": [3, 3, 3],
      "finite_disp": 0.00001
    }
  }
}
```

Supply a native ensemble or the primary potential and additional
`committee_files` as in ordinary propagation. The models must be distinct,
with matching field and prediction head. Each path is an ExtXYZ file.
Use a fixed structure and unrelaxed, ordered comparison frames.

| Key | Settings and interpretation |
| --- | --- |
| `phase` | `path` of competing structures of the same composition ratio and PBC. Energy per atom minus that of the input, in eV/atom. This omits entropy and pressure work. |
| `surface` | `path` of stoichiometric slabs with two periodic axes. For bulk energy per atom u, average excess (E − N u)/(2 A) in J/m² over both faces. |
| `gsfe` | Zero-based `mobile` indices, fractional `shifts` (n × 3) and optional pair of periodic row indices `plane`. Signed (E − E₀)/A in mJ/m² per slip plane. |
| `tensile` | Cartesian `direction`, engineering `strains`. Projects Cauchy stress onto the axis in GPa, N/m or nN. `sampled_peak` is the largest sampled stress, without a stability claim. |
| `hopping_rate` | `path` containing interiors followed by the final frame, `temperature_k` sequence and constant `attempt_frequency` in Hz. Returns forward and reverse rates in s⁻¹ for strictly positive barriers. The sampled maximum does not certify a saddle. |
| `group_velocity` | Fractional reciprocal `qpoints`, `supercell` repeats, optional `finite_disp` in Å and `degen_tol` in THz. Returns m/s, shaped (member, block, 3). Use `block_offsets` and `matches` to identify q and branch subspaces. Degenerate blocks use the mean gradient over the matched subspace. Modes at or below 10⁻⁴ THz have zero reported velocity by the solver convention. |

### Archived members

For a labelled series requiring no further potential evaluations, pass
`{"action":"extended","members_file":"properties.json"}` with a file like:

```json
{
  "members": [
    {"id":"a","source":"runA","properties":{
      "hopping_rate":{"unit":"s^-1","values":[1,2],"axes":{"temperature_k":[300,500]}}
    }},
    {"id":"b","source":"runB","properties":{
      "hopping_rate":{"unit":"s^-1","values":[3,6],"axes":{"temperature_k":[300,500]}}
    }}
  ]
}
```

Here the population standard deviations are 1 and 2 s⁻¹. Use distinct
member IDs and sources. The caller must verify their provenance. The code
compares all declared axis metadata, units and array shapes. Include
material, direction, normalization, pressure, fit interval and tensor bases
in `axes` where applicable. Temperatures are increasing, in K, along the
first axis. Optional `sampling_se` must cover all members and match each
array. It remains separate as `member_sampling_se`.

Use `qha_volume` (angstrom^3/cell), `qha_bulk` (GPa) and `qha_cv`
(J/mol-cell/K) on a common temperature grid to derive volumetric and
isotropic linear expansion, adiabatic modulus and Cp with the QHA kernel.
Pair `sigma_ne` and `sigma_charge` (S/m) to compute the Haven ratio
σ_NE/σ_charge for each member. These are scalar or direction-projected
series. Supply already matched `diffusion` (cm^2/s or m^2/s),
`thermal_conductivity` (W/m/K), `free_energy` (eV/cell), `lifetime` (ps),
`scattering_rate` (s^-1) and `toec` (GPa, N/m or nN) arrays for reduction.
The archive route does not infer convergence or recreate trajectories.

## Version history and recommendation

Use one private validation output directory per history. The
`validation.automation` field accepts one JSON object. For example,
`{"action":"lifecycle","operation":"record","validation_file":"validation.json"}`
binds the **loaded** model to an accepted independent committee evaluation.
Use trusted reports. The weight digest and model head must match and the
overall and property gates must both pass. Each deployed model ID holds
one report. A new evaluation of that ID belongs in a fresh directory.

Use `operation="recommend"` with `limits` mapping probe names to positive
error budgets in the original units. Only comparable structures, heads,
backends, precision, field settings and probe identities qualify. The
ranking minimizes the worst error divided by its budget. Check each
exclusion reason when `recommended` is null. A recommendation never
changes the active model. With the desired registered model loaded, set
`operation` to `promote`, `rollback` (previously active only) or
`deprecate` (inactive only). Omit the report and limits for those actions.
Use `history` to inspect the result. The activation pointer and event
history in `lifecycle.json` do not replace any model file, change existing
tasks or load code from the report. Keep that directory across calls.

## Screening property scans

The calculation controller accepts `risk_action` (`off`, `warn` or
`pause`), `risk_interval` and the shared reference or committee controls
for EOS, SOEC, TOEC, tensile, GSFE, phonon, QHA, anharmonic, SSCHA, Crystor
relaxations, MC, AKMC, Dimer and unfolding. Counting starts at zero **per
potential evaluation**, including the ordered entries of native batches.
A cached result with no fresh potential call cannot trigger this check.
Use finite differences for screened derivatives. The ordered force maps for
phonon, anharmonic, SOEC and TOEC can screen frames before worker or MPI
dispatch. Use a single process for other screened scans.
A pause writes the triggering geometry and interrupts the scan before
evaluating it. Only tasks with their own compatible checkpoints can
resume. Direct engine constructors do not install the controller hook.
For optimizer or dynamics step semantics use the separate MD, relaxation
and NEB controls.

## Site risk and MD limits

Set a monitoring action and supply a training bank in `risk_reference`.
For a site force bound, give independent ExtXYZ force labels in
`risk_site_labels` and a JSON array of source IDs in `risk_site_groups`.
For each species, compute the largest driver error minus force spread
per independent source. Add the nonnegative order statistic of rank
ceil((G+1) times risk_coverage) to the current spread, in eV/Å.
The default coverage is 0.95. Too few groups trigger a warning or pause.
A nearest-site error is descriptive. Neither that error nor a bound
calibrated on exchangeable groups certifies unseen chemistry.

`risk_features` accepts local or mace. Positive `risk_mahalanobis` and
`risk_min_distance_a` enable a dimensionless distance limit and a contact
threshold in Å. MD also accepts `risk_temperature_max_k` and
`risk_pressure_abs_gpa`. The latter requires 3D PBC and finite stress.
These four thresholds default to zero (off).

## Audit and inference actions

Set `validation.automation.action` to `data_audit` with the same archives
and optional holdouts as target generation. The audit verifies label
receipts, compares labels under rigid row-cell rotations, translations
and atom permutations, and flags possible leakage. Optional `max_force`
is in eV/Å. Review unresolved mappings and conflicts. Only exact,
consistent duplicates are omitted from proposed indices. Files stay intact.

For local single-point inference use an existing trusted lifecycle history.
Supply the eligible weights as the potential and optional committee files.
For example, set the following automation object.

```json
{"action":"deploy","ledger_file":"lifecycle.json","mode":"auto",
 "limits":{"Si-displacement":0.3},"fallback":false}
```

Use your own probe names and error budgets. The default auto mode minimizes
the worst normalized validation error. Active mode prefers the active ID.
Fallback permits another eligible member when a model fails the optional
`max_force_ev_a` check or returns nonfinite predictions. No persistent
pointer changes. A blocked result has no scientific prediction.

For live `extended` properties, use `qha` with volume, mesh and temperature
controls or `toec` with strain and fitting controls. Both require bulk
periodicity and default to clamped internal coordinates. Every member runs
with private scratch files. Compare common temperatures or tensor indices.

## Physical challenges

Try the [Ar pair example](../../examples/validation_Ar2/physical/README.md).
Set `automation.action` to `physical`. For each pair give two elements in
the input structure, increasing distances in angstrom, a repulsive core
boundary and a cutoff. The final sample must lie beyond cutoff. Repulsion
means a positive force along the separation vector on the second site.
The one-sided cutoff jumps are right minus left. The two steps are
`step_a` and half that value. Do not interpret a finite difference across
a cutoff as a smooth derivative. A second difference magnifies roundoff
by the inverse squared step. Compare runs with the same precision and
numerical kernel.

Optional `scales` act in the periodic subspace. `displacements_a` gives
Gaussian Cartesian widths, `vacancies` and `open_axes` use zero-based
indices. `phase.path` supplies matched-composition geometries and
`phase.expected_sign` gives their energy ordering relative to the host.
The two NVE traces use the same initial velocities and physical duration.
Use `checks` to name applications and set explicit maximum metrics.
`within_limits`, `warning` and `insufficient` refer only to those limits.

## Independent property decisions

Use `{"action":"extended","catalog":true}` to see the supported roles.
For matched archives supply `members_file` and a `criteria` mapping.
Each criterion needs an independent `source`, matching `unit` and `axes`,
an `expected` array of the exact observation shape, and an absolute
`limit`. The worst index starts with the zero-based model number.
With `baseline_file`, the worst-member error at each component may
increase by at most `max_increase` (default zero). `max_sampling_se`
requires explicit sampling errors. Source IDs are supplied by the caller.

For `event_rate`, list unique ordered IDs under `axes.events`. Rates in
inverse seconds sum over the final axis before computing branch
probabilities per member. An incomplete event catalog can bias both.
With `fit_activation=true`, use at least three increasing positive
temperatures and strictly positive diffusivities. The result is a
least-squares Arrhenius slope per member and direction, in eV.
This fit assumes one transport regime. No zero or negative point is
silently discarded. Cartesian diffusion tensors have shape (..., 3, 3).

## Independent error budgets

Use `{"action":"error_budget","observations_file":"input.json"}` in
`validation.automation`. The paired fixture (local archive `benchmark/model-phase2022/error_budget.json`)
has two scalar properties, each with a unit, an error limit and a committee
spread limit. Keep the same member IDs in every prediction. Each record
identifies the independent source, role (`calibration` or `test`), material,
phase, element, temperature in K, pressure in GPa, property, unit and
reference. Use `training_sources` to flag training overlap. A source may
supply different properties but cannot contribute to both roles.

By default `group_by` uses material and phase. Keep the default `seed=0`,
`draws=1000` and `levels=[0.5,0.8,0.95]` for the reference fixture.
The bias uses the signed committee mean minus reference. Resampling
independent test sources gives a percentile interval and a delete-one
jackknife standard error. Treat committee correlation, missed alarms and
distribution shifts as diagnostics. Split calibration assumes exchangeable
sources within each stratum. A rank above the calibration sample count
leaves the requested radius undefined.

Optional `label`, `size` and `numerical` pairs give signed shifts from the
first observation to the second in native units. A `series` gives a
correlation-adjusted effective count and standard error. These quantities
need not be independent. For a linear combination of matched properties
with the same unit, supply `contrasts` with `coefficients` and `unit`.
Its variance is gᵀCg, where C is the sample covariance of paired residuals
over complete test sources and g follows the returned property order.

## Deploying a task sequence

Omit `tasks` to retain single-point deployment. For a sequence, use the
same validated lifecycle ledger, probe names and model files as in the
single-point call. Supply trusted CPU MACE weights. A minimal automation
block for the archived two-atom Si fixture follows.

```json
{
  "action": "deploy", "mode": "auto", "ledger_file": "ledger.json",
  "limits": {"Si-displacement": 0.3}, "max_force_ev_a": 0.02,
  "fallback": true, "policy": {"shadow": true},
  "tasks": [
    {"task":"relax","params":{"relax_mode":"positions","relax_steps":2,"force_tol":0.01}},
    {"task":"md","params":{"total_steps":2,"ensemble_type":"nve","temperature_k":50,
                            "timestep_fs":0.1,"random_seed":31}}
  ]
}
```

The complete request (local archive `benchmark/model-phase2022/accept/deployment/python/task.json`)
includes committee configuration. Model profiles in `policy.models` use
ledger IDs. Declare supported elements, defect classes, ranges, quarantine
and comparable positive costs. Match `policy.conditions` to the intended
temperature, pressure, strain and defect. These conditions are declarations.
A nonzero `cost_weight` blends normalized cost with validation error.
`lock` restricts execution to one model ID. `shadow` compares predictions
on the initial configuration without altering the trajectory.

Steps support `relax`, `md`, `neb`, `ssneb`, `phonon`, `qha`, `eos`,
`soec` and `toec`. Supply `endpoint_file` with a single ExtXYZ frame
for each band. MD needs an explicit positive step count. The runner
owns task directories and checkpoints. Only a successful relaxation
updates the structure passed to subsequent steps. The same model runs
every step of a trial. With fallback enabled, a rejected trial can restart
from the original input using another eligible model. Reuse `history.json`
through `history_file` for the same scope to exclude failed models.
This does not promote a model or resume an integrator. Inspect each step's
quality and convergence before interpreting its scientific output.

## Material benchmarks

Start with the [five-entry replay](../../examples/validation/automation/README.md).
Use `{"action":"materials","suite_file":"input.json"}`. Give every case
a unique ID, material and structure metadata, conditions, reference
source, unit and matched numerical predictions. The pointwise bound is
`atol + rtol * abs(reference)`. Omitting both tolerances gives comparison
only. A model needs the entire gated panel with no failed rows to be
recommended. For regression checks provide `baseline` and
`regression_margin` per prediction. Time-aware ranking requires a common
`timing_protocol` in the suite, timings in seconds and `time_weight` in
the action. Compare timings only under matched conditions.

To evaluate existing probes directly, supply ordered `live_models` with
matching identities and heads and a case `probe` as in the
Si EOS input (local archive `benchmark/model-phase2022/wsl/online.json`).
The suite uses calculators supplied by the caller. Include `observations`
to recompute the error budget or supply archived calibration and
uncertainty separately. Missing evidence stays marked `not_supplied`.
See the acceptance record (local archive `benchmark/model-phase2022/README.md`)
for scope, independent checks and retained failures.

## Online deployment checks

For a `deploy` action with `tasks`, add an optional `online` object
inside `validation.automation`. The selected model supplies all driver
forces. A shadow committee requires two or more eligible MACE checkpoints
for energy, force or stress disagreement. The driver stays fixed.
Omitting `online` keeps the existing execution policy.

```json
{"interval":4,"warning_ratio":0.75,"persistence":2,"action":"pause",
 "force_ev_a":0.01,"reference":"host.extxyz","environment":0.98,"cutoff_a":3.8}
```

These numbers illustrate the two-atom Si test. Choose thresholds with
independent validation data. Each force score is the population RMS norm
of a site's deviations from the committee mean. Energy dispersion uses
eV per atom. `environment` is paired with a reference file. A high ratio
or a projected threshold crossing switches the next interval to one.
A soft alarm needs `persistence` consecutive exceedances of the same
quantity on that image. `min_distance_a`, `strain`, MD `temperature_k`
and absolute `pressure_gpa` are checked even between scheduled committee
calls. Pressure requires three periodic axes. Strain uses the largest
absolute deviation of a periodic stretch from unity.

Read `automation.attempts[].online[].events` for times, ratios, triggers,
zero-based sites and neighboring site IDs. `warn` records alerts and
continues. `pause` returns `risk_paused` without switching potentials.
Use `risks/alert-*.json` as acquisition input. `screened-*.json` is a
geometry snapshot. Keep the task checkpoint and history for recovery.
A fresh deployment starts from its specified structure.

## Model reliability assessment and dataset versions

The [assessment example](../../examples/validation/assess/README.md)
uses the same action as `canvas --model assess`. The diagnostic includes
the physical probes, net force and molecular torque or periodic stress
checks. Optional `hessian` uses ±h and ±h/2 displacements, requiring
12N additional force evaluations. Its raw Cartesian Hessian uses
`(4 H(h/2) − H(h))/3`. Inspect step dependence near a cutoff. Set
`repeats` only along periodic directions. `vacuum_scale` expands open
lattice vectors with Cartesian positions held fixed. Declare upper
bounds in `limits`. Without limits the status is `diagnostic`.

Use `model_action="assess"` or `automation={"action": "assess"}` in
the validation settings. Both call the same engine as the CLI.
Python callers may also use `canvas.validation.run_assessment` for the
low-level diagnostics. Use `run_validation` to write the standard reports.
The legacy action `doctor` and `canvas.validation.doctor.run_doctor` remain
available. Legacy requests retain their original action in the JSON result.

For `data_audit`, `version.metadata` takes one object per frame in
archive order with `source`, `material` and `phase`. Optional keys are
`defect`, `temperature_k` and `pressure_gpa`. Source identifies a whole
correlated run. The seeded split proposal keeps it intact. Its fractions
are targets and exact stratum values define groups. A null outlier list
indicates too few frames or zero MAD. Use `parent_file` to compare
manifests. Removing or relabeling frames needs `removal_reason`.
`reference_method` can pin the archive protocol. A review signal
requires inspection before using a split or suggested weights.
Training labels are never rewritten by this action.

### Reviewed restarts and independent diagnostics

With three periodic axes, `stress_ev_a3` is the largest component
population deviation, `pressure_std_ev_a3` uses the population deviation
of −tr(σ)/3 and `shear_ev_a3` uses the largest off-diagonal deviation.
`min_effective_rank` uses (tr G)²/tr(G²) for centered force Gram matrix G.
`workers` runs up to 64 independent members in parallel. `drift` limits
the increase between two adjacent means of `drift_window` environment
distances. It requires `environment`, `reference` and at least two
observations per window. `plot=true` writes separate risk, site and
trigger PDFs for available observations.

After a reviewed MD or band pause, keep the models and inputs in place.
Under the original output root, join `automation.directory`, the paused
attempt's `model_id` and its `resume_file`. Set this path as
`automation.resume_file` and set `online.action` to `warn`. Choose a new
output directory. The saved monitor, model identities, solver checkpoint
and MD history must agree. Read attempt status even when the wrapper
exits successfully. A changed model starts a separate production segment.

Enable `curate={}` alongside a versioned audit for periodic label mapping.
Maps apply the Cartesian row rotation Q to forces and QᵀσQ to stresses.
The smaller cell is expanded before comparing labels per atom. Supply
`curate.protocol` to pin a specific protocol. Conflicting labels,
cross-split pairs and unresolved maps are excluded. Near matches alone
are retained within a split. Check `curated.ready`, the manifest,
quartiles, exclusions and `weights.json` before training. Use original
inputs and `curate.restore_id` to reconstruct a pinned selection. Earlier
exports and source archives remain unchanged.

For `action="drift"` provide `observations_file` and positive `floor` in
the observable's unit. The file contains `observable`, `unit` and `rows`.
Each row records `source`, `split` (calibration or test), `material`,
`phase`, `site`, `temperature_k`, `pressure_gpa`, scalar `reference` and
a fixed-size `predictions` array. Keep all correlated frames in the same
source. Optional `temperature_edges_k` and `pressure_edges_gpa` define
half-open bins. Calibration takes the worst normalized absolute residual
per source. Defaults are `coverage=0.9`, `minimum_sources=10` and
`max_miss_rate=0.2`. Read both conditional results and leave-material-out
recalibration. The latter leaves the underlying trained models fixed.
The supplied observations must come from the intended models.

[Model assessment example](../../examples/validation/assess/phonon/README.md)
shows all five routes. The original presets are `phonon`, `md`, `elasticity`,
`relax`, `qha`, `neb`, `defect`, `thermal` and `structure_search`.
The presets `ssneb`, `diffusion`, `gsfe`, `tensile`, `eos`, `toec` and `all` also
require `suite_file`. Specify `endpoint_file` for a fixed-cell NEB probe. Use `validation_file`
for held-out labels, `limits` for hard checks, `checks` for application
warnings and optionally `drift` for conditional evidence. Read `verdict`
alongside the original numerical `status`. Presets are screening probes,
not full downstream material calculations.

## Task evidence and deployment

Run the [signed energy example](../../examples/validation/assess/gsfe/README.md)
before replacing its `suite_file`. Use the same host, ordered sampling axis
and units for the candidate and independent reference. `model_card` in
[task_evidence.py](task_evidence.py) defines the potential identity.
`TASKS` lists accepted names and units. An `all` preset requires evidence
for every listed task. Explicit archives augment the low-cost probes.
For paths, record both barriers and a verified saddle. For elastic stability
use a full engineering Voigt tensor in GPa or a reduced in-plane tensor in N/m.
A positive-definite stiffness test assumes zero external stress.

Use `data_audit` with `version`, `curate` and `publish.protocol` equal to
the approved reference method. `publish.dft=true` additionally requires
`xc`, `potcar_sha256`, `encut_ev`, `kpoints`, `spin`, `hubbard_u`,
`vdw` and `energy_field`. Supply explicit off settings where appropriate.
Set `minimum_per_stratum` and `plot` in `publish` to request a minimum
training count and an energy–peak force plot. Check that each input source
represents an independent group before accepting the split. Give the training
directory to `train_committee`. Audited weights apply to training rows only.

For adaptive acquisition set `convergence.planning.targets` to a mapping such
as `{"limits.force_rmse": "Si-volume"}`, using an existing validation goal
and acquisition probe. A failed target gets double weight before renormalizing
to the old total. With one probe there is no relative weight change.
`patience` counts consecutive nonpositive realized gains. Live labeling
may set both `seconds_budget` and `initial_seconds_per_label` to cap the
next batch by the observed mean job time. This projection cannot guarantee
a hard wall-time limit. The ordinary label limit still applies.

Use the [paired archive example](../../examples/validation/bands/README.md)
for `extended.bands` settings and the
[historical panel](../../examples/validation/benchmark/README.md) for
`model benchmark --suite standard`. For portable deployments start with
`online.portable=true`. Copy the complete sealed step, supply the same
model bytes and settings and review the alert before retrying with
`resume_file` and `online.action=warn`. Exact solver continuation applies
to MD and paths. Other supported serial scans replay their interrupted
step and require the same alert. Never splice two different models into
a continuous trajectory.

## Live panels and decisions

Run the [benchmark example](../../examples/validation/benchmark/README.md) with
`suite=quick` to evaluate the current cell. `suite=standard` still loads the
archived panel. Set `live=true` for current predictions on the input and
13 small trial geometries spanning molecules, a chain, monolayers and bulk.
The command `canvas --model benchmark --suite standard --live` takes the same
structure and potential arguments as the archived example. The optional
`benchmark` object inside an `assess` request accepts the same live settings.
Keep its recommendations separate from the parent assessment verdict.

For more control use `validation.automation` with `action=materials`, `panel=standard`,
`live=true`, optional `materials` and `tasks` lists and `max_seconds` per case.
Tasks are `force` (direct prediction and a centered energy derivative along
atom 0, x), `eos` (three-point fixed-coordinate pressure and curvature in 3D)
and `phonon` (signed Γ frequencies with the primitive periodic Hessian). For consistent near-zero modes the isolated LJ Hessian
uses the NumPy pair implementation on every entry, including MCP.
Production force selection is unchanged. The input uses supplied positions. Built-in force probes offset atom 0 by 0.02 Å
in x. The reported EOS energy axis corresponds to V/V₀ = 0.99, 1, 1.01.
A single timing includes first-call overhead and excludes model loading.
For example, specify `targets.input.force.forces_ev_a` with `value` (N×3),
`source` and positive `atol` in eV/Å at the same geometry. For each task,
the fastest member meeting every requested material's reference and time
limits is listed. Without paired targets that choice stays null. The
diamond Raman comparison is contextual, not a deployment criterion.
Report fields and individual reasons are in `validation_summary.json`.

## Reproducible scan recovery

For serial deployment set `online.portable=true` and `online.reuse_evaluations=true`.
The paused receipt contains completed energy/force/stress calls and hashes
of their arguments. Archive only trusted receipts. On review, the solver
reconstructs the interrupted step from the original input and checks the
sequence before returning cached driver results. Monitoring runs again.
A changed identity, ordered request or alarm rejects recovery. The cost
in memory and disk grows with the number of stored force components. Set
`random_seed` explicitly for MC. Native MD and band checkpoints stay separate.

## Source audits, intervals and adaptive training

For `action=confidence` provide the existing labelled calibration and test
inputs and set `audit` with `training_sources`, `bank_sources`, `minimum_sources`,
`max_miss`, `max_false_alarm`, `distance_limit` and `coordination_cutoff` (Å).
Use one source ID per independent trajectory or calculation family. Encode
phase and predeclared temperature/pressure strata in the condition strings.
Keep entire families together. Descriptor distance uses calibration sites
of the same species and condition. Results report raw spread, distance-only
and combined alarms by coordination. Both Wilson upper bounds must meet
their targets with sufficient eligible sources, including every stratum.
A test set without failures cannot certify a low miss rate.

For `action=extended` pair `bands` with either `members_file` or `properties`.
Live `properties` accepts the existing propagation and extended property
options together. Put `phonon_supercell`, `finite_disp` and `strain_step` in
`increments` when needed. Example `bands.derived` requests are `compliance=true`
for stable stiffness, `diffusion_principal=true` for symmetric tensors,
`lifetime=true` for strictly positive inverse lifetimes in s⁻¹ and
`barrier_rate={"temperature_k":300,"attempt_hz":1e13}` for nonnegative barriers.
The rate uses a supplied prefactor, with no implicit entropy correction.
Transform members before reduction. Empirical quantiles do not include
sampling, fitting, reference or systematic error.

In a campaign, `convergence.planning.adapt` accepts [minimum, maximum]
pairs for explicit `learning_rate`, `total_epochs` and positive
`energy_weight`, `forces_weight` and `stress_weight`. Optional `objective_costs`
keyed by mapped validation objectives scale relative excess per unit cost.
Rejection retains the incumbent and halves the next learning rate within
bounds. Nonpositive gain per cost multiplies it by 0.8 and adds one epoch
for accepted complete observations. A failed error objective increases its
enabled loss weight by 25%. Inspect `plan.training_used`, `next_training`
and `reasons`. Promotion thresholds, audit requirements and the test split
are unchanged.
