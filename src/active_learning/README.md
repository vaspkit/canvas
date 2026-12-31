# Offline active-learning selection

Campaign decks use the shared execution field registry. Each calculation
validates resource eligibility for its own algorithm before dispatch.

Use two or more local MACE checkpoints trained for the same reference target.
Set `dataset_type` to the common model head. Distinct file hashes are required.
Calibrate the two force thresholds against reference calculations before using
selected frames for a production campaign.

## Run from INPUT.in

Offline selection uses a standalone active-learning deck. Paths are relative to
the deck. Use Python-style lists for multiple trajectory and model paths.

```ini
[SYSTEM]
task_type = active_learning

[ACTIVE_LEARNING]
active_learning_mode = select
trajectories = ["md_trajectory.extxyz"]
model_paths = ["seed_1.model", "seed_2.model"]
dataset_type = default
output_dir = selection_round_01
lower_threshold = 0.05
upper_threshold = 0.25
frame_stride = 5
budget = 10
```

```sh
canvas INPUT.in --check
canvas INPUT.in
```

For online exploration, set `active_learning_mode = explore`, omit
`trajectories`, and set `input_structure = initial.extxyz` under `[SYSTEM]`.
Add the MD settings below. The selection fields and their units stay the same.
For this mode the interval is measured in integration steps.

```ini
[MD]
ensemble_type = nvt_langevin
total_steps = 100
timestep_fs = 0.5
temperature_k = 300
random_seed = 42
```

## Run offline selection from JSON

Save the following as `selection.json`. File paths are relative to that file.
The thresholds and budgets are illustrative.

```json
{
  "trajectories": ["md_trajectory.extxyz"],
  "model_paths": ["seed_1.model", "seed_2.model", "seed_3.model"],
  "dataset_type": "default",
  "output_dir": "selection_round_01",
  "lower_threshold": 0.05,
  "upper_threshold": 0.25,
  "budget": 20,
  "frame_stride": 5,
  "min_frame_spacing": 10,
  "audit_fraction": 0.10,
  "seed": 42,
  "min_distance_angstrom": 0.7
}
```

```sh
python -m canvas.active_learning select selection.json
```

The output directory must be new. `selection.json` inside that directory records
input hashes, thresholds, sampled frame indices, original MD step when present,
per-atom disagreement, and selection decisions. `candidates.extxyz` contains the
selected geometries and candidate IDs in selection order. It carries neither
trajectory energies nor predicted force labels. A zero-selection run writes an
empty candidate file and a complete report.

Frame and atom indices are zero based. `min_frame_spacing` counts frames of the
original file, even when `frame_stride` skips frames. Scores below the lower
threshold are eligible for seeded audit sampling. Scores in the half-open
interval from lower to upper are eligible for diversity selection. Scores at
or above the upper threshold remain in the report for review. If supplied, the
minimum-distance check rejects atomic overlaps before committee inference.

Selection reserves up to `round(budget * audit_fraction)` audit frames, subject
to spacing. Remaining slots are filled from candidates by farthest-point
selection on element-pair radial histograms. The first point maximizes force
disagreement. Later ties favor greater disagreement, then the stable candidate
ID. Exact duplicate geometries are suppressed. The histogram uses directed
periodic neighbors per atom within the configured cutoff, including distinct
periodic images of the same atom. Descriptor proximity is a diversity heuristic.

To select against the existing training coverage, add
`training_reference = dataset_01/train.extxyz` in `INPUT.in`, or set the
same key to the file path in JSON. Use only training geometries from the
committee's dataset. The selector excludes ordered geometries already
present in that file, including periodic wraps. It computes the Euclidean
distance from each eligible frame's descriptor to its closest training
descriptor. With a training reference, regular candidates are ranked by
`0.5 * (u / u_max + d / d_max)`, where `u` is the maximum per-atom force
disagreement and `d` is the distance to the nearest training or selected
descriptor. The two scales are the maximum values among the initial
eligible regular candidates, before audits. A zero scale contributes zero
to the score. The scales remain fixed as the nearest distances are
updated after each audit or regular selection. Regular score ties favor
higher force disagreement, then the candidate ID. Low-disagreement audits
use distance alone, with seeded tie-breaking. The report
records the training file's SHA-256 and the initial distance in
`training_descriptor_distance`. This dimensionless descriptor measures
coverage in the chosen descriptor space. Different geometries can share a descriptor.

Set `descriptor_type = radial_angular` in `INPUT.in` (or the same string
in JSON) to include bond angles in the coverage and diversity distances.
The descriptor linearly distributes each pair distance and each bond-angle
cosine across neighboring bins. A cosine cutoff tapers pair weights smoothly
to zero, and angle weights use the product of the two pair weights.
Angular channels distinguish the center species and unordered neighbor
species. Distinct periodic images contribute separate edges. The number of
angle pairs grows quadratically with the number of neighbors at each atom.
The default `radial` retains the existing hard radial histogram.

To score coverage at the atomic level, set `local_coverage_top_k` to a
positive integer with `descriptor_type = radial_angular` and a
`training_reference`. Each atomic environment is compared to the nearest
training environment with the same center element. For Euclidean
histogram distance `d`, the local distance is `d / sqrt(1 + d²)`.
Unrepresented center elements receive distance 1. The frame score is
the mean of the largest `min(k, N)` local distances. Every selected
frame updates those nearest distances per atom, so different selected
frames can cover different parts of the same candidate. For historical
feedback the distance is the maximum of the two directional scores.
Recalibrate `feedback_radius` when switching to local coverage, whose
distance is bounded by 1. Frame-level coverage remains the default.

Set `disagreement_top_k` to a positive integer to average the largest
`min(k, N)` atomic force disagreements for normal candidate ranking.
The default of 1 uses the largest disagreement. Classification, audit
eligibility, and the stop threshold during exploration always use the
atomic maximum.

For a pool with several perturbation families, store each family in a separate
trajectory and enable `balance_trajectories = True` in `INPUT.in`
(`"balance_trajectories": true` in JSON). Each selection gives priority to the
eligible trajectory with the fewest frames already selected or reserved for
audit. At equal counts, audits retain seeded ordering and regular candidates
retain the applicable descriptor and disagreement ranking. Spacing, thresholds, and
the total budget still apply. A trajectory with no eligible frames cannot use
a slot. The grouping is supplied by the input files. The default is `False`.

The Python entry point is `ActiveLearningEngine(params, base_dir=...).run()`.
Call `result.save()` to write the files. For a diagnostic plot from the in-memory
result, call `canvas.active_learning.plotter.plot_uncertainty(result, path)`.

![Frame selection — Classify by maximum site disagreement, audit low values, rank candidates and quarantine high values.](figures/active_learning_1.svg)

The diagram uses $u$ for the largest site RMS force disagreement.
$L$ and $H$ denote `lower_threshold` and `upper_threshold`, respectively.

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The largest site disagreement sets the class. Ranking and audits then select a subset for labeling.
    A["Check frame geometry and minimum separation"] --> B{"Too close?"}
    B -->|Yes| X["Flag invalid geometry"]
    B -->|No| C["Predict forces on the same sites with every model"]
    C --> D["Compute the RMS vector disagreement per site"]
    D --> E{"Largest site value"}
    E -->|Below lower threshold| F["Consider for a low-uncertainty audit"]
    E -->|Lower inclusive to upper exclusive| G["Rank eligible candidates"]
    E -->|At or above upper threshold| H["Quarantine the frame"]
    F --> I["Apply spacing and budget limits"]
    G --> I
    I --> J["Save the selection and frame assessments"]
```

</details>

## Label a selection with local VASP

The command below runs one static VASP job per selected configuration.
Use a new output directory. The INCAR must specify `NSW = 0` and
`IBRION = -1`. Use a POTCAR whose dataset order matches the candidate
species order. The current adapter takes fully periodic structures and
runs jobs sequentially with one OpenMP thread. Geometry and convergence
are checked before labels are written.

```json
{
  "executable": "/path/to/vasp_std",
  "incar": "INCAR.static",
  "kpoints": "KPOINTS",
  "potcar": "POTCAR",
  "timeout_seconds": 120
}
```

```sh
python -m canvas.active_learning label-vasp selection_round_01 vasp.json vasp_round_01
```

If a job fails or the command is interrupted, repeat it with `--resume`.
CANVAS verifies the selection, reference input hashes, and completed job
inputs and outputs before reusing results. Incomplete jobs restart in fresh
job directories, with failed attempts kept beside them. Use the same batch
directory and a single writer. Completed jobs with modified files require
investigation before reuse.

The outputs `vasp_round_01/labels.extxyz` and
`vasp_round_01/provenance.json` are the two inputs for label import below.
The provenance records checksums of the executable, reference inputs, and
each VASP output. Use the same physical settings and energy convention
as your existing reference data.

## Import a reference batch

Use `candidates.extxyz` and the accompanying `selection.json` as the request
set. Run a reference single-point calculation on every selected geometry.
Return ExtXYZ frames with the original `candidate_id`, a total `REF_energy`
header field, and a `REF_forces:R:3` atom column. A provenance file declares
the shared reference method, units, and convergence evidence by candidate ID.
For example, replace the illustrative settings and evidence below with the
actual settings and output from your calculations.

```json
{
  "reference_method": {"code": "VASP", "functional": "PBE", "encut_ev": 500},
  "units": {"energy": "eV", "forces": "eV/Angstrom"},
  "calculations": {
    "trajectory-0000-frame-00000010": {
      "electronic_converged": true,
      "evidence": "run_001/OUTCAR: electronic convergence verified"
    }
  }
}
```

```sh
python -m canvas.active_learning import-labels selection_round_01 labels.extxyz \
  provenance.json initial_train.extxyz validation.extxyz final_test.extxyz dataset_01
```

The command verifies the request checksum, complete label coverage, ordered
geometry, and declared provenance. It trusts the convergence assertion supplied
by the labeling process. It checks exact ordered geometry overlap between
splits. Keep source groups independent when preparing the input splits.
Optional `REF_stress` uses nine row-major components with units
`eV/Angstrom^3` and `stress_convention: tensile_positive_cauchy` in provenance.
For a later round, use the previous dataset directory's `train.extxyz`,
`validation.extxyz`, and `test.extxyz` with the same reference method and a new
output directory. Repeating an identical import reuses the verified dataset.

## Use measured force errors in the next selection

After importing a batch, use the original selection directory and the
dataset created by that import to make a feedback report.

```sh
python -m canvas.active_learning measure-feedback selection_round_01 dataset_01 feedback_01.json --force-error-threshold 0.10
```

The command verifies the selection, the imported batch and the saved
model hashes, then evaluates the labeled frames with the original
committee. It records each frame's maximum force disagreement and the
Cartesian component RMSE of the committee mean against the reference
forces, both in eV/Angstrom. A frame marks a local error when its
disagreement is below the original lower threshold and its RMSE reaches
the supplied threshold. The report records the number of audit frames
and threshold hits in that batch.

In the next INPUT.in, add these settings under `[ACTIVE_LEARNING]`.
Selection JSON accepts the same keys.

```ini
training_reference = dataset_01/train.extxyz
error_feedback = feedback_01.json
feedback_radius = 0.5
audit_fraction = 0.20
```

Use the current cumulative training snapshot and retain the original
selection directory. The next selector computes distances with its
configured descriptor and prioritizes eligible low-disagreement audit
frames within `feedback_radius` of a recorded error. Closer frames rank
first. Frames beyond the radius follow the normal audit ranking, as do
all frames when the report has no hits. The radius is in descriptor units.
The lower threshold must be positive and the audit fraction must reserve
at least one slot at the chosen budget. Geometry checks, prior-label
exclusion, spacing, and total budget still apply. The selection report
stores the feedback checksum and candidate distances to the nearest
observed error. These distances guide local exploration and are not
predicted force errors or calibrated probabilities.

### Combine observed errors with coverage

Set `feedback_weight` to a number in [0, 1] to combine coverage and
feedback for nonrandom audit slots. The coverage term is the current
nearest descriptor distance to training or already selected frames,
divided by the largest initial coverage distance in the audit pool.
Coverage is zero when all initial distances are zero. The additive
feedback term is `feedback_weight` times the strongest nearby anchor
contribution. An anchor with observed force RMSE `e` and the report's
error threshold `t` contributes `e / (e + t)`, multiplied by
`max(0, 1 - distance / feedback_radius)`. This term uses the actual
reference errors recorded by feedback or refresh-feedback. The
selection report exposes the unweighted contribution as
`feedback_strength`.

The coverage scale stays fixed while distances decrease after each
selection. Random draws retain their outside-region eligibility and
reserved slots. When trajectory balancing is enabled, it precedes
the additive score. Omit `feedback_weight` to reproduce the original
feedback-first ranking. A value of zero uses coverage for nonrandom
slots while retaining the feedback neighborhoods for random draws.

### Reserve random audit slots

Set `random_audit_fraction = 0.5` to reserve half of the audit slots
for seeded random draws outside the historical feedback neighborhoods.
This fraction applies to the audit budget, which is itself set by
`audit_fraction`. A fraction strictly between zero and one reserves
at least one slot for each strategy when there are two or more audit
slots. With a single slot, a seeded draw uses the fraction as the
probability of reserving it for random auditing. The default of zero
keeps the existing audit ordering.

Random draws run first and honor the same eligibility, de-duplication,
and temporal spacing rules. The remaining slots use the existing
feedback and coverage ordering, including any reserved slots that
could not be filled. When no feedback regions are available, all
eligible audit frames can enter the random draw.

Selection rows retain the `selected_audit` status and record
`audit_strategy` as `random`, `targeted`, or `coverage`. The
`measure-feedback` report keeps the overall audit totals and adds
`audit_by_strategy` with the count and number of hits for each
strategy. Older selection records without a strategy count under
`unspecified`. The random audit count and hit count describe the
eligible outside-region draws subject to temporal spacing.

## Train and accept the next committee

```json
{
  "seeds": [301, 302],
  "training": {"reference_energies": "average", "total_epochs": 25},
  "limits": {"energy_rmse": 0.02, "force_rmse": 0.10}
}
```

```sh
python -m canvas.active_learning train dataset_01 training.json committee_01
```

By default each member trains from scratch on the committed dataset. Use reference
energies appropriate to the dataset. Gates use energy RMSE in eV/atom and
Cartesian-component force RMSE in eV/Angstrom. The limits above are examples.
The optional `baseline_selection` report path and `max_regression_fraction`
add comparison gates against the preceding committee on the same validation
set. For stress-required datasets the trainer also fits Cauchy stress.
The validation RMSE uses all nine tensor components per structure, including
both off-diagonal entries of each symmetric pair.

Repeat the command to reuse checksum-verified completed members. Interrupted
members restart in fresh attempt directories. The validation report records
all metrics and violations. Successful acceptance writes `accepted_models.json`
with model paths and hashes for the next round. Rejection exits with status 3.
The final test split is reserved for final evaluation and stays outside the
acceptance gates.

### Fine-tune the accepted committee

Set `parent_committee` to the previous round's `accepted_models.json` and
provide the relative validation tolerance as `max_regression_fraction`.
The parent also supplies the baseline predictions. A separate
`baseline_selection` is only used for scratch training.

```json
{
  "seeds": [301, 302],
  "parent_committee": "../committee_01/accepted_models.json",
  "max_regression_fraction": 0.05,
  "training": {"learning_rate": 0.0001, "total_epochs": 15},
  "limits": {"energy_rmse": 0.02, "force_rmse": 0.10}
}
```

The seeds must match the parent committee. Each member initializes from the
matching seed's uncompiled model with a fresh optimizer. Supply a cumulative
dataset that includes the parent's training labels, at least one new training
configuration, the same reference method, and identical validation and test
files. Without explicit `reference_energies`, the fine-tuned model uses the
reference energies of its source model. Older manifests that contain only
inference artifacts cannot initialize fine-tuning. A parent can be produced
by training from scratch with the current version.

Each published member records the deployed model under `model_path` and,
when available, the eager checkpoint under `trainable_model_path`, with
separate hashes. To score the next pool with a published committee, set
`accepted_committee = committee_02/accepted_models.json` in `INPUT.in`, or
set the same field in selection JSON. Omit `model_paths` when using this
option. CANVAS reads the head and verifies the model files before inference.
Paths in the configuration are relative to the configuration file.

### Optional energy calibration

Set `"calibrate_energy": true` at the top level of the training JSON to fit a
constant energy shift per atom for each member. The default is `false`.
The fit minimizes the squared per-atom energy residuals on the training split.
This option requires a single element across training and validation and a
single-head TorchScript MACE checkpoint with one atomic energy entry.

The trainer saves `energy_calibrated.model` alongside each source model.
It reloads the copy and checks the expected energy shift and agreement of
forces and available stresses on training and validation geometries.
The fitted shift, training dataset checksum, and source model checksum appear
in the member records. For members with an eager checkpoint, CANVAS applies
the fitted shift to a separate trainable copy and verifies that it matches
the deployed model's predictions. Acceptance evaluates the calibrated models against
the existing validation gates and records their paths in
`accepted_models.json`. Resume checks the source and calibrated model hashes.

<a id="explore-with-fixed-cell-md"></a>

## Explore with fixed or variable cells

Use `explore` with a JSON object containing `initial`, `selection`, `md`, and
`steps`. `initial` is the path to a starting ExtXYZ structure. `selection`
contains the same settings as offline selection with the trajectory supplied
by the run. `md` accepts CANVAS settings for `nve`, `nvt_langevin`, `npt_mtk` or `npt_berendsen`. For
example:

```json
{
  "initial": "initial.extxyz",
  "steps": 100,
  "md": {"ensemble_type": "nvt_langevin", "temperature_k": 300,
         "timestep_fs": 0.5, "random_seed": 42},
  "selection": {"model_paths": ["seed_1.model", "seed_2.model"],
                "output_dir": "md_round_01", "lower_threshold": 0.05,
                "upper_threshold": 0.25, "budget": 10, "frame_stride": 5,
                "min_distance_angstrom": 0.7}
}
```

```sh
python -m canvas.active_learning explore exploration.json
```

The first model drives the trajectory. The full committee evaluates step zero
and each configured sampling step. High disagreement or a close contact at a
sampling step stops the branch and records the trigger. For online exploration,
`frame_stride` and `min_frame_spacing` are measured in MD steps. The output
also includes `exploration.extxyz` and `exploration.json`. Each invocation
starts a new MD branch. It supports structural restarts from an exported frame.

## Refresh feedback across rounds

Recheck the union of historical feedback frames against the currently
accepted committee. The input dataset is the current cumulative dataset.
The output is a directory containing a self-contained feedback report and
its geometry file.

```sh
python -m canvas.active_learning refresh-feedback \
  dataset_03 committee_03/accepted_models.json refreshed_03 \
  feedback_01.json feedback_02.json --lower-threshold 0.06 --force-error-threshold 0.10
```

Use `refreshed_03/feedback.json` as `error_feedback` in the next selection.
One inference pass per distinct ordered geometry updates the historical
flags. Previously flagged frames drop out when the current disagreement
or observed force error no longer meets the condition. The selector
verifies refreshed reports against the model hashes, inference settings,
lower threshold and training file used for the recheck. The thresholds
and inference settings should match the next selection. The two
standalone diagnostic commands default to CPU and float64. Historical
frames may have participated in training. Use these scores for choosing
audit locations.

## Calibrate disagreement on independent labels

```sh
python -m canvas.active_learning calibrate-disagreement \
  committee_03/accepted_models.json independent.extxyz calibration.json \
  --bin-edges 0.06 0.20 --force-error-threshold 0.10 --min-count 20
```

Inputs must be disjoint from the committee's training, validation and
final test datasets. Use independently sampled structures with the same
reference convention and representatives of the intended target domain.
The report contains counts, observed force RMSE exceedance rates and 95%
Wilson intervals by disagreement bin. A value exactly at an edge enters
the upper bin. Empty bins have null rates and intervals. A bin below
`min_count` remains marked insufficient even when it contains zero
exceedances. Correlated frames can invalidate the interval's independence
assumption. Calibration only reports evidence and leaves thresholds under
user control.

Add `--max-low-disagreement-risk 0.10` to request a suggested
`lower_threshold`. The risk is the conditional fraction of frames whose
force error exceeds the configured limit among frames with disagreement
below the candidate threshold. For the fixed bin edges, the command
uses one-sided 95% simultaneous Clopper–Pearson upper bounds with
Bonferroni correction. It recommends the largest edge that meets the
risk limit and `min_count`, or reports why no edge qualifies. This
requires independent representative labels and fixed candidate edges.
The recommendation is reported without changing any selection setting
or the upper quarantine threshold.

## Sample and retrain automatically

Run `canvas --run cycle.json` with the version 2 request below. Start from
an approved MACE committee with two trainable members, seeds 5 and 17, a
matching energy/force dataset and frozen validation and test splits.
This example expects a single H₂ structure and a matching label archive.
Choose limits and a time step appropriate to your system.

```json
{
  "active_learning_version": 2,
  "command": "campaign",
  "parameters": {
    "output": "rounds",
    "settings": {
      "initial_committee": "initial.json",
      "sampling": {
        "initial": "initial.extxyz", "steps": 1,
        "md": {"ensemble_type": "nve", "temperature_k": 0.0,
               "timestep_fs": 0.5, "random_seed": 41}
      },
      "selection": {"budget": 1, "lower_threshold": 1e-12,
                    "upper_threshold": 1.0, "dtype": "float64"},
      "archive": {"labels": "archive.extxyz", "provenance": "archive.json"},
      "label_budget": 1, "max_rounds": 1, "force_error_threshold": 0.2,
      "training": {
        "mode": "finetune", "seeds": [5, 17],
        "limits": {"energy_rmse": 0.1, "force_rmse": 0.5},
        "max_regression_fraction": 0.05,
        "training": {"tensor_dtype": "float64", "total_epochs": 1,
                     "batch_size": 5, "learning_rate": 1e-5,
                     "reference_energies": "{1: 0.0}", "channel_width": 4,
                     "interaction_layers": 1, "max_harmonic_l": 0,
                     "correlation_order": 2, "cutoff_radius": 3.0}
      }
    }
  }
}
```

The Python entry point accepts the same settings. Paths are relative to
the request file in this example.

```python
import json
from pathlib import Path
from canvas.active_learning.campaign import run_campaign

deck = Path("cycle.json").resolve()
params = json.loads(deck.read_text())["parameters"]
state = run_campaign(params["settings"], deck.parent / params["output"],
                     base_dir=deck.parent)
print(state["status"], state["committee"])
```

- Omit `selection.trajectories` and use the active strategy. Increase both
  round and label budgets for multiple rounds. The single-branch example starts each round
  from `sampling.initial` with member zero driving fixed-cell NVE.
  All retained members score the sampled frames. MD and selection seeds
  advance by one each round. Deterministic NVE can revisit the same frames.
- The archive must match every selected geometry and the dataset protocol.
  For new geometries choose the existing explicitly approved `vasp` backend
  instead, or omit both label sources to wait for externally supplied files.
  MCP execution of this mode also requires `active_learning.explore`.
- The validation gate uses the stricter of each absolute limit and the
  worst retained validation RMSE times one plus its regression allowance.
  Units are eV/atom, eV/Å and optionally eV/Å³. Frozen test metrics never select the model.
  Sampled campaigns require `report_test_metrics` and `verify_deployment`.
  Both default to true here. Each eligible export must reproduce eager
  predictions in a fresh process before publication.
- Reissue the unchanged request to resume. A committed acquisition is
  reused, including when training approval is pending. An interrupted
  acquisition before publication restarts from its seed. Only a passed
  candidate replaces the driver. Inspect the last decision in
  `campaign.json` even if the process exited successfully. The label
  budget also counts rejected proposals.

### Periodic campaigns and risk snapshots

Keep the same version 2 operation, `active_learning.campaign`. For example,
replace the single `sampling` block inside `parameters.settings` with the
following two settings. Supply your own ExtXYZ states and monitor directory.

```json
{
  "sampling": {
    "continue_from_last": true,
    "branches": [
      {"initial": "bulk.extxyz", "steps": 20,
       "md": {"ensemble_type": "npt_mtk", "cell_mode": "isotropic",
              "temperature_k": 300, "target_pressure": 0.0, "random_seed": 41}},
      {"initial": "strained.extxyz", "steps": 20,
       "md": {"ensemble_type": "npt_mtk", "cell_mode": "flexible",
              "temperature_k": 450, "target_pressure": 0.2, "random_seed": 42}}
    ]
  },
  "risk_files": ["out_risk"]
}
```

- Member zero drives each branch. The full committee rescores all sampled
  frames and archived MD, Relax, NEB and SSNEB risk structures together.
  Each round uses one selection budget and removes labeled geometries.
  Risk JSON files carry geometry, constraints and provenance. They do not
  supply new reference forces. Use individual paths or directories containing
  only monitor JSON snapshots. Keep these inputs immutable on resume.
- Use the MD cell conventions. Bulk target pressure is in GPa. Independent
  axial control requires orthogonal vectors. Use flexible MTK for a skew cell.
  Set `selection.frame_stride` to 1 to screen every step. Each branch advances
  its seed by the number of branches per round.
- With `continue_from_last` the next round starts at the last screened safe
  positions, cell and velocities. Extended thermostat and barostat variables
  restart. A trigger frame stays in the archive but cannot seed the next
  branch. A branch with no safe frame needs a new initial state.
  The default starts again from the supplied input each round.
- For stress training use an initial dataset with `require_stress: true`,
  matching labels for every split and acquisition, a positive
  `training.training.stress_weight` and `training.limits.stress_rmse` in
  eV/Å³. Include `stress_rmse` if specifying per-metric regression limits.
  VASP labeling must use the same reference settings with
  `vasp.require_stress: true`. Never pair an evolved MD frame with a nearby
  archived geometry. Omit both labeling backends to wait for external labels.
- In Python pass the settings object to `run_campaign` as above. Use
  `canvas --run task.json` or send the same document to the MCP
  `execute_request` tool. Allow campaign, explore and train explicitly,
  plus the labeling operation for live VASP. For direct CLI or INI, let
  `settings.json` contain only the settings object. Run one of these
  equivalent commands from the input folder.

```sh
settings=$(python -c 'import json; print(json.dumps(json.load(open("settings.json"))))')
canvas --task active_learning.campaign --parameters.settings "$settings" --parameters.output cycle
printf '[request]\nname = active_learning.campaign\n[parameters]\nsettings = %s\noutput = "cycle"\n' "$settings" > task.in
canvas --run task.in
```

## Run or resume an offline campaign

![Committee updates — Promote a validated committee or keep the last accepted committee for the next round.](figures/active_learning.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: A campaign waits for missing labels and updates the committee only after validation.
    A["Start or verify a saved campaign"] --> B{"Round and label budget left?"}
    B -->|No| Z["Record the stopping reason"]
    B -->|Yes| C["Select frames with the current committee"]
    C --> D{"Any frames selected?"}
    D -->|No| Z
    D -->|Yes| E{"Labels and provenance available?"}
    E -->|No| F["Save the pending batch and wait"]
    F -->|Resume| A
    E -->|Yes| G["Verify labels, update the dataset and measure feedback"]
    G --> H["Train and validate the proposed committee"]
    H --> I{"Acceptance criteria met?"}
    I -->|Yes| J["Publish the new committee"]
    I -->|No| K["Retain the current committee"]
    J --> L{"Convergence or rejection limit reached?"}
    K --> L
    L -->|Yes| Z
    L -->|No| B
```

</details>

```sh
python -c 'from canvas.active_learning.campaign import run_campaign; run_campaign("campaign.json", "campaign_output")'
```

Example input, with paths relative to `campaign.json`.

```json
{
  "initial_committee": "committee_01/accepted_models.json",
  "max_rounds": 4,
  "label_budget": 20,
  "max_rejections": 2,
  "force_error_threshold": 0.10,
  "use_feedback": true,
  "selection": {
    "trajectories": ["pool.extxyz"],
    "lower_threshold": 0.06,
    "upper_threshold": 0.25,
    "budget": 5,
    "audit_fraction": 0.4,
    "random_audit_fraction": 0.5,
    "feedback_radius": 0.5
  },
  "training": {
    "mode": "finetune",
    "seeds": [301, 302],
    "limits": {"energy_rmse": 0.02, "force_rmse": 0.10},
    "max_regression_fraction": 0.05,
    "training": {"learning_rate": 0.0001, "total_epochs": 15}
  }
}
```

The campaign reuses the documented selection and training settings. It
supplies the committee, cumulative training reference, and output paths.
The seed increases by one each round. Use `mode: "scratch"` with explicit
reference energies for from-scratch retraining. An accepted committee
supplies the next round's models. A rejected proposal keeps the previous
committee and retains verified new labels for later training. Feedback
rechecks historical frames using the active committee before each
subsequent selection.

For external labeling, a run returns `waiting_for_labels` and prints the
expected directory. Put `labels.extxyz` and `provenance.json` there, then
repeat the exact command with the same configuration and output directory.
For an MCP campaign, the `active_learning.campaign` permission allows
selection and import. Training also requires `active_learning.train`.
Without that permission, the campaign pauses at `waiting_for_training`
with a verified `pending_dataset`. Reconnect with the same campaign settings
and a fresh request ID to continue after authorization. A repeated request ID
returns its earlier receipt. `labels_reserved` reports the active batch
against the remaining quota. `labels_used` reports completed rounds, and an
imported batch keeps its reservation across retries until the round commits.
The existing `label-vasp` command can write that directory when explicitly
run by the operator. Alternatively supply
`"archive": {"labels": "archive.extxyz", "provenance": "archive.json"}`
to replay existing references. The archive provenance uses the normal
reference method and units, a `labels_sha256`, and convergence evidence
in `calculations` keyed by the label importer's geometry digest. The Si
replay script shows how to construct it from archived outputs.
The optional top-level `strategy: "random"` runs the seeded comparison
selector on the same model-screened pool.

Each round saves its selection, reference batch, cumulative dataset,
force-feedback receipt and validation results. Repeating a campaign
checks committed artifact hashes and reuses saved work. One writer may
hold the campaign directory at a time. Execution failures exit with
status 2 and leave committed work available for retry. Normal stops
appear in `campaign.json` as `budget_exhausted`, `max_rounds_reached`,
or `no_progress`. Empty selections and repeated rejection count as
no progress. An optional
`"convergence": {"rounds": 2, "min_random_audits": 5, "max_hit_rate": 0.2}`
enables `converged_within_scope` after the requested consecutive accepted
rounds with enough random audits, an observed rate within the configured
bound, zero quarantined sampled frames, and no unselected regular candidates
after screening. The audit evidence in each
round refers to its incoming committee, and the convergence status
describes only the observed campaign pool and configured gates.

## Single-file CPU committees

For selection with explicit model_paths, set committee_type to nep,
eam, sw, tersoff or another supported single-file backend. Use distinct
checkpoint contents and the default head. The same selector supplies
online exploration. Existing MACE acceptance manifests, feedback and
campaign training retain their original requirements. For NEP, copy
the model_path entries from the training ensemble manifest.
A force spread is a disagreement indicator until calibrated with labels.

### Label accounting for campaign recovery

On each state commit, `label_ledger` records the configured limit, committed
unique labels, the active reservation and the available balance. Imported
labels waiting for training still occupy the reservation. The round moves
that reservation to the committed total when its acceptance or rejection
is recorded. Completed rounds record the label file SHA-256 and whether
the working batch came from the configured archive or submitted files.
The origin describes how the campaign obtained the file. The label
provenance still determines the physical method and reference evidence.
Old campaigns may lack the origin field for earlier rounds.

## Auditing completed rounds without new training

Point the MCP `audit_campaign` tool or
`canvas.active_learning.audit.audit_campaign` at the original campaign request
and its saved campaign state. This runs static CPU inference on the frozen
validation and test datasets. Validation RMSE and the original thresholds
determine whether the archived decision is reproduced. The test set is
reported independently and never enters the acceptance gate. The audit retains
the parent after a rejected proposal and checks the recorded model lineage.
A legacy terminal state may reconstruct the ledger from its committed total.
The receipt identifies that reconstruction.

`batch_size` limits the number of reference structures in one native graph
batch. The audit may profile the serial and batched calculation with
`timings` enabled. Timing is scoped to the recorded worker, hardware and
reference set. See the WSL2 test report (local archive `benchmark/c21-c32/batch4/report.md`).

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

For an archived decision use `diagnostic("active_learning.campaign",
fields)`. Each supplied `model_transitions` record carries parent, candidate
and active identities, errors, limits and acceptance. A rejected proposal
must leave the parent active under this recorded gate. Duplicate `label_ids`
are flagged independently. Missing labels or adoption criteria remain
unassessed. The review neither spends a label budget nor replaces a model.
See [held-out errors](../train/README.md).

## Opting into live VASP campaigns

See [the two-round Si example](../../examples/active_learning_Si_vasp/README.md).
Provide `parameters.settings.vasp` in a version 2 campaign request using
the same fields as `label-vasp`. Omit `archive`. The initial training set
must carry the identical executable, INCAR, KPOINTS and POTCAR digests
and free-energy convention. The example regenerates the initial labels
before training. A live campaign reserves the selected budget, checks each
job, imports once and evaluates the proposed committee. Running the same
request recovers a pending batch. A failed validation keeps the parent model.

Live campaigns and standalone `label-vasp` accept `require_stress: true` with `ISIF=2`.
The nine row-major `REF_stress` components are tensile eV/angstrom cubed.
The live training example uses energy and force labels only.

## Label availability

Run the [Si VASP labeling example](../../examples/active_learning_Si_vasp/).
Inspect `provenance.json` and the imported `dataset.json` before training.
Each new candidate records its geometry digest, converged calculation evidence,
available properties, zero-based solver-to-candidate mapping and optional
`electric_branch`. Force rows in the ExtXYZ must already follow candidate order.
A supplied permutation describes the original solver order. Missing mappings
default to identity for legacy candidate-ordered labels. Static VASP includes
a [calculation record](../potentials/README.md#trace-one-electronic-calculation).

To archive a force-only batch use `"units": {"forces": "eV/Angstrom"}` and
only `REF_forces`. It can be imported into an existing energy/force dataset.
The energy/force trainer rejects this incomplete snapshot. Unavailable
stress, energy and polarization are never replaced with zero. An electrical
branch annotation alone cannot supply a polarization training target.

## Balance structure groups

Add `"stratify_by": ["defect_environment", "strain_bin", "reaction_channel"]`
to the [selection example](../../examples/active_learning_Si/) after annotating
each ExtXYZ frame with these scalar labels. A subset is allowed. Define bin
boundaries with the dataset. An empty list retains the original ranking.
Underrepresented joint groups are considered first, with trajectory balance
and the existing diversity score breaking ties. Random audits retain their
reserved budget. Frame spacing is still enforced per trajectory, so keep
each continuous path in one ordered file. Fixed-cell exploration carries the
initial group labels and does not infer reactions from MD. Missing labels
stop selection. Inspect each selected frame's `stratum` in `selection.json`.

## Monitor rounds and calibration misses

Use the existing campaign deck with `training.report_test_metrics=true` to
monitor the frozen test set after each round. This exposes the test metrics
to the analyst. Keep a separate blind final set if monitoring affects your
choices. Each `validation.json` records candidate and baseline metrics on
the frozen hash. Only validation determines publication. In `training`,
`max_regression_fraction` accepts a shared scalar or, for example,
`{"energy_rmse": 0.05, "force_rmse": 0.0}`. Rejected committees leave the
previous accepted path in `campaign.json`. The round ledger reports numbers
of assessments, labels, VASP labels and trained members, with no runtime or
monetary inference.

For `calibrate-disagreement`, add `"property_limits": {"energy_difference":
[0.01, 0.05], "stress": [0.001, 0.005]}`. Each pair gives low spread and
high error thresholds. Label independent frames with `domain=in_domain`
or `domain=out_of_domain`. The default is unknown. Assign the same
`energy_pair` tag to exactly two frames with matching composition and PBC.
Use eV/atom for energy differences and tensile eV/Å³ for stress. Stress
spread is the RMS of component standard deviations, and its error is the
component RMSE of the committee mean. Missing stress frames are excluded.
The force screen uses the first force bin edge and the force error threshold.
The report separates misses among high-error samples from error risk among
low-spread samples. Wilson intervals assume independent observations.

### Offline property budgets

Tag each strain, NEB or domain-wall trajectory frame with `target_property`.
Set `property_budget` to integer quotas by tag whose sum equals
`budget - round(budget * audit_fraction)`. The remaining slots are random
audits. Generated online trajectories keep their existing selection path.
Use `result.coverage({candidate_id: True, ...})` after independent labeling
to count missed high-error events by trajectory. False means below threshold.
Missing keys or null labels remain unknown.

## Verify deployment before accepting a committee

In the settings passed to `train_committee` (the campaign's `training`
object), set `verify_deployment` to `true` alongside `seeds` and `limits`.
Its default is false. A committee passing the original error gates must
then pass the [independent reload](../validation/README.md#mace-deployment-and-verification)
for every member on the first validation structure. The eager trainable
checkpoint and exported archive must both match their recorded hashes.
Review `deployment_00/checks.json` and the corresponding numbered folders.
A failed comparison blocks promotion. A corrupt artifact or an unavailable
worker aborts verification. The previous accepted committee stays available.
A successful reload does not establish transferability to other materials.

## Risk-triggered production

Use the same version 2 request for Python, direct CLI, INI, JSON or MCP.
See the two-atom Si request (local archive `benchmark/active-cycle-r3/accept/task.json`)
for all arguments. Run in a fresh directory with the prepared model and
dataset files. The Si thresholds and synthetic source IDs exercise the
software only. Define independent groups and scientific tolerances before
examining test labels.

1. Use `active_learning.split` with labeled ExtXYZ, `settings.sources`
   (one string per frame), `groups` (numbers of whole validation, test and
   optional calibration sources), `reference_method` and a seed. Keep correlated
   trajectory frames together. All remaining groups go into training.
2. Run `active_learning.reliability` on the accepted manifest and held-out
   calibration file. Choose `target=driver` for the first member or `mean` for
   committee predictions. State your `coverage` and positive `limits` for
   energy in eV/atom, maximum atomic force error in eV/Å and/or RMS stress
   component in eV/Å³. For each source take the largest nonnegative excess
   of error over spread divided by its limit. With n exchangeable groups,
   use ascending rank ceil((n+1) × coverage). If the rank exceeds n, the
   correction is at least one, or a supplied joint query lacks support,
   the report has no usable thresholds. At 95% coverage at least 19 groups
   are needed just to define the rank. A threshold equals its limit times
   one minus the shared correction. `evaluate_test=true` reports frozen
   test coverage and group-level misses and false alarms after calibration.
   A legacy test set without source metadata counts as one group.
3. Use `active_learning.campaign` with `settings.production` in place of
   sampling or selection trajectories. Choose `task` from `md`, `relax`,
   `neb` and `ssneb`. Give `initial`, `params` and, for bands, `final`.
   Endpoints are single-frame ExtXYZ files. For single events use
   `selection.budget=1` and
   cap both `label_budget` and `max_rounds`. An explicit `risk_distance`
   uses training environments unless a separate reference was supplied.
   Optional `production.calibration` supplies limits and coverage for the
   driver. Each retained committee recalibrates on the same frozen sources.
   Adaptive reuse can affect statistical coverage. Never fit thresholds
   to the test results.
4. The coordinator checks every step. Low force spread can still trigger
   an audit through energy, stress or environment alerts. Duplicates and
   unsafe geometries remain excluded. Use an exact archive, an approved
   VASP protocol, or supply the two pending label files and repeat the
   same request. No labels are synthesized. A rejection retains the
   previous committee. An accepted model starts a **new segment** from
   the last screened geometry or complete band. If none was screened,
   the initial state must pass the new check. MD carries velocities and
   remaining steps. Optimizer history, extended variables and cached forces
   are reset. Do not interpret the combined segments as one stationary
   trajectory. A nonconverged relaxation remains `not_converged`.
5. Set `training.reliability` to gate absolute component tails
   (`p95`, `p99`, `max`), family RMSE or signed total-energy differences
   between two matched validation frames (absolute contrast error in eV).
   Indices start at zero. Every member must pass. These checks supplement
   global limits, parent regression and verified export. The frozen test
   has no vote in promotion.

For a fixed offline pool, `prefetch_labels=true` overlaps at most one
additional batch with training. The earlier retained committee selects
that batch against the newly extended training set. Promotion still uses
the current parent. This setting excludes online sampling, risk-file
pools, adaptive feedback and convergence stopping. Live VASP accepts
`workers` (1–64, default 1) and `retries` (0–5 per invocation, default 0).
Failed attempts retain their own directories. Only complete verified
batches enter training. For monitored MD branches use `target_property`
with `selection.property_budget` to allocate non-audit slots explicitly.

## Property-directed learning

Start with the [two-atom Si example](../../examples/active_learning_Si/README.md#property-directed-selection-and-promotion).
The campaign request uses `parameters.settings.selection.property_acquisition`
and `parameters.settings.training.property_gate`. Either may be omitted.
Standalone selection accepts `property_acquisition` directly in its settings.
Standalone training accepts `property_gate` in its training request settings.
Python, direct CLI, INI, JSON and MCP share the same decision code. MCP
campaign training requires permission for both `active_learning.campaign`
and `active_learning.train`.

Each object takes a nonempty `probes` list. Each probe supplies a unique
`name`, `property`, `unit`, `frames` and optional `options`. Each frame uses
`lattice` (3 × 3 row vectors in Å), `positions` (N × 3 Cartesian Å),
ordered `elements` and three boolean `pbc` flags. Use the corresponding
[propagation options](../validation/README.md#member-specific-geometry)
with inline frames in place of file paths.

| Property | Input and comparison |
| --- | --- |
| `eos` | One cell, `options.volume_ratios` including 1. Relative eV/atom curve. With `fit=true` a probe may request `component` of `volume` (angstrom^3/atom), `bulk_modulus` (GPa) or `b_prime` (1). |
| `elastic` | One cell, full stiffness matrix in GPa, N/m or nN for 3D, 2D or 1D. Set `strain_step` on the probe. |
| `phonon` | One cell, `options.qpoints` and probe-level `phonon_supercell` and `finite_disp`. Compare sorted signed frequencies in THz at each q, including degeneracies. |
| `defect` | Host followed by neutral defects, formation energies in eV. Supply `options.chemical_potentials`. |
| `barrier` | Three or more fixed images or two ordered endpoints with `options.optimize`. Compare forward and reverse barriers in eV. |

### Independent checks and regression

Each labelled probe needs a `source` group, a shape-matched `reference`
and a positive absolute `limit` in the probe unit. Include a `validation`
probe (default role). A `guard` protects a previously learned result.
Keep reference sources separate from training, frozen splits and acquisition.
Explicit geometry checks include the EOS grid. Check the provenance of
derived structures and correlated snapshots separately.

Every member and component must meet the limit. If a parent committee is
available, each component's worst absolute error may grow by at most
`max_increase + max_regression_fraction * previous_worst_error`. Both
allowances default to zero. Optional `min_eigenvalue` tests signed phonon
frequencies or the eigenvalues of the symmetrized stiffness matrix.
Read `property_gate.probes` and `violations` in `committee/validation.json`.
The zero-based `worst_index` starts with the member. Promotion also requires
the ordinary training gates. A rejected round keeps the parent. Set
`stop_on_pass=true` to end a successful campaign without quarantined
candidates at `property_targets_met`.

Optional `coverage` requires separate `calibration` probes. Match observable,
component, unit, shape and geometry treatment. For each independent source
use the maximum of zero and `abs(mean - reference) - model_std` over its
components. The correction is the ordered score at one-based rank
`ceil((n + 1) * coverage)` for n sources. An unavailable rank blocks
promotion. A 95% request needs at least 19 exchangeable sources per family.
The bound is the population standard deviation plus the correction and must
fit the limit. `covered` records agreement on the supplied reference.
Adaptive reuse of a validation set does not establish prospective coverage.
Keep a separate final test set.

### Acquisition by estimated variance reduction

Use active selection with a positive `scale` per unlabelled probe and a
`noise` mapping for the label channels to acquire. Noise scales are in
eV/atom for `energy`, eV/Å for `force` and eV/Å³ for `stress` (six components).
For M committee members, let X contain centered labels divided by noise and
Y contain centered target values divided by scale. A candidate contributes
A = XXᵀ/M. Sum YYᵀ/(M d) over probes with d components to obtain T.
Starting with identity P, score each eligible frame by
tr[(P⁻¹ − (P + A)⁻¹) T] and update P by A after selection.
The score estimates conditional variance reduction under a linear model.
It does not guarantee improved accuracy after training. Inspect
`property_acquisition.initial_gains` and `gains` in `selection/selection.json`.

## Generating property training targets

Add this object under `validation.automation` to prepare a 3D reference
structure for bulk EOS and stiffness labels.

```json
{
  "action": "targets",
  "properties": {
    "eos": {"volume_ratios": [0.97, 1.0, 1.03]},
    "elastic": {"step": 0.002}
  }
}
```

Read `targets/manifest.json` in the validation output directory. A
`waiting_for_labels` status lists missing structures in `batch_NNN/`,
each with `selection.json` and `candidates.extxyz`. This example makes
15 structures, including the host. Label the batches externally.
The existing VASP adapter requires fully periodic structures with matching
POTCAR order. Request tensile-positive stress for the elastic batches.
Supply `archives` as a list of objects with `labels` and `provenance` paths
to labelled ExtXYZ and JSON receipts, then run in a fresh output directory.
Use `holdouts` for protected ExtXYZ splits. Keep training sources separate
from correlated holdout structures. Ordered atomic geometries are matched
modulo periodic wrapping. Reordered force rows are never guessed. Reuse
requires a file checksum, explicit units, reference method and convergence
receipts. Prepare separate runs for incompatible reference methods.

A `ready` manifest points to `train.extxyz` and, for supported losses,
`property_targets.json`. Feed the latter to `train.property_targets_file`
using the same ordered training file and separate held-out data. Frame
indices start at zero. Never shuffle, trim or automatically split the
file before resolving the target indices. No configured potential is
used as its own teacher.

| Group | Inputs and meaning |
| --- | --- |
| eos | Ordered `volume_ratios` including 1 inside the grid. Relative energies in eV/atom. |
| elastic | Clamped stiffness in GPa (3D), N/m (2D) or nN (1D) from tensile stresses in eV/Å³. Use an unstressed reference. Engineering strain `step` defaults to 0.001. |
| phonon | Integer `supercell`, commensurate fractional `qpoints` (default Γ) and `step` (default 0.01 Å). Signed eigenvalues in THz². Set `displacement_symmetry` to true only if the physical reference preserves the supercell symmetry. Retain positive and negative displacements. Finite-step truncation can differ for diagonal and axis displacements. |
| defect | Separate zero-based `vacancies` or additional neutral defect structures in `path`. Set `chemical_potentials` in eV for changed species or use `"bulk"` for a monatomic 3D host. |
| migration | `path` lists ordered intermediate and final frames after the host. Alternatively provide just the endpoint and a positive `intermediates` count for linear minimum-image interpolation. Keep fixed lattice and atom order. A tied peak prevents training. |
| gsfe | Zero-based `mobile` sites and fractional periodic `shifts`, one three-vector per displacement. |
| tensile | Cartesian `direction` in the periodic subspace and uniaxial engineering `strains`. |
| phase, surface, thermal | Supply additional geometries in ExtXYZ `path`. Reuse existing slabs, phases and trajectories. |

The first five groups support positive per-target `weight` and `scale`
(default 1). GSFE, tensile, phase and surface groups generate frames by
default. Set `fit: true` in the individual property to generate a loss
with its own weight and scale. Supply tensile stresses for tensile
training and define two zero-based periodic axes in GSFE `plane`
(default first two periodic axes). Thermal groups generate frames only. The host is always training frame 0. Label costs include this
frame even if no target directly references its unperturbed energy.

See the [five entry points](../../examples/validation_Ar/targets/README.md)
for the same target generation request.

## Cost and observed benefit

Inside `selection.property_acquisition`, use `costs` to map candidate IDs
to positive costs in a common unit (default 1), `cost_limit` for a
per-round cap and `weights` for positive initial probe weights (default
1). Keep the usual label count limit. The greedy ranking uses predicted
conditional variance decrease per cost within the remaining budget.
Use serial rounds without prefetch or random audits for this policy.

With `adaptive=true`, read each round's `property_benefit` in
`campaign.json`. For probe i, V is the mean squared population spread
over components divided by the squared user scale. Realized gain is
the weighted sum of V_before − V_retained. Negative values mean that
the committee spread grew. The next weights are proportional to
w_i sqrt((1 + V_retained)/(1 + V_before)), normalized to preserve their
sum. A rejected update retains the prior model. Independent error
contrasts are diagnostic only and never set the next weights. Neither
predicted nor realized spread reduction guarantees improved accuracy.

## Adaptive promotion and scan recovery

For adaptive property acquisition set an optional policy, for example
`"gain_policy":{"switch_after":1,"stop_after":2,"reject_negative":true}`.
The policy compares realized scaled variance reduction per unit cost to
`min_gain_per_cost` (default zero). After consecutive low gains, coverage
priority delegates ties to the existing selection order. A negative-gain
veto keeps the previous committee and its weights. Labels and validation
receipts remain available. Test errors never control this rule.

The production coordinator also accepts monitored property scans with an
initial ExtXYZ and task parameters, subject to the task's own requirements.
A scan uses the first approved member. Each new attempt restarts the whole
scan from the initial structure in an isolated directory. This prevents
mixing model versions within an energy curve or force-constant matrix.

## Pooling production events

Keep the original task under `production`. At the campaign top level add
`risk_files` with immutable JSON snapshots or directories. The current
trigger is source zero. Each subsequent file is a separate source, in
input order with sorted directory entries. The retained committee
evaluates all geometries again. The existing duplicate and holdout checks
apply before labeling.

- `selection.budget` caps a batch. `production.min_labels` defaults to one.
  Fewer eligible candidates ends the campaign without requesting a label.
  Start a separate campaign to supply a different pool.
- `label_budget` caps the total number of labels. Optional positive
  `production.cost_budget` caps total acquisition cost. Use property
  acquisition. Unpriced candidates and audits cost one unit each.
  Candidate IDs refer to positions in the **current** round. Costs are
  accounting units, not measured wall time.
- `max_rejections` defaults to one for production. Each additional attempt
  uses the extended dataset with the retained model. The failed proposal
  never drives a segment. Adaptive weights, low-gain streaks and coverage
  priority follow the verified child receipts. A pause for training
  reserves labels and costs once. Reissue the identical request to resume.
- Changing any snapshot, archive or budget invalidates the receipt.
  For real VASP the executable and input hashes must match the frozen
  dataset protocol. An active-learning MCP execution still needs separate
  approval for the production task and for training.

Use `validation.automation={"action":"extended","catalog":true}` to inspect
the live probe names. The same inline probes work in
`selection.property_acquisition.probes` and `training.property_gate.probes`.
Use separate geometries and sources. Phase and surface probes take the
host then comparison structures. Hopping rates take an ordered path.
Tension and GSFE generate samples from one host. Select a single QHA
component. Acquiring a label for a derived property does not imply that
a trainer can differentiate that property.

## Validation goals and label recovery

Optional `settings.convergence.goals` adds joint stopping criteria to
`active_learning.campaign`. Reserve random audit slots and disable
`training.property_gate.stop_on_pass`. Example convergence object

```json
{"rounds":2,"min_random_audits":10,"max_hit_rate":0.1,
 "goals":{"limits":{"force_rmse":0.2},"max_change":{"force_rmse":0.01},
          "max_audit_upper":0.2,"max_novel_fraction":0.15,"novel_distance":0.2}}
```

Inspect `campaign.json`, including `rounds[].assessment` and
`convergence_input`. Each qualifying round requires an accepted
proposal, adequate random audits, no unresolved candidates and all
requested bounds. A missing observation breaks the streak. The Wilson
upper endpoint uses the two-sided 95% score interval for the observed
random hits. Correlated frames limit its statistical interpretation.
`max_change` compares successive worst-member validation RMSEs.
`max_regression` uses relative changes against the parent. Property
maps `shared_bias`, `property_spread` and `property_error` use named
validation probes in their native units. `max_risk_fraction` counts
invalid, high-uncertainty and candidate frames. `max_gain_per_cost`
requires adaptive property acquisition and a measured nonnegative gain.
A budget stop alone does not establish convergence. Replay stored
observations via `validation.automation` with `action="convergence"`
and `observations_file` containing `convergence` and a `rounds` array
of the stored convergence inputs. Replay does not publish models.

For `active_learning.label-vasp` or campaign `vasp` settings,
`"retries":1,"retry_on":["scf","timeout"],"timeout_factor":2`
permits one retry after a detected SCF failure or timeout. Only a
timeout lengthens the next attempt. Other eligible names are `process`,
`incomplete` and `io`. A mismatched structure requires review. Keep the
failed directories and `labeling_state.json`. Resumption verifies the
protocol and completed outputs. A recorded exhausted policy cannot be
reset by resuming. No INCAR or physical parameter is changed.

### Combining production budgets and convergence

A production campaign accepts the existing top-level `convergence`
object with explicit `goals` and random audits. Disable `stop_on_pass`.
Reserve a nonzero random sample and check actual observations. Paid
audits count against the same label and acquisition budgets as regular
candidates. A price cap can change the sampled population. Persistently
unsafe production returns `convergence_blocked_by_risk` if the previous
accepted rounds met the stopping rule. Inspect both the production
segments and the validation decision before interpreting a stop.

Set `production.package=true` to snapshot accepted inference weights in
`stage_NNN/learning/inference-<hash>/`. Keep the entire directory when
moving the package. It has relative member paths, a head, seeds and
hashes. Use the original records for training checkpoints. VASP timing in
`labeling_state.json` sums elapsed seconds over completed jobs including
their failed attempts. Parallel elapsed time and configured acquisition
cost are separate quantities.
