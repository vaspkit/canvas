# Potential training

Fit a model to labeled configurations and evaluate held-out predictions.

For NEP4 start with the [CPU example](../../examples/train_nep/README.md).
It requires no pre-trained weights, ASE, GPUMD, GPU or local C++ compilation.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/train_H2/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/train_H2/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/train_H2
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Native MACE-Field fine-tuning

Use [one ZnO update](../../examples/train_field_joint_ZnO/README.md) to fit
three electrical properties, or the [piezo-only example](../../examples/train_field_ZnO/README.md)
to reproduce the original single-property loss. Place a trusted local eager
checkpoint at `models/MACEField-MH-1.model`. From the repository root run

```sh
cd examples/train_field_joint_ZnO
canvas task.in
```

Open `output/joint_field.json`. Check the reference, initial and selected
predictions for each component. The training and validation losses start at
epoch zero. Select the head with `foundation_head` under `train` and use
`potential_type = mace_field`. By default only `field_feats` and `field_linear` are
trainable. The trunk, readouts, reference energies and normalizations stay
frozen. The field layers are shared across heads, so check electrical
responses on any other head you intend to deploy.

### Response labels

Use unstrained ExtXYZ reference cells with lattice, periodic flags and
Cartesian coordinates in angstrom. Label the zero-field response. Give
related frames the same `trajectory_id`, including symmetry copies. Use
separate `train_file` and `valid_file` or `auto_split` with
`split_method = trajectory`. Shared trajectories and duplicate geometries
across splits are rejected. Assign `material_id` consistently across all
frames for a material. By default, reduced composition defines the material.
Give polymorphs distinct IDs to weight them separately.

| Observable | ExtXYZ label | Convention |
| --- | --- | --- |
| Proper clamped-ion piezoelectricity | `e0_zz="* * -0.730348907384762"` | Three polarization components in x, y, z order for the indicated engineering strain |
| Born effective charge | `Properties=species:S:1:pos:R:3:born_e:R:9` | Nine values per atom in units of elementary charge, flattened by row |
| Electronic relative permittivity | `epsilon_inf` in the frame header | Nine dimensionless values in row-major order, including the identity |

Use quoted, space-separated header arrays. A `*` in a header array masks a
component. Zero is a measured zero. For partial Born labels supply a single
`born_e` header array with $9N$ entries in atom order instead of the real
per-atom column. Never provide both forms. A frame can omit whole properties.
Each supplied label must contain at least one finite observation. Both
splits must cover the same active properties, possibly on different frames.

- For piezoelectric labels set `strain_amplitude` to the reference half-step,
  e.g. `0.0025` for ±0.25%. Use engineering columns `xx yy zz yz xz xy`.
  Both off-diagonal entries of a shear strain tensor are half the engineering
  shear. Use `e0_unit=C/m2` in bulk or `e0_unit=pC/m` and in-plane strains
  for an axis-aligned sheet. Keep sheets and bulk in separate runs.
- Born and dielectric labels require 3D periodicity. Tensor-only frames
  need no strain parameters. Use the electronic response at fixed nuclei.
  Relaxed-ion piezoelectricity, static permittivity with ionic contributions
  and polarizability have different physical definitions.

### Electrical derivatives

Each graph has an independent field $\mathbf E$ in V/Å and electric enthalpy
$\mathcal F$ in eV. For Cartesian dipole $M_i$ in $e$Å, atomic coordinate
$r_{\kappa j}$ in Å, and unstrained volume $\Omega$ in Å³, the model computes

$$
M_i=-\frac{\partial\mathcal F}{\partial E_i}, \qquad
Z^*_{\kappa,ij}=\frac{\partial M_i}{\partial r_{\kappa j}}, \qquad
\epsilon^\infty_{ij}=\delta_{ij}
+\frac{1}{\epsilon_0\Omega}\frac{\partial M_i}{\partial E_j}.
$$

The first index is the dipole direction. The second is the displacement
or applied field direction. The vacuum permittivity $\epsilon_0$ uses
$e/(\mathrm{V}\,\mathrm{Å})$. The two tensors use automatic differentiation
at zero field with mixed parameter derivatives retained during training.

For strain column $J$, the fractional coordinates are fixed at both affine
endpoints $F_\pm=I\pm hS_J$. Here $S_J$ is the unit engineering strain
tensor and $h$ is the positive strain amplitude. The proper response uses
the dipole pulled back to the reference cell of volume or area $V_0$,

$$
e^0_{iJ}=\frac{c}{2h V_0}
\left[F_+^{-1}\mathbf M(F_+) - F_-^{-1}\mathbf M(F_-)\right]_i.
$$

The conversion $c$ maps $e/\mathrm{Å}^2$ to C/m² in bulk and
$e/\mathrm{Å}$ to pC/m for a sheet. Match the reference strain step and
use the same cell orientation, origin convention and atom order.

### Loss, selection and output

`batch_size` counts response records. A strain column counts once and
generates two graphs. Each labelled tensor counts once. A joint batch
can share an unstrained graph between the Born and dielectric terms.

| Option prefix | Relative weight | Scale in physical units |
| --- | --- | --- |
| Clamped piezoelectric | `piezo_weight` | `piezo_scale` in C/m² or pC/m |
| Born effective charge | `born_weight` | `born_scale` in elementary charges |
| Electronic permittivity | `dielectric_weight` | `dielectric_scale`, dimensionless |

Each present property defaults to weight one. Zero disables the property.
A positive weight requires labels. A manual scale must be finite and
positive. For legacy piezo-only data with no piezo weight or scale, the
batch loss remains the mean squared error of observed components. Otherwise
the dimensionless loss is

$$
L=\frac{1}{|\mathcal M|}\sum_{m\in\mathcal M}
\frac{\sum_{p\in P_m}w_p\,\mathrm{MSE}_{mp}/s_p^2}
{\sum_{p\in P_m}w_p},\qquad
\mathrm{MSE}_{mp}=\frac{1}{n_{mp}}\sum_{a=1}^{n_{mp}}
(\hat y_{mpa}-y_{mpa})^2.
$$

Here $\mathcal M$ is the set of materials in a split, $P_m$ contains the
active properties observed for material $m$, and $n_{mp}$ counts observed
scalar components across its frames. The default $s_p$ is the square root
of the mean of the per-material mean squared targets for property $p$,
using only training materials with that property. An all-zero target
uses scale one. Validation reuses training scales. Inspect
`metadata.response_scales` before interpreting a run. A very large target
can reduce the influence of a property across materials. For a controlled
comparison, use the same physically justified explicit scales across runs.

Start with one epoch, AdamW, `learning_rate = 1e-4` and float64. Adam,
`clip_grad`, `weight_decay` and `early_stopping_patience` are supported.
Selection minimizes the validation loss including the original checkpoint.
If no update improves it, the original weights are exported. Check each
property even when the total loss drops.

- `*_field.json` stores input hashes, groups, predictions, targets,
  parameter changes, `epoch_mse` and the chosen epoch. Balanced runs also
  store masks through the listed observed components, one-based Born atom
  indices, validation component counts, weights, scales and `physical_rmse`.
  RMSE is pooled over observed scalar components of each property in its
  own units. It differs from the per-material weighted objective.
- `*_train_summary.txt` and `*_train_loss.dat` give validation metrics and
  learning curves. With plotting enabled, balanced runs write a loss PDF
  and one RMSE PDF per active property.
- `*_field.model` is a separate native checkpoint. The engine reloads it
  and checks the selected predictions on both splits before publication.

### Strain series and shared-layer transfer

The [transfer example](../../examples/train_field_transfer_ZnO/README.md)
combines the following options. Omit them to retain the field-only defaults.

1. Set a positive `trend_weight` and add a scalar `background_strain` to
   each reference frame of a series. Supply the already strained cell
   and the proper clamped response at that cell. The reader applies only
   the local `strain_amplitude`. Assign a distinct `trajectory_id` to each
   background loading path. Use dimensionless engineering strain, for
   example 0.01 for 1%. For each head, material, trajectory and observed
   Voigt column, adjacent sorted frames must share atom order, mask, units
   and local step. Slopes use the actual interval in that series,

   $$s_i=\frac{e^0(\eta_{i+1})-e^0(\eta_i)}{\eta_{i+1}-\eta_i}.$$

   Supply `trend_scale` in C/m² or pC/m per unit strain to override the
   training RMS. The slopes reuse the e0 labels and share their noise.
   They constrain a secant, not an independently measured higher derivative.
2. `field_balance = gradient` evaluates the initial training gradient norm
   of each property's pooled squared error divided by its squared scale.
   Multiply optimization coefficients by the inverse norms normalized to
   mean one. The factors remain fixed. A zero or nonfinite norm fails
   calibration. `field_balance = fixed` skips this step. Both modes use the
   same unadjusted validation criterion. Check `gradient_norms` and
   `gradient_multipliers` before interpreting the learning curve.
3. `unfreeze_layers` adds the last product block (`last_product`), last
   interaction (`last_interaction`) or both (`last_block`) to the field
   layers. The default `none` leaves all other parameters frozen. Atomic
   offsets, normalizations, embeddings and head readouts stay frozen.
4. Set `multiheads_finetuning = true` with `additional_heads` keyed by
   existing checkpoint names. Each head supplies its own `train_file` and
   `valid_file`. To replay zero-field forces on `pt_head`, supply both
   `pt_train_file` and `pt_valid_file` with periodic structures and
   `REF_forces:R:3` in eV/Å. Use another primary head and unfreeze a shared
   block. The electric and force objectives share no energy offset. Each
   downstream head has unit mass and the replay head has `replay_weight`
   (default one). Normalize these masses by their sum. Within a head,
   average over materials and properties as above using common train-only
   scales. Omit the two replay files and replay weight to disable replay.
5. Give `test_file` independent response frames. The training engine rejects
   overlapping reduced formulas, material IDs, trajectories or geometries
   with either split, including replay. Only after model selection, compare
   every head on the original and reloaded checkpoints. In `heldout`,
   positive `delta_rmse` indicates deterioration. Large changes on unused
   heads are possible because the updated parameters are shared.

This path does not train new heads from scratch, resume optimizer state or
jointly fit total energies and stresses. Check the provenance of replay data
and test materials separately from the split checks.

## Native MACE

Use the [MACE installation and model guide](../potentials/README.md).
All five entry points call TrainEngine. No external training CLI is invoked.

![MACE training — ExtXYZ splits, MACE model, Best checkpoint, Export check](figures/train_1.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[ExtXYZ splits] --> B[Label and species checks]
    B --> C[ScaleShiftMACE or trusted eager foundation]
    C --> D[Energy and differentiable forces or stress]
    D --> E[Weighted batch loss and gradient update]
    E --> F[Validation and restart state]
    F --> G[Best eager and TorchScript artifacts]
    G --> H[Reload and parity tables]
```

</details>

Use `reference_energies = 'average'` to solve the least-squares composition
system $N E_0 \simeq E$ on training cells, or give a dictionary keyed by
atomic number or symbol. Fine-tuning uses `potential_path` with a trainable
model. Specify `foundation_head` for multi-head files. The selected head is
stored in the output. Shared trunk updates can affect other heads.

### Fine-tuning a MACE-MH-1 head

Set `foundation_head` to the exact checkpoint label, for example
`omat_pbe`, and `reference_energies = 'foundation'` to retain its atomic
references. This is the default reference policy for fine-tuning. For
standard scalar readouts, CANVAS optimizes just the selected head and
the shared network. It rescales the final projection by the square root
of the head count when mapping between single-head and multi-head weights.
Both exported models retain the full element basis and all head names.
Unselected readout weights stay fixed. Their predictions can still change
through the shared layers. Training uses only the supplied data.

For single-head comparison with MACE 0.3.16 use the same head, keep the full element
basis, disable multi-head replay and set batch sizes, optimizer, loss
weights, learning rate and clipping explicitly in both runs. Shuffled
Adam and AdamW use the batch policy below. The initial validation pass
precedes the first optimizer step and does not enter checkpoint selection.
When clipping is enabled, the frozen Bessel basis contributes to the
gradient norm as in the reference trainer. The restart stores its residual
gradient. Previous NumPy-shuffled fine-tune restart files are incompatible.
Start a fresh run from the trusted eager model to reuse those weights.

### Joint fine-tuning with local replay

Enable this mode only for a trainable MACE foundation model with scalar
readouts. All new heads start from the same selected source, including
its full atomic reference table, scale and shift. The eager and compiled
outputs contain `pt_head` for replay, any additional downstream heads and
`Default` for the primary task. Choose
`dataset_type = 'pt_head'` to evaluate replay explicitly. Inference without a
selection uses `Default`. The original foundation checkpoint remains separate.

Add these keys to the train section of a fine-tuning deck, alongside your
target `train_file` and `valid_file`. Keep all partitions separate. CANVAS
reads local files and does not fetch or construct replay labels.

```ini
foundation_head = 'omat_pbe'
reference_energies = 'foundation'
multiheads_finetuning = true
pt_train_file = 'pt_train.xyz'
pt_valid_file = 'pt_valid.xyz'
learning_rate = 1e-4
compute_stress = true
huber_delta = 0.01
```

Supply total energies in eV and Cartesian forces in eV/Å for all datasets.
With stress enabled, the target needs tensile-positive stress in eV/Å³.
A missing replay stress contributes zero to the stress numerator. The mean
still covers all nine components of every frame in the batch. Invalid
supplied tensors fail validation. Use the same label keys in both datasets.

Training concatenates replay and target frames before shuffling. Each graph
routes its own atoms to its head. The combined file sizes determine the
sampling ratio. A batch need not contain every head. The universal Huber loss
averages energy per atom over frames, forces over Cartesian components and
stress over tensor components. The force threshold is multiplied by 1, 0.7,
0.4 or 0.1 for reference force norms below 100, from 100 to below 200,
from 200 to below 300 or at least 300 eV/Å, respectively. Use explicit loss
weights and leave `config_weights` empty.

The loss table records mixed training loss, primary `ValidLoss` and separate
`pt_valid_loss`. Only primary validation drives scheduling and checkpoint
selection. Both replay files and the Huber threshold enter the restart
identity. For comparison with MACE 0.3.16, keep all foundation elements and
pass `--force_mh_ft_lr=True` to preserve explicit learning-rate and EMA
settings. See the SiC comparison (local archive `benchmark/validation_runs/mace_joint_replay_SiC_20261228/report.md`)
for the exact settings, software versions and held-out errors.

#### Multiple downstream heads

Keep the primary pair in `train_file` and `valid_file`. In the same train
section, add a mapping of named downstream data pairs. For example, the
SiC run (local archive `benchmark/validation_runs/mace_multi_target_SiC_20261228/report.md`) uses smaller-volume cells
for `LowV` and larger-volume cells for `Default`.

```ini
train_file = 'Default_train.xyz'
valid_file = 'Default_valid.xyz'
additional_heads = {"LowV": {"train_file": "LowV_train.xyz", "valid_file": "LowV_valid.xyz"}}
```

Use the same mapping as a JSON object or a Python dictionary. The files
resolve relative to the input deck, or the working directory for direct
Python calls. Specify each extra training and validation pair separately.
Use distinct identifier names. `Default`, `pt_head` and `pt` are reserved.
Each extra task inherits the source head's basis, scaling and atomic energies.
All downstream tasks use the same loss settings and require stress labels
when stress training is enabled.

The order is `pt_head`, the additional heads in declaration order, then
`Default`. Keep this order for restarts and comparisons. Each additional
head contributes a column such as `LowV_valid_loss`. The parity data and
optional `test_file` belong to `Default`. Select `dataset_type = 'LowV'`
explicitly to evaluate the extra head. CANVAS does not infer a head from
cell volume or composition. For continuous dynamics, choose a single
validated head for the entire trajectory.

### Scratch initialization and restart

New MACE fits use a residual first interaction. For training frame $s$ with
$N_s$ atoms, reference energies $E^0_Z$ and force labels in eV/Å, the shift
and scale of the per-atom interaction output are

$$
b = \frac{1}{S}\sum_s\frac{E_s-\sum_i E^0_{Z_{si}}}{N_s},
\qquad
a = \sqrt{\frac{\sum_{s,i,\alpha}F_{si\alpha}^2}{3\sum_s N_s}}.
$$

Only the training split enters these statistics. Zero force RMS uses unit
scale. Neighbor normalization averages the degree over atoms receiving
messages. A supplied foundation model retains its own layers and scaling.

For scratch Adam and AdamW the default settings are `amsgrad=True`,
`clip_grad=10.0` and `weight_decay=5e-7`. Decay applies to product weights
and selected interaction weights. Explicit values override these defaults.
For shuffled Adam and AdamW fits with at least one full batch,
the seeded Torch sampler follows MACE 0.3.16. It drops the incomplete
training batch after each shuffle. The first pass supplies the neighbor
statistics and the second supplies the shift and scale above. For example,
34 structures and `batch_size = 8` give four updates on 32 structures per
epoch. The two omitted structures can change each epoch. Set `batch_size`
to a divisor of the training count to use every frame. Ordered fits, sets
smaller than one batch and ScheduleFree retain the tail.

Without replay the squared loss for $B$ disconnected structures is

$$
L_B = \frac{w_E}{B}\sum_s c_s(\Delta E_s/N_s)^2
+ \frac{w_F}{3\sum_s N_s}\sum_s c_s\|\Delta F_s\|_F^2
+ \frac{w_\sigma}{9B}\sum_s c_s\|\Delta\sigma_s\|_F^2.
$$

The training multiplier $c_s$ comes from `config_weights` and defaults to
one. Validation uses one for every structure. A larger structure contributes
more force components at the same per-component error. The stress term
requires periodic cells and `compute_stress`. Batch memory grows with the
combined number of atoms and edges.

CANVAS reports the arithmetic mean of batch losses. Validation keeps all
structures in file order, including the last partial batch
(`valid_batch_size` defaults to 10). Keep this setting fixed when comparing
checkpoints. For single-head MACE 0.3.16, multiply its logged validation
loss by the number of validation structures divided by the number of
validation batches to obtain the same scale. Reported energy and force
RMSE use all structures and all force components, respectively.
`huber_delta` has no effect on this squared loss.

Use Adam or AdamW, optional plateau scheduling
and optional epoch-wise EMA. ScheduleFree needs its separate Python package.
With `ema = True`, validation uses a separate set of weights, initialized
from the seeded network. After epoch $t$, the update is
$\bar{w}_t = d\bar{w}_{t-1} + (1-d)w_t$, where $d$ is `ema_decay`
(default 0.99). Only the stateless spherical-harmonic kernel may be shared.
The restart stores both sets of weights.

Keep `*_mace.model` for further training, `*_mace_compiled.model` for
inference and `*_mace_restart.pt` for continuation. Increase `total_epochs`
and set `resume_calc = True` with the same prefix, inputs and settings.
Restart files from the earlier per-frame objective, the nonresidual architecture
and external optimizers are incompatible with the new training state. To reuse older
weights, fine-tune the trusted eager `.model` in a fresh output directory. See reproduction (local archive `benchmark/mace_native/README.md`).

## Fine-tune a local periodic checkpoint

![Checkpoint fine-tuning — Checkpoint, Labeled splits, Weight updates, Validation errors](figures/train_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Fine-tuning checks a local model and separates its training and validation frames before updating the weights.
    A["Read the local checkpoint and labeled structures"] --> B{"Architecture and species compatible?"}
    B -->|No| X["Stop and identify the incompatible inputs"]
    B -->|Yes| C["Load validation frames or split the dataset"]
    C --> D["Check the labels for the requested losses"]
    D --> E["Update weights on training frames"]
    E --> F["Evaluate errors on the validation split"]
    F --> G{"Continue training?"}
    G -->|Yes| E
    G -->|No| H["Save the selected checkpoint and validation metrics"]
```

</details>

Use `potential_type = nep`, `chgnet`, `sevennet`, `mattersim`, `orb` or `deepmd`.
The checked architectures are listed in the [potential guide](../potentials/README.md).
Provide two distinct labeled ExtXYZ files or omit `valid_file` to split one
multi-frame file. The example below takes one optimization step for a
single training frame. Use a fresh output directory.

```ini
[system]
task_type = train
[potential]
potential_type = chgnet
potential_path = Si.chgnet
compute_device = cpu
[train]
train_file = train.xyz
valid_file = valid.xyz
total_epochs = 1
batch_size = 1
learning_rate = 1e-5
compute_stress = True
output_dir = out
```

Run `canvas --run task.in`. For Python, pass the same flattened keys to
`TrainEngine(...).run()` without `task_type`. JSON and MCP use the same
sections. The route example (local archive `benchmark/phase7b_native/train_routes.py`)
also exercises direct CLI flags and an explicitly enabled MCP training task.

All frames require three periodic axes, total energy (eV) and Cartesian
forces (eV/Å). With `compute_stress`, supply symmetric tensile stress
(eV/Å³) or a virial in eV, converted as $\sigma=-W/V$. The frame loss is

$$
L=w_E(\Delta E/N)^2 + w_F\|\Delta F\|_F^2/(3N)
 + w_S\|\Delta\sigma\|_F^2/9 .
$$

The stress term is optional. Weights are `energy_weight`, `forces_weight`
and `stress_weight`. Gradients accumulate over frames before each Adam
or AdamW step. The lowest mean validation loss selects the checkpoint.
CANVAS reloads it and compares energy, force and stress before replacing
the output. The parity tables report energy per atom and stress in GPa.

Use tensor_dtype in the potential section or as a TrainEngine keyword.
Choose float32, float64 or auto. Automatic selection uses FP32 for MACE
training, FP64 for CPU NEP and the loaded precision for other models.
DeepMD requires compatible frozen weights. Keep precision unchanged when
resuming. For text NEP files, repeat the desired precision on deployment.
See precision and restart measurements (local archive `benchmark/d12/README.md`).
NEP4 supports scratch training. DeepMD, SevenNet, CHGNet, MatterSim and
ORB v2 support continued fine-tuning of a local checkpoint. Each completed
epoch atomically replaces `<prefix>_<backend>_restart.pt` in `output_dir`.
Keep the original model, training and validation data, settings and prefix.
Set `resume_calc = True` and increase `total_epochs` to the new total.
The restart restores model and optimizer state, shuffle order, NumPy and
CPU Torch random states, loss history and best validation weights. It
rejects changed input hashes or incompatible controls. The best inference
weights alone do not contain the optimizer trajectory. Float32 execution
can depend on TorchScript warm-up. See restart checks (local archive `benchmark/n31/README.md`).
MACE architecture controls are specific to MACE. DeepMD requires a differentiable, single-head TorchScript
`.pth` energy model with force and virial outputs. A frozen model may
lack trainable parameters. ORB requires the direct D3-XS-v2 architecture.
Use only trusted files. Smoke-test evidence (local archive `benchmark/phase7b_native/README.md`)
covers serialization and units, with no accuracy claim.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task train --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("train", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Model selection — Labeled frames, Candidate model, Model selection, Test errors](figures/train.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Partition labeled data] --> B[Fit on training frames]
    B --> C[Validate candidate checkpoint]
    C -->|Continue| B
    C -->|Stop| D[Select by validation]
    D --> E[Optional held-out test]
```

</details>

$$
\mathcal L=\sum_p w_p\mathcal L_p,\quad {\rm RMSE}=\sqrt{N^{-1}\sum_i(\hat y_i-y_i)^2}
$$

Property weights and normalization depend on the trainer. Compare energy per atom and Cartesian force errors with matching labels and units.

Keep related structures in one split. Verify force labels, elemental references, dataset hashes and held-out errors before deployment.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `canvas` | Prefix prepended to trained checkpoint models and training logs.  |
| `train_file` | str | `dataset.extxyz` | Path to target training Extended XYZ dataset file.  |
| `valid_file` | str | `none` | Explicit validation dataset (leave 'none' to enable auto_split).  |
| `auto_split` | bool | `True` | Automatically partition train_file into training and validation sets. [Active when valid_file='none'].  |
| `valid_fraction` | float | `0.15` | Fraction of dataset reserved for validation (0.0 < f < 1.0). [Active only when auto_split=True].  |
| `random_seed` | int | `42` | Pseudo-random number generator seed for reproducible dataset partitioning.  |
| `resume_calc` | bool | `False` | Resume interrupted training from the latest checkpoint model.  |
| `total_epochs` | int | `120` | Maximum optimization epochs for neural network potential training.  |
| `batch_size` | int | `8` | Mini-batch size per optimization step.  |
| `learning_rate` | float | `0.005` | Peak initial learning rate for the optimizer.  |
| `optimizer_type` | str | `adamw` | AdamW or Adam for NEP, or SNES for evolution. Schedulefree is MACE-specific. |
| `early_stopping_patience` | int | `25` | Early stopping tolerance epochs on validation loss plateaus.  |
| `energy_weight` | float | `10.0` | Objective loss weight for per-atom energy residuals.  |
| `forces_weight` | float | `200.0` | Objective loss weight for Cartesian force residuals.  |
| `compute_stress` | bool | `False` | Evaluate and fit Cauchy/virial stress tensors (False for isolated molecules).  |
| `stress_weight` | float | `10.0` | Objective loss weight for virial stress residuals. [Active only when compute_stress=True].  |
| `cutoff_radius` | float | `5.0` | Spatial graph atomic neighborhood cutoff radius in Angstroms.  |
| `interaction_layers` | int | `2` | Number of equivariant message passing interaction layers.  |
| `channel_width` | int | `64` | Hidden equivariant node and edge feature channel width.  |
| `max_harmonic_l` | int | `1` | Maximum spherical harmonic tensor degree (1: vectors, 2: quadrupole). 0 / 1 / 2 |
| `correlation_order` | int | `2` | Body-order expansion correlation (2: three-body, 3: four-body). 2 / 3 |
| `output_dir` | str | `./train_output` | Training output directory.  |
| `shuffle` | bool | `True` | Shuffle dataset frames before splitting.  |
| `energy_key` | str | `None` | Optional energy property name; null uses automatic detection.  |
| `forces_key` | str | `None` | Optional force property name; null uses automatic detection.  |
| `reference_energies` | str | `None` | MACE isolated-atom energies (e.g. average or a dictionary string); required for MACE scratch training. Fine-tuning defaults to foundation E0s when the training data do not supply isolated-atom references.  |
| `foundation_head` | str | `None` | Source head for a multihead MACE foundation model.  |
| `ema` | bool | `False` | Enable exponential moving averages.  |
| `ema_decay` | float | `None` | Optional exponential moving-average decay.  |
| `amsgrad` | bool | `None` | Enabled for MACE scratch Adam and AdamW by default.  |
| `weight_decay` | float | `None` | MACE scratch Adam/AdamW default 5e-7.  |
| `scheduler` | str | `None` | Optional MACE scheduler setting.  |
| `lr_factor` | float | `None` | Optional MACE lr factor setting.  |
| `scheduler_patience` | int | `None` | Optional MACE scheduler patience setting.  |
| `eval_interval` | int | `None` | Optional MACE eval interval setting.  |
| `clip_grad` | float | `None` | MACE scratch Adam/AdamW gradient norm limit defaults to 10.  |
| `huber_delta` | float | `None` | Optional MACE huber delta setting.  |
| `valid_batch_size` | int | `None` | MACE validation batch size (10 when omitted). Keeps the final partial batch.  |
| `radial_type` | str | `None` | Optional MACE radial type setting.  |
| `num_radial_basis` | int | `None` | Optional MACE num radial basis setting.  |

Shared controls are listed by `canvas --task train --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/16_train.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

## NEP4 training and continuation

Install the base package with its `nep` extra. In a fresh copy of
[train_nep](../../examples/train_nep/) run `canvas --run task.in`. The
sample uses four candidates and two generations for a quick CPU check.
For AdamW the following input suffices with the same files.

```ini
[system]
task_type = train
[potential]
potential_type = nep
compute_device = cpu
[train]
train_file = train.xyz
valid_file = valid.xyz
compute_stress = True
optimizer_type = adamw
total_epochs = 20
output_dir = adamw_out
```

Omit the model path to initialize from the training species. For fine-tuning
set `potential_path` in the potential section and omit architecture fields.
An explicitly missing model is an error. Supply 3D periodic ExtXYZ with
energy, Cartesian forces (`forces` or `force`) and optionally stress or
virial as described above. Keep a separate validation set. A multi-frame
file may also be split by the engine. Every validation species must be
represented by the model. Train with CPU float64 by default. CUDA float64
has a code path without hardware validation. Metal supports inference only.

Use the same train keys in JSON, MCP and Python, or CLI flags such as
`--train.population-size 4`. INI also accepts architecture fields grouped
under `[nep]`. JSON arrays map to Python lists. For example, in Python

```python
from canvas.train import TrainEngine

result = TrainEngine(
    potential_type="nep", train_file="train.xyz", valid_file="valid.xyz",
    optimizer_type="adamw", total_epochs=20, compute_stress=True,
    output_dir="python_out",
).run()
```

| Train control | Scratch default | Meaning |
|---|---|---|
| cutoff | [6, 4] | Radial and angular cutoff in Å |
| n_max | [4, 4] | Highest radial and angular orders |
| basis_size | [8, 8] | Highest Chebyshev basis orders |
| l_max | [4, 2, 1] | Degree 1–8, four-body 0/2 and five-body 0/1 |
| neurons | 50 | Hidden units per species |
| optimizer_type | adamw | adamw, adam or snes |
| population_size | 50 | Candidates in a SNES generation |
| population_batch | 4 | Simultaneous candidates, reduce to 1 for low memory |
| initial_sigma | 0.05 | Initial parameter standard deviation |
| generations | total_epochs | SNES target generation count, use one count only |

### Initialization and optimization

The seeded expansion coefficients and element networks follow the
[NEP4 inference layout](../potentials/README.md). For each raw descriptor
channel the scale is the reciprocal training range, without centering.
Ranges below or equal to $10^{-10}\max(1,|q_{min}|,|q_{max}|)$ use unit
scale. The fixed scales are saved in the text model. Least squares fits
the per-species offsets using atomic fractions and energy per atom,

$$
r=X^+ y,\qquad X_{sa}=N_{sa}/N_s,\quad y_s=E_s/N_s .
$$

The shared bias and one initially constant trainable hidden unit per
species encode the offsets in multicomponent systems. Rank-deficient
compositions give a minimum-norm initialization. Check `composition_rank`
before interpreting `reference_ev`. These values need not equal isolated
atom energies. Fine-tuning keeps the source scales and initialization.

By default Adam and AdamW use the frame objective above and differentiate through
forces. SNES ranks every candidate on the same mini-batch using that
objective. One generation uses one batch of frames, shuffled or cyclic.
For population size $P$, draw independent standard normal vectors
$z_i$ and evaluate $\theta_i=\mu+\sigma\odot z_i$. For ascending loss
rank $i=1,\ldots,P$, use

$$
a_i=\max(0,\log(P/2+1)-\log i),\quad u_i=a_i/\sum_j a_j-1/P,
$$
$$
\mu' = \mu+\sigma\odot\sum_i u_i z_i,\qquad
\sigma'=\operatorname{clip}\left(\sigma\odot
\exp\left[\frac{3+\log d}{10\sqrt d}\sum_i u_i(z_i^2-1)\right],
10^{-12},1\right).
$$

Here $d$ is the integer part of parameter count divided by species
count. Equal losses share average rank utility. Noise is replayed from
the same generator state to limit memory. The updated mean is validated.
The defaults are `snes_ranking = global` and `loss_type = mse`.
For an element-specific run, add the following keys to the SNES
example's train section. Supply a separate labeled test file.

```ini
loss_type = rmse
snes_ranking = element
lambda_1 = 1e-6
lambda_2 = 1e-6
test_file = test.xyz
early_stopping_patience = 25
```

For scratch runs, optional `reference_energies` accepts a complete mapping
in eV, e.g. `{'C': -4.0, 'Si': -5.0}` (illustrative values). Automatic
least squares uses a relative singular-value cutoff of $10^{-10}$.

For a batch of $B$ frames with $M=\sum_s N_s$ atoms, RMSE mode uses

$$
L=w_E\sqrt{\frac{1}{B}\sum_s(\Delta E_s/N_s)^2}
+w_F\sqrt{\frac{1}{3M}\sum_{si}\|\Delta F_{si}\|^2}
+w_W\sqrt{\frac{1}{6B}\sum_{sk}(\Delta W_{sk}/N_s)^2}.
$$

Here $W=-V\sigma$ in eV, with $k$ indexing xx, yy, zz, xy, yz, zx.
The weights are `energy_weight`, `forces_weight` and `stress_weight`.
The last term requires `compute_stress = True`. Retune weights when
changing objectives. For either objective, training adds
$\lambda_1\|\theta\|_1/d_p+\lambda_2\|\theta\|_2/\sqrt{d_p}$
for $d_p$ scored parameters. Both coefficients default to zero.
AdamW weight decay is separate. Validation and test exclude penalties.

Element ranking scores each central species' network and descriptor
parameters on frames containing it, including all forces in those frames.
Each local penalty uses that group's parameters. Absent groups stay fixed.
The shared bias uses the global score. These choices do not guarantee
identical optimization trajectories to GPUMD.

For Adam or AdamW, `scheduler = plateau` enables learning-rate reduction
with `lr_factor = 0.5` and `scheduler_patience = 5` by default.
Early stopping uses validation loss (default patience 25).
The restart stores optimizer state and metric history.
The optional test set is scored after selecting the best model.
Overlap checks use ordered coordinates and lattice rounded to ten decimal
places. Split correlated trajectories and symmetry equivalents yourself.
Separate energy (meV/atom), force (eV/Å) and optional stress (GPa, all
nine entries) RMSE PDFs show training and validation data only.

![NEP4 training — NEP4 scales, Parameters, Restart state, Best text model](figures/train_4.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Read and validate training and validation frames] --> B{Model supplied?}
    B -->|No| C[Initialize weights and calibrate on training data]
    B -->|Yes| D[Read NEP4 parameters and scales]
    C --> E[Restore restart state if requested]
    D --> E
    E --> F[Gradient epoch or SNES generation]
    F --> G[Validate and save restart state]
    G -->|Continue| F
    G -->|Stop| H[Reload best text model and verify predictions]
    H --> T[Evaluate optional test set]
    T --> I[Export metrics, tables and individual PDFs]
```

</details>

Keep the output directory and prefix fixed. Set `resume_calc = True` and
increase the total epoch or generation target. Keep the same data,
architecture, model, device and optimizer settings. The atomic
`<prefix>_restart.pt` contains the latest state, best parameters, frame
order, random streams and loss history. Use trusted local checkpoints.
The lowest validation loss selects `<prefix>_best.nep` for inference via
`potential_file`. Inspect the summary, loss and parity tables and PDFs.
CPU validation and limits (local archive `benchmark/nep_scratch/README.md`).

## Portable data controls

Add these keys to the train section for a single labeled ExtXYZ trajectory
collection. Omit valid_file and test_file for automatic three-way splitting.
Each frame in this example has both trajectory_id and config_type metadata.

```ini
check_dataset = True
check_duplicates = True
min_distance = 0.5
split_method = trajectory
valid_fraction = 0.2
test_fraction = 0.2
config_weights = {'bulk': 2.0, 'hot': 0.5}
streaming = True
```

![Data partitions and weights — Split frame groups, train one or more seeds and score a held-out test set if available.](figures/train_5.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[ExtXYZ blocks] --> B[Split by frame, class or trajectory]
    B --> C[Check labels, geometry, species and group coverage]
    C --> D[Weight training data only]
    D --> E[Fit each seed and select by validation]
    E --> F[Score held-out data]
    E --> G[Committee or independent validation]
```

</details>

The default legacy split preserves the previous shuffle and seed scheme.
Random splits shuffle frames, stratified splits reserve fractions within
each config_type and trajectory splits assign entire trajectory_id groups.
The remaining units train the model. Unequal trajectory lengths change
frame fractions. Custom methods require enough groups and reject duplicates.
The optional duplicate check wraps periodic fractional coordinates and
sorts species-position pairs at ten decimals in the same lattice.
Equivalent cells, rotations and correlated near-neighbors require separate
review. Keep related configurations in the same trajectory group.

The dataset report includes atom counts, classes, energy range (eV/atom),
largest force norm and unseen species. Choose min_distance in Å and
max_force in eV/Å for the system. Zero disables each threshold.
Concatenate datasets with different config_type tags for weighting.
For each squared residual the multiplier is $w_{config}$ before averaging
or taking a root. The count denominator stays fixed. Missing classes use
one. Validation and test metrics remain unweighted.

Native trainers accept config_weights and streaming. The indexed training
set retains file offsets and reads requested frames on demand. Validation
and held-out arrays, per-frame statistics and split indices still consume
memory. NEP streaming bypasses the geometry cache. Otherwise
geometry_cache_mb controls the array budget (64 MiB by default).
Native MACE accepts both options.
For NEP scratch training, ensemble_size above one trains successive seeds
on the same split and writes a model manifest. The returned TrainResult
describes the first member and lists all models in metadata. For MACE
use the existing active-learning committee trainer. Independent test_file
evaluation is available after best-model selection. Existing provider
dependencies still apply. See [validation](../validation/README.md).

### Network dependencies

For periodic CPU fine-tuning, install the corresponding CANVAS extra
(`chgnet`, `sevennet`, `mattersim` or `orb`) and provide a trusted local
checkpoint. Training uses the same native graph adapters as inference.
SevenNet checkpoint conversion uses the bundled version and utilities.
The inference checks (local archive `benchmark/noase/README.md`) do not measure
training accuracy or establish optimizer restart equivalence.

### Recovering a MACE export

If export failed after the final epoch, set `resume_calc = true` with the
same epoch count and output prefix. CANVAS checks the restart identity,
restores the best model and repeats export and validation without taking
another optimizer step. After moving a run, supply its exact saved train
and validation files explicitly with `auto_split = false`. Increasing the
epoch count continues training. A smaller count is rejected.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Use `diagnostic("train", vars(result))` on existing parity data.
Energy uses eV/atom, Cartesian force components eV/Å and stress GPa.
Convert external stresses before comparison. RMSE is
$\sqrt{\sum_i (y_i-\hat y_i)^2/n}$. Coverage requires a known expected
component count. In metadata, use disjoint train/test structure and
trajectory IDs, explicit energy origins and element lists. An unlabelled
quantity has no measured error. This inspection never calls an optimizer.

## Check partition isolation

Use `split_method=parent`, `strain_path`, `family` or `trajectory` with
`auto_split=true` and ExtXYZ scalar fields `parent_id`, `strain_path_id`,
`material_family` or `trajectory_id` respectively. Assign both signs of strain
to the same path. Keep each supplied ID globally consistent. The first three
modes enable `check_leakage=true`. Set it explicitly for other modes or
existing partitions. Check `<prefix>_leakage.json` before training. It includes
one-based frame numbers, source conflicts, missing fields and unresolved
matches. Missing source tags limit the claim to observed groups. Conflicts
or inconclusive structural matches stop training. The bounded structural
matcher uses $10^{-6}$ relative lattice and $10^{-5}$ Å site tolerances.
Cost can be quadratic in the number of frames.

```python
from canvas.train.holdout import leakage_report, holdout_errors

print(leakage_report({"train": "train.extxyz", "test": "test.extxyz"}))
print(holdout_errors([dict(head="PBE", domain="unseen",
    property="phase_energy_difference", unit="eV/atom",
    reference=-0.03, baseline=0.01, prediction=-0.02)]))
```

For independent labels use the same ordered energy difference, derivative
or response tensor axes, units and shapes in every comparison. Keep unseen
materials separate from original-task `replay`. The report groups component
RMSE and changes by property, domain, unit and head. Signed phase differences
also get ordering errors. Supply predictions from the frozen baseline and
candidate on the same structures. No training runs during this offline check.

### Energy residuals and pair fits

`canvas.train.pair_fit` accepts ordered tuples of (structure, total energy
in eV, Cartesian forces in eV/Å, symmetric tension-positive stress in
eV/Å³). Use None for missing labels. `residual_labels` evaluates a fixed
calculator on each exact high-level cell. Give high-minus-low per-element
reference shifts in eV and use the same shifts in `ResidualModel` for
restoration. Use a baseline that supports deep copying. Fit only after
splitting parent groups and selecting independent holdouts.

`fit_lj(rows, cutoff_a=3., scale_a=1.)` uses an exact two-column
representation of the energy-shifted LJ calculator. The columns scale
as repulsion and attraction amplitudes at the chosen reference length.
Choose weights in inverse squared label units. Property stencils are
linear combinations of total energies with explicit unit conversion
in the stencil. Gradients are with respect to the fitted amplitudes.
`deletion_influence` refits after omitting each group in turn and
reports the effect on one independent RMSE. See the
[pair example](../../examples/pair_fit/run.py).

For a single elemental SW or Tersoff table in metal units use
`fit_manybody(rows, template, family="sw", properties=...)` from the
same module. Select `family="tersoff"` for Tersoff. Supply positive
loss weights and the same linear property stencils as for LJ. The two
amplitudes are A and lambda for SW, A and B for Tersoff. All other
parameters stay fixed. Save `result["table"]` as a text file to reload
with the corresponding calculator. Inspect the condition number and
test on new geometries. Hard cutoffs and rank-deficient fits are rejected.

### Two-level training and transfer

`canvas.train.transfer.two_level_fit` takes disjoint low and high training
and evaluation frame lists. Low and high levels can use different training
structures. Supply separate method and zero-point identifiers, explicit
energy offsets and the LJ length scale and cutoff. Missing responses are
None. The returned low, residual and high-only fits have separate errors.
A positive effective LJ residual must be identifiable in this example.

`distill_lj` trains the same student on computed teacher labels, then
reports teacher and student errors separately on supplied reference rows.
`extend_references` fits only new elemental offsets with frozen interactions
and inherited atomic energies. The model must already accept all species.
Old, new, mixed and replay errors are listed independently. Mixed denotes
a combination of old and new species. Two new species together belong to
the new group. Inspect `species_rmse_ev_atom` for held-out combinations.

### Force projection

`canvas.train.transfer.project_beads(frame, groups, species)` uses a
complete disjoint zero-based atom partition. Each compact group is
unwrapped about its first atom before computing its mass center.
Bead forces are group totals. Fit with `fit_lj` and
`weights={"forces":1.}`. Bead names are structural placeholders.
Mass, pressure and time-scale transfer require separate validation.

Pass mapped force targets and independent state points to
`projected_fit(train, tests, groups, species, cutoff_a=..., scale_a=...)`.
Each entry in the tests dictionary supplies `atomistic` labeled frames,
`coarse` structures and two histories `pressure_ev_a3` and `temperature_k`.
For each history use a pair of vectors in reference and coarse order.
The output compares force RMSE, pooled pair distances and mean thermodynamic
shifts. It does not infer pressure or a dynamic time scale from mapped forces.

### Field-model comparison

`canvas.train.transfer.compare_field_runs` requires original, fine-tuned
and from-scratch records carrying one common holdout ID. Set the required
response keys explicitly. The comparator checks reported independence,
derivative verification and equal positive training budgets before
comparing RMSE. These records must originate from independently audited runs.

## Property targets for MACE

For a single training head, explicit training and validation files, and
`tensor_dtype = float64`, set `property_targets_file` in `[train]` to a JSON
list. The field is optional. Each row refers to zero-based positions in
the training frame sequence. Set a scale in the same unit as the label.
For instance, two composition- and cell-matched frames may define a
fixed saddle-minus-initial energy:

```json
[{"property":"barrier","frame":0,"saddle":1,
  "label":{"target":0.25,"unit":"eV","weight":1.0,"scale":0.1}}]
```

The caller must supply a verified saddle. For `elastic` replace `saddle`
with a Cartesian `axis` (0–2) and a dimensionless `step`. The target
is the clamped axial energy curvature $(E_++E_--2E_0)/(Vh^2)$ in GPa,
equivalent to the corresponding elastic constant at zero prestress.
For `gamma`, `step` is in Å and `target` lists the sorted $3N$ signed
squared frequencies in `THz^2`. Use the same masses and cell. Central
force differences give $H=-\partial F/\partial r$. Diagonalize the
symmetrized mass-weighted Hessian with the CANVAS frequency conversion.
Negative entries remain negative. Split labels at an unresolved
degeneracy are rejected.

Each batch adds $w\,\mathrm{mean}(((y-y_*)/s)^2)$ per property with
positive weight $w$ and scale $s$. A Gamma stencil adds $6N$ displaced
geometries per evaluation. The original validation objective remains
independent. Review the energy, force and stress errors after tuning.
The target file contributes to restart identity.

### Fitting energy curves, full stiffness, spectra and defects

Use the same `property_targets_file` list. Each record uses a **training**
frame index and the label object described above. Set training targets
from a consistent reference calculation. The two-site Si
fixture (local archive `benchmark/model-phase34/accept/properties.json`) contains
deliberately synthetic targets for testing the optimizer.

| property | Additional fields | Target and physical definition |
|---|---|---|
| `eos` | `volume_ratios` | Vector in `eV/atom`. Strictly increasing positive V/Vref samples with 1 inside the interval. Subtract the energy per atom at 1. Scale the three lattice vectors by the cube root of each ratio at fixed fractional coordinates. |
| `elastic_tensor` | `step` | Symmetric 6×6 matrix in `GPa`. For each engineering strain apply ±step at fixed fractional positions, differentiate tensile Cauchy stress, then average the tangent with its transpose. Order xx, yy, zz, yz, xz, xy. Off-diagonal deformation entries are half the engineering shear. Use a stress-free 3D reference for the conventional clamped-ion constants. |
| `phonon` | `step`, `qpoints`, `supercell` | Shape (Q, 3N) in `THz^2`. Enter each spectrum in ascending order with imaginary modes negative. Use fractional reciprocal rows q and an integer repetition vector or matrix S. Each q Sᵀ must be integral. Open axes require zero q and no repetition or mixing. |
| `defect` | `defect_frame`, `chemical_potentials` | Neutral formation energy in `eV` at fixed cell and PBC. Use a map of chemical potentials in eV per atom for the species whose counts change. The value `"bulk"` uses the same member's periodic monatomic host energy per atom. |
| `migration` | `images` | Two values in `eV`, forward then reverse. The initial `frame` is followed by the listed intermediate frames and final frame. Use the same cell, PBC and atom order. The largest image energy minus each endpoint defines the barriers. A tied maximum cannot define a unique derivative. |

For example, add a vacancy and a fixed migration path to a training set
where frame 2 is the host, 6 contains one vacancy and frames 5, 2, 7 are
three aligned images of a separate path.

```json
[
  {"property":"defect","frame":2,"defect_frame":6,
   "chemical_potentials":"bulk",
   "label":{"target":2.8,"unit":"eV","scale":2.0,"weight":1.0}},
  {"property":"migration","frame":5,"images":[2,7],
   "label":{"target":[0.12,0.10],"unit":"eV","scale":0.2,"weight":1.0}}
]
```

The path is fixed. Confirm a saddle independently before interpreting it
as a physical transition state. A phonon record requires 6N displaced
supercells per evaluation, regardless of the number of commensurate q
points. The fit uses the raw central force derivative without an acoustic
correction. Match that convention when preparing reference spectra.

Read `<prefix>_mace_properties.json` for the initial training-head and
best-epoch targets, predictions and dimensionless losses. The validation
comparison uses the original parent and the deployed model, at most the
first 500 validation frames. It reports meV/atom, eV/Å and GPa, with all
nine stress entries. Missing metrics are null. Scratch training has no
parent measurement. The ordinary validation loss still selects the epoch.
For uncertainty across members see [property propagation](../validation/README.md#automatic-property-uncertainty).

## Adaptive MACE training

Start with the Si fine-tuning fixture (local archive `benchmark/model-phase710/training/README.md`)
or an existing single-head MACE training request with explicit training and
validation files, `auto_split=false`, and `tensor_dtype="float64"`. The
following `train` fragment enables adaptive weighting and gradient projection
on the current objectives. Omit `adaptive_training` to keep the original
optimizer path.

```json
{
  "adaptive_training": {
    "balance": "gradnorm",
    "alpha": 1.5,
    "rate": 0.001,
    "pcgrad": true
  }
}
```

In `[train]` in an INI deck, set `adaptive_training` to the inner JSON object
on one line. The same mapping goes in the Python `TrainEngine` parameters,
a JSON or MCP training request, or the value of `--train.adaptive-training`.
Use the normal training controls for the base learning rate, gradient
clipping, validation interval and early stopping patience.

### Losses, conflicts and retention

The positive-weight energy, force and stress losses and each entry in
`property_targets_file` define separate objectives. The ordinary training
weights and physical scales still apply. Task gradients use all trainable
parameters. For fine-tuning, the fixed radial frequencies are excluded from
the adaptive gradient norm. Each gradient row has one component per
trainable scalar, so peak gradient storage scales with the product of task
count and trainable parameter count.

* `balance="fixed"` keeps task multipliers at one. With
  [GradNorm](https://proceedings.mlr.press/v80/chen18a.html), the multiplier
  update targets equalized relative training rates. For weighted gradient
  norm \(G_i=w_i\lVert\nabla L_i\rVert_2\) and loss ratio
  \(r_i=(L_i/L_i^0)/\operatorname{mean}_j(L_j/L_j^0)\), descend the absolute
  deviation from the detached goal \(\bar G r_i^\alpha\). Use the first
  positive loss for \(L_i^0\), skip zero-loss or zero-gradient rows, project
  the new weights onto positive values and renormalize to preserve their
  sum. Updated weights apply to the **next** batch. Defaults are
  `alpha=1.5` and `rate=0.001`.
* Negative pairwise gradient dot products flag conflicts. With
  [PCGrad](https://arxiv.org/abs/2001.06782) enabled, each gradient
  \(g_i\) traverses a seeded permutation of the original gradients. For
  negative overlap with \(g_j\), remove
  \((g_i\cdot g_j)g_j/\lVert g_j\rVert^2\). Sum the projected rows before
  the usual gradient clipping. The default is `pcgrad=false`.
* During fine-tuning, `freeze` lists exact parameter names or module prefixes
  such as `["node_embedding"]`. A positive `anchor_weight` penalizes the
  mean squared parameter change from the transferred initial model.
* Set `replay_frames` to distinct zero-based indices of historical examples
  already included in the training split. A positive `replay_weight` adds
  another supervised loss on these examples per update. A positive
  `distill_weight` instead or additionally matches the transferred initial
  model's energy, forces and, if enabled, stress on the same structures.
  The initial predictions are detached. Retention penalties have fixed
  weights and add their gradients after task projection. These settings
  cannot guarantee that previous performance will be retained. Check
  independent [retention probes](../active_learning/README.md#independent-checks-and-regression)
  before promoting a model.

### Automatic historical sampling

For an append-only training set, use the following alternative to
`replay_frames` in `adaptive_training`. The first four frames must be
historical training examples, followed by at least one new example.

```json
{"history_size": 4, "replay_ratio": "auto", "replay_weight": 0.25}
```

Only historical training indices enter the replay pool. The ordinary batch
continues to draw from the complete training set. The sampling ratio sizes
the **additional** batch. For H historical and N new examples, the default
square-root allocation is r = √H / (√H + √N). This heuristic moderates
differences in pool sizes. To control the extra cost explicitly, set
`replay_ratio` in (0, 1]. Each update takes min(H, ceil(r × batch_size))
examples from a seeded cyclic permutation, exhausting every index before
any repeats. The saved optimizer step count restores the cursor. The
supervision and distillation weights control loss strength independently
of the ratio. With distillation, initial teacher predictions are cached
once for the entire historical pool.

Sampling enables duplicate geometry and cross-split leakage audits.
Supply source group identifiers for stronger checks. Missing metadata
cannot exclude related structures. Review `replay_sampling` and
`steps[].replay_indices` in the adaptive report.

### Monitoring and recovery

Set `validation_targets` to a list with the same records and units as
`property_targets_file`. Here the frame indices address **validation**
frames only. The monitor rejects duplicate base geometries across the two
splits. Keep related configurations and all held-out test structures
separate when preparing the data. Monitor properties never contribute to
training gradients. Set `monitor="property"` to select the lowest sum of
scaled, weighted validation property losses and use it for plateau scheduling
and early stopping. The default `monitor="validation"` selects the ordinary
validation loss. Keep a test set independent of all these decisions.

Inspect `<prefix>_mace_adaptive.json`. It records per-update losses, task
multipliers, raw gradient norms, conflicting pairs and retention terms,
together with validation history, nondominated epochs and the selected
epoch. Pareto comparisons minimize both validation losses. Only the selected
epoch is exported as the best model. The original validation loss column
keeps its definition. Resume uses the saved multipliers, initial losses,
update index, optimizer and validation decisions. Keep the same parent,
splits, training targets and adaptive settings when resuming.

## Differentiable curves

Use the target generator's `fit` option to obtain frame-indexed records.
Phase differences are per atom, surface excess is per two faces in J/m²,
and signed slip energies are per plane area in mJ/m². A surface reference
must be stoichiometric with its bulk. Tensile curves project Cartesian
Cauchy stresses onto a periodic unit vector. Reduced-dimensional responses
use volume divided by periodic area or length to remove vacuum. The
in-plane basis starts along the first periodic row. Engineering shear uses
half the applied shear in each symmetric strain component.
