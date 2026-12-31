# CANVAS examples

[Request index and paired Python/C++ examples](entry_points/README.md)

## Running examples from a fresh checkout

Start with [the Ar pair](single_point_Ar/README.md) or
[the Ar trajectory](md_Ar/README.md). Both use the built-in LJ potential.
The tutorial decks in each `manual/` directory use their local structures and
plot settings. Run from the directory containing the deck.

### Model prerequisites

Create `models/` at repository root. Download only the checkpoint named by
your input, verify its SHA-256 and retain its original head selection.

| File under models/ | Source | SHA-256 |
|---|---|---|
| `mace-mh-1.model` | [MACE-MH-1](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model) | `a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47` |
| `MACEField-MH-1.model` | [MACE-Field](https://github.com/mdi-group/mace-field/releases/tag/1.1.0) | `3e654f1cd043df8df68002f7d7eec626b3e9dce7763dedbbf3710188bff048d0` |
| `mace_model.model` | User-supplied historical checkpoint for legacy examples | For [AgI](md_pool_AgI/README.md) use `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` |

The legacy filename does not identify a public checkpoint. Replacing weights
can change the physics. The small committee and fine-tuning fixtures are
included with their examples. For provider-specific inputs see the
[external input hashes](entry_points/external-inputs.json) and the individual
case README. GPW requires the CP2K basis and pseudopotential files.

### Request preparation

Use `python -IB examples/entry_points/prepare.py` from the repository root
to list available requests. The preparer reads the installed parameter
registry. It stages one job at a time and records file identities and
dependencies without evaluating forces. The paired runner uses separate
directories for each route. See the evidence index (local archive `benchmark/scenarios/r6/README.md`)
for numerical coverage and limitations.

The table below lists selected calculation examples. Diamond and graphene
use phase names to distinguish carbon allotropes. Other folders use chemical
formulas; `train_CHO` names the C/H/O species present in its labelled dataset.

| Task | Example folders |
| --- | --- |
| anharmonic | [anharmonic_diamond](./anharmonic_diamond/README.md), [anharmonic_H2](./anharmonic_H2/README.md) |
| crystor | [crystor_Si](./crystor_Si/README.md), [crystor_MoS2](./crystor_MoS2/README.md) |
| eos | [eos_diamond](./eos_diamond/README.md), [eos_Al](./eos_Al/README.md) |
| gsfe | [gsfe_BN](./gsfe_BN/README.md), [gsfe_graphene](./gsfe_graphene/README.md) |
| mc | [mc_CuAu](./mc_CuAu/README.md), [mc_FeNi](./mc_FeNi/README.md) |
| md | [md_Ar](./md_Ar/README.md), [md_Si](./md_Si/README.md), [md_Al](./md_Al/README.md) |
| neb | [neb_NH3](./neb_NH3/README.md), [neb_H3](./neb_H3/README.md), [neb_GeSe · 2D SSNEB](./neb_GeSe/README.md) |
| phonon | [phonon_Si](./phonon_Si/README.md), [phonon_diamond](./phonon_diamond/README.md) |
| qha | [qha_Ar](./qha_Ar/README.md), [qha_Si](./qha_Si/README.md), [qha_Al](./qha_Al/README.md) |
| relax | [relax_Ga2O3](./relax_Ga2O3/README.md), [relax_Si](./relax_Si/README.md) |
| soec | [soec_diamond](./soec_diamond/README.md), [soec_graphene](./soec_graphene/README.md) |
| sscha | [sscha_Al](./sscha_Al/README.md), [sscha_Si](./sscha_Si/README.md) |
| tensile | [tensile_Al](./tensile_Al/README.md), [tensile_Si](./tensile_Si/README.md) |
| toec | [toec_diamond](./toec_diamond/README.md), [toec_C](./toec_C/README.md) |
| train | [train_CHO](./train_CHO/README.md), [train_H2](./train_H2/README.md), [train_field_ZnO](./train_field_ZnO/README.md), [train_field_joint_ZnO](./train_field_joint_ZnO/README.md), [train_field_transfer_ZnO](./train_field_transfer_ZnO/README.md) |
| unfolding | [unfolding_graphene](./unfolding_graphene/README.md), [unfolding_Al](./unfolding_Al/README.md) |

For GeSe, follow the [standalone three-route instructions](./neb_GeSe/README.md#run-one-route).
The following launcher options apply to examples using the shared adapter.

Shared-adapter cases supply `run.py`, `task.in`, `task.json` and
`reference.json`. See each README for the required structures, model weights,
training data and optional plot settings.

Run from an example folder:

```sh
python run.py --check
python run.py
python run.py --format input
python run.py --format json
python run.py --compare --output-dir ../../benchmark/comparison
```

Python execution uses the same native schemas and engines for all three formats.
The adapter passes relaxed geometries to later workflow jobs and runs training
without constructing a simulation potential. Use `run.py --format input` or
`run.py --format json` to run these decks in a dedicated output directory.
Multi-job phonon and NEB examples require the adapter.

Default outputs go to `benchmark/example_outputs/<case>/<format>/`, with
separate `python`, `input`, and `json` directories. `--output-dir` selects
an explicit run directory. `--compare` runs full workloads three times in
temporary directories and can retain numerical snapshots with `--output-dir`.
Manual chapters that use `protocol/task.in` run through
`python examples/run_protocol.py <case> <run-id>` from the project root.
See the benchmark index (local archive `benchmark/README.md`)
for the correspondence between input and result directories.

The ten small MACE tutorials use the archived MACE-MH-1 checkpoint with
`omol` for molecules and `omat_pbe` for solids. `train_H2` trains a
small MACE model from analytically labelled dimers. The older MACE decks
select the local `models/mace_model.model`; molecular
NH3 uses the `omol` head and bulk examples use `omat_pbe`. `md_Ar` uses the
analytic Lennard-Jones potential. `train_CHO` trains from scratch using supplied
isolated-atom reference energies. No implicit model downloads or potential
substitutions occur. `--model /absolute/path/to/model.model` and `--device cpu`
provide explicit overrides. Pair a replacement model with `--head <name>` to
select its head explicitly. For legacy single-head checkpoints, use
`--head none` to select the model's available head automatically.

Six cases have implemented experimental comparisons: EOS diamond, SOEC diamond,
SOEC graphene, phonon Si, QHA Si and QHA Al. Reference values, sources, units and
conditions are fixed in `reference.json`. Each run prints its comparison and
saves a separate table and PDF. Other cases declare `reference_kind` as
`validation_plan` and print **guidance**, not an executed certification or a
fabricated experimental comparison. Direct experimental comparisons for these
remaining workflows are not yet implemented.

Examples are starting points. Coarse sampling, short trajectories, stochastic
search budgets and training epochs do not establish research convergence.
Experimental disagreement must be reported without rescaling calculated values.
The MACE adapter normalizes partial-periodicity stress to the input-cell
volume. The earlier graphene value near 20 N/m came from an inconsistent
backend volume convention and is superseded by the corrected calculation.

Check all inputs without expensive calculations:

```sh
python verify_examples.py
python verify_examples.py --case md_Ar --compare
```

The default verification report goes under `benchmark/`. To regenerate managed
templates, run `generate_examples.py`. `_catalog.py` defines the experimental
cases and `_additional_catalog.json` defines the remaining task examples.
Regeneration requires the retained structure and training input files.

## Additional algorithm branches

- `phonon_diamond`: independent FD, stochastic TDEP and MD-based TDEP jobs.
- `md_Al`: Bussi/NHC/Langevin NVT, isotropic/anisotropic MTK NPT and
  flexible-cell NPH on the same orthogonal 32-atom cell.
- `mc_FeNi`: canonical swaps, SGCMC, parallel tempering, genetic optimization
  and exchange KMC. Chemical potentials and kinetic barriers are illustrative
  inputs; they have not been fitted to experimental phase equilibria or rates.
- `crystor_MoS2`: layer-group search with in-plane variable-cell relaxation.

Multi-job examples run all declared branches sequentially. Their workload can
exceed a single-task example. Each job has a separate output/checkpoint directory.
The TDEP, MC and MD demonstrations require sampling convergence before research
interpretation; their validation guidance does not assert experimental accuracy.

## Filename compatibility

Managed examples now use `task.in`, `task.json` and `plot.in`. The CANVAS CLI
still accepts explicit historical `INPUT.in` or `input.json` filenames.
Plot discovery selects `plot.in`, then `plot.json`, then historical `PLOT.in`.
Only one project plot file is read; the remaining settings inherit `~/.vaspkit`
and builtin defaults. An explicit `plot_config_file` overrides discovery.
The initial structure, reference data and scientific parameters are unchanged.

## Execution resources

Each job declares global execution defaults: `cpu_threads = none`,
`num_workers = 1`, and `inference_batch = 1`. These preserve serial evaluation
and the current parent CPU thread environment. A positive `cpu_threads` limits
numerical CPU thread pools during task execution, including CPU work used by
GPU runs.

Finite-displacement phonon jobs, QHA and unfolding can use multiple CPU force
workers. For example, try `cpu_threads=2`, `num_workers=2` if the machine has
sufficient CPU and memory capacity. Standard uncompiled MACE force models also
support `inference_batch` above one. Single-GPU runs require `num_workers=1`;
increase `inference_batch` according to device memory. This is force batching,
not concurrent MD timesteps or concurrent QHA volumes. Worker startup may make
small calculations slower. Templates do not claim an automatic speedup.

Keep `num_workers=1` and `inference_batch=1` for MD, MC, TDEP, structure search,
training and other currently unsupported branches. Unsupported non-default
settings fail explicitly. In a multi-job deck, edit each job's `execution`
object or `[job.<id>.execution]` section. For `phonon_diamond`, enable worker or
batch settings only for the FD job, leaving both TDEP jobs at one.

Programmatic users running process workers must use a guarded Python entry
point (`if __name__ == '__main__':`). The `run.py` example launchers already do.

## Formal dependency workflows

`workflow_Ar/` is an additional orchestration example, separate from the 32
calculation examples in catalog.json. Its formal JSON workflow runs relaxation,
then independent MD and structure-edit branches, with checksum-verified resume.
It also includes Python execution and an external-file subworkflow example.
Branched workflows provide Python and JSON only. Complete three-format serial
examples are listed below.
Use `canvas --run workflow.json --validate-only`, then `canvas --run workflow.json --resume` to
validate and execute/recover. Full format: `src/workflow/README.md`.

`workflow_candidates_Ar/` adds a cheap, controlled three-candidate batch. One
distorted candidate intentionally fails its one-update optimization budget;
successful candidates continue to fresh-energy filtering, geometric matching
and a short MD property branch. Resume retries failed candidates and reuses
unchanged successful ones. Native failed-relaxation metrics remain visible in
the JSON/CSV reports. This run tests orchestration, not transport convergence.

`workflow_candidates_Si/` connects Crystor search, stricter relaxation, candidate
filtering and phonon/elastic property calculations. It requires the existing
local MACE model. Search and sampling budgets are deliberately small and need
convergence checks before scientific interpretation. These two orchestration
examples are additional to the 32 native calculation examples in catalog.json.

[`workflow_GaAs`](workflow_GaAs/README.md) uses one relaxed zinc-blende cell
for EOS, elasticity, phonons and stability-gated QHA. Its real MCP SDK
verifier compares all five branches with independent task submissions.

[`mcp_c5_c6`](mcp_c5_c6/README.md) describes the offline MCP research
workflows, the recovered WSL2 trajectory, and the archived-label campaign.

Inspect a workflow without loading any potential or starting jobs:

```sh
canvas --workflow-status workflow_candidates_Ar/workflow.json
canvas --workflow-summary workflow_candidates_Ar/workflow.json --json
```

For the executable structure-edit tutorial, use
[workflow_Ar/edits.json](workflow_Ar/edits.json). The
[workflow tutorial](../manual/tutorials/workflow_practice.md) pairs each
operation with a running example and an observed result.

## Active learning with archived labels

The [Si examples](active_learning_Si/README.md) provide a fixed candidate
pool, a short exploration, a replay of the offline stages, and two campaign
budgets. The four-label example generates the six full requests for the
strategy comparison. Live VASP labeling has a separate request and requires
local VASP and POTCAR files.

## Small workflow tests

The following five additional examples use 32-atom periodic Ar cells and the
analytic LJ potential. No model file or download is needed. Each Python script
contains an independent CONFIG dictionary with the same settings as its JSON
definition. Complex topologies intentionally have no task.in approximation.

| Folder | Execution graph | Formats |
| --- | --- | --- |
| workflow_serial_md_Ar | relax -> MD | Python, JSON, task.in |
| workflow_serial_soec_Ar | relax -> SOEC | Python, JSON, task.in |
| workflow_parallel_md_Ar | relax -> (cold NVE / hot NVT in parallel) | Python, JSON |
| workflow_mixed_md_Ar | relax -> two MD/relax chains -> collection | Python, JSON |
| workflow_map_md_Ar | reference/expanded cells -> two relax/MD children | Python, JSON |

Each folder contains initial.POSCAR, PLOT.in and an English README. Only inputs
and documentation belong in examples. Results go to the separate benchmark
tree. The serial decks use native `task_type = relax, md` or `relax, soec` and
must be run from their own folder. Python and JSON use independent output
directories. Plot layout and native checkpoint formats can differ between the
formal coordinator and the native serial interface; scientific settings agree.

From examples/, check all configurations without executing calculations:

```sh
python verify_workflows.py
```

To execute Python/JSON and the available native serial versions, compare
scientific outputs, verify structure inheritance and exercise cached recovery:

```sh
python verify_workflows.py --compare
python verify_workflows.py --case workflow_serial_md_Ar --compare
```

`workflow_catalog.json` lists these smoke tests separately from the 32 native
calculation cases. Verification reports distinguish configuration checks from
actual numerical comparisons, and retain every run's logs under benchmark.
Eight MD steps and small strain sweeps are workflow tests, not converged
transport or elastic benchmarks.

[WSL2 MCP and five-entry Si test](mcp_c7_c8/README.md) covers runtime model preflight and reading saved results.

[Si batch, convergence and MCP recovery](mcp_c9_c12/README.md) exercises a budgeted native scan and saved-result reporting.

## Polar trajectories and domains

Start with [BaTiO3](temperature_scan_BaTiO3/README.md) or
[PbTiO3](temperature_scan_PbTiO3/README.md) for small fixed-cell MD,
stored-dipole replay and local Born analysis. Frozen periodic double
domains are available for [BaTiO3](local_polarization_BaTiO3/README.md)
and [PbTiO3](local_polarization_PbTiO3/README.md). See the
validation procedure (local archive `benchmark/polar/README.md`).

## Ferroelectric phase transitions and electrocaloric response

Start with the saved grids. Run `canvas task.in` in any of these folders.

| Material | Heating and cooling | Maxwell integration and field switching |
|---|---|---|
| BaTiO3 | [Thermal scan](phase_transition_BaTiO3/README.md) | [Electrocaloric response](electrocaloric_BaTiO3/README.md) |
| PbTiO3 | [Thermal scan](phase_transition_PbTiO3/README.md) | [Electrocaloric response](electrocaloric_PbTiO3/README.md) |

Each folder includes `sample.json` for a fresh MACE-Field calculation.
The short runs illustrate statistical limitations and initial transients.
See the analysis and independent checks (local archive `benchmark/validation_runs/phase_ec_rkHTJT0g/REPORT.md`).

### Run both modes from the same BaTiO3 structure

In `examples/phase_transition_BaTiO3/` use
`canvas --run workflow.json`. The [workflow](phase_transition_BaTiO3/workflow.json)
shares one POSCAR and reads separate thermal histories from this
directory and its `electrocaloric_BaTiO3` sibling. Keep both folders.
Inspect `joint/workflow_state.json` for the two result files.

## Neutral domain walls

Use the [BaTiO3](domain_wall_BaTiO3/README.md) and
[PbTiO3](domain_wall_PbTiO3/README.md) examples for the fixed-cell
180° reversal pair, coherent 90° twin and constrained CI path. Each
directory contains an independent four-node workflow and a deliberately
rejected twin-hop control.
