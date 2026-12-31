# CANVAS JSON workflows

Formal workflows use `workflow_version = "1.0"` in JSON. Ordinary single-task
JSON and the native `task_type = relax, md` serial task.in syntax remain valid.
The workflow layer does not change scientific engine signatures or formulas.

```sh
canvas template -t workflow -o workflow.json
canvas workflow.json --check
canvas workflow.json
canvas workflow.json --resume
python -m canvas.workflow workflow.json
```

The generated template requires a local POSCAR. It explicitly selects the native
Lennard-Jones potential and does not download model weights. For a complete input
set, see `examples/workflow_Ar/`. CLI execution returns 1 if any node failed or
was blocked; detailed errors and native logs remain in the output directory.

## Definition

The root fields are `workflow_version`, `workflow_name`, `output_directory`,
`max_workers`, `cpu_budget`, `failure_policy`, `defaults`, `inputs`, `nodes`, and
`outputs`. Unknown fields and duplicate JSON keys are rejected. Node order in
the JSON list is not execution order; output references determine dependencies.
IDs start with a letter and contain letters, digits, underscores or hyphens.
Dots separate node IDs from public port names and are not allowed inside IDs.

```json
{
  "workflow_version": "1.0",
  "max_workers": 2,
  "cpu_budget": 2,
  "output_directory": "./results",
  "defaults": {
    "potential": {
      "potential_type": "mace",
      "potential_file": "./model.model",
      "compute_device": "cpu",
      "tensor_dtype": "float64"
    },
    "resources": {"cpu_cores": 1},
    "task_parameters": {"relax": {"force_tol": 0.001}}
  },
  "inputs": {"structure": {"file": "POSCAR", "pbc_dimension": 3}},
  "nodes": [
    {
      "id": "relax",
      "task_type": "relax",
      "inputs": {"structure": "@inputs.structure"},
      "parameters": {"relax_mode": "both"}
    },
    {
      "id": "phonon",
      "task_type": "phonon",
      "inputs": {"structure": "@relax.structure"},
      "parameters": {"supercell_matrix": [3, 3, 3]}
    },
    {
      "id": "elastic",
      "task_type": "soec",
      "inputs": {"structure": "@relax.structure"}
    }
  ],
  "outputs": {"structure": "@relax.structure"}
}
```

`defaults.potential`, `defaults.plot`, and per-task `defaults.task_parameters`
are overridden by node settings, then resolved by the existing native task
schemas. Paths are relative to the file declaring them, including inherited
paths crossing subworkflow files. Existing task parameters belong in the
node's `parameters`; potential and plot settings have their own sections.
Simulation inputs use named ports, not `parameters.input_structure`.

## Input references and structural state

- `"@relax.structure"` refers to a named output of another node.
- `"@inputs.structure"` refers to a declared workflow input.
- `{"file": "initial.POSCAR", "pbc_dimension": 2}` reads an input structure.
  A bare filename string is shorthand for `{"file": "..."}`. POSCAR does not
  store PBC, so declare its dimensionality explicitly for slabs and wires.
- `{"type": "structure"}` declares a required subworkflow/Python input.
- `{"artifact_file": "outputs.json", "output": "structure", "sha256": "..."}`
  binds to a fixed, verified output of a separately executed workflow. Obtain
  its checksum from the producer's workflow_state.json.

Structures are copied at every boundary. Snapshots preserve lattice, coordinates,
species, PBC dimension, selective constraints, site properties, nested metadata,
velocities in native CANVAS units, and stable workflow atom IDs. No calculator
objects are transferred. Structure mutations cannot modify another branch.

`velocity_policy` is `clear` by default for calculation nodes and `preserve`
for edits/composites. `preserve` keeps the supplied velocity array. `initialize`
requires MD at positive temperature and clears incoming velocities so the native
MD initializer applies its configured temperature/seed. MD-to-MD inheritance
starts a new stage; it is not a full thermostat/barostat/RNG-state continuation.
A verified native MD engine checkpoint is not currently exposed as a data port.

Relaxation nodes default to `require_convergence: true`. A nonconverged result
fails the node and blocks consumers. Set false explicitly only when intentionally
examining a nonconverged geometry. A completed calculation is not an assertion
of physical stability or research convergence.

## Node types and typed outputs

`node_type` defaults to `calculation`. Each calculation node runs exactly one
canonical task. Repeated tasks use distinct node IDs. Important public ports:

| Task | Structure/scientific outputs |
| --- | --- |
| relax | structure, energy, converged, relax_result |
| phonon | structure, force_constants, phonon_result |
| md | final_structure, trajectory, md_result |
| crystor | candidates, crystor_result |
| mc | final_structure, best_structure, mc_result (available native outputs only) |
| neb | transition_state, neb_result |
| other tasks | `<task>_result` numerical data |

Native result exports are portable dictionaries of supported fields, not a
reconstructed native Python result instance. Only structures and IFC2 have
explicit reconstructed scientific object types. Optional result ports can be
absent for a particular native algorithm; requesting an absent port fails with
an explicit message. Dynamic attributes are never searched to guess a geometry.

NEB takes `structure` and `final_structure`, both explicitly referenced. It
checks species, atom IDs and PBC. Phonon IFC2 can feed `unfolding` through its
`force_constants` input; that avoids recalculating IFC. `reference_primitive`
is an additional optional structure input for defect/host mapping. Supplying
`structure` with IFC requires exact reference geometry agreement. Other inputs,
such as feeding an IFC directly into QHA, are rejected rather than silently
ignored. Native QHA keeps its own volume/phonon workflow.

The optional Boolean `asr_applied` on a version 1.0 force-constants artifact
records whether acoustic sum-rule enforcement completed before export.
When absent, the reader preserves the legacy signed spectrum. When true,
the phonon solver independently checks rigid-translation residuals at Γ
against its existing assembly-roundoff bound. An excessive residual leaves
all signed frequencies intact. Reading an artifact never reapplies ASR.

## Structure transforms

Transform nodes declare `node_type: "transform"`, `operation_type`, `inputs`
and `parameters`. Supported operations:

| Operation | Parameters | Outputs |
| --- | --- | --- |
| make_supercell | supercell_matrix | structure, atom_mapping |
| remove_atoms | explicit selector fields | structure, atom_mapping |
| replace_species | selector fields, element | structure, atom_mapping |
| apply_strain | symmetric strain_tensor, affine_positions | structure, atom_mapping |
| set_constraints | selector fields, free_axes | structure, atom_mapping |
| translate | Cartesian translation in Angstrom | structure, atom_mapping |
| select_candidates | count | structures |

Atom selection reuses `core.selector`: select_atoms is 1-based. Edits require
one nonempty selection group. Supercell generation preserves source indices,
Bravais translations, constraints and per-atom properties and creates unique
image IDs. Nonperiodic axes cannot be replicated/mixed into periodic axes.
Replacement and strain with supplied velocities require an explicit clear policy.
`free_axes: "xy"` permits x/y motion; an empty string fixes all directions.
Candidate selection preserves the producer's order (Crystor energy ranking);
it does not compare energies across different chemical compositions.

## Subworkflows and collections

A `workflow` node specifies exactly one of `workflow_file` (JSON) or an inline
`workflow` object. Its `inputs` bind the child's declared inputs; its public
ports are exactly the child's `outputs`. Required child input declarations use
`{"type": "structure"}`. Concrete child file inputs can be left at their defaults.
Recursive file inclusion and nesting beyond 16 levels are rejected.

A map node runs one child instance per structure, collecting public outputs
in input order even when instances finish out of order:

```json
{
  "id": "evaluate",
  "node_type": "map",
  "resources": {"cpu_cores": 4},
  "inputs": {"items": "@search.candidates"},
  "item_input": "structure",
  "workflow_file": "evaluate_candidate.json"
}
```

`evaluate_candidate.json` declares `inputs.structure` and its own nodes/outputs.
`@evaluate.structure` then denotes a collection if the child's output named
structure is a single Structure. A consumer requiring one structure must first
select candidates or use another map. Empty collections produce empty outputs.

## Scheduling and recovery

![Dependency resolution — Reuse verified artifacts or run the node, then apply the failure policy.](figures/workflow.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Dependencies and verified artifacts determine which workflow nodes need execution.
    A["Validate node references and the dependency graph"] --> B["Resolve dependencies and check saved state"]
    B --> C{"Reusable completed node?"}
    C -->|Yes| D["Verify and reuse its outputs"]
    C -->|No| E["Schedule a ready node within CPU and device limits"]
    E --> F{"Task succeeded?"}
    F -->|Yes| G["Save outputs, fingerprints and checksums"]
    F -->|No| H["Block dependents or stop scheduling according to policy"]
    H --> I{"More eligible work?"}
    D --> I
    G --> I
    I -->|Yes| B
    I -->|No| J["Finish running tasks and return node status"]
```

</details>

Each worker is a spawned process with its own cwd, log, thread limit and task
files. `max_workers` bounds concurrent executable nodes. `cpu_budget` bounds
reserved calculation cores; a composite's `resources.cpu_cores` reserves the
entire child scheduler allocation. Map instances receive one share and execute
internally in sequence. Native intra-task `num_workers` is deliberately not
exposed here. The declared budget must fit the available CPU quota. Legacy
`quench_workers`, `window_workers` and `vibration_workers` share their
node's allocation. With four reserved cores and two task-specific workers
each worker receives two threads. An oversized pool fails preflight.
Non-CPU device names are reserved exclusively, preventing two branches from
sharing the same GPU calculator concurrently. Models live inside workers.

`continue_independent` blocks failed dependents while independent branches
continue. `stop` stops launching pending nodes; already running tasks finish.
Interrupting the coordinator terminates active process groups on POSIX systems.
The output directory lock currently uses POSIX file locking (macOS/Linux).

```text
results/
  workflow_state.json
  outputs.json
  jobs/<node>/<attempt>/
    resolved_node.json
    inputs.json
    run.log
    outputs.json
    error.json                # only on failure
    ...native engine files...
```

`--resume` reuses only succeeded nodes whose configuration, concrete inputs,
upstream fingerprints, model/input file contents, plot files, and installed
CANVAS source digest match. Outputs also need a valid checksum. Changes to a
branch invalidate affected descendants, while unaffected branches can be reused.
Changed attempts get new directories. Matching failed/interrupted attempts may
resume native checkpoints; workflow state and native checkpoints are separate.

State transitions are pending/ready/running/succeeded/failed/blocked/skipped/
interrupted. Resolved public outputs, input snapshots and source fingerprints
record provenance. Artifacts use versioned JSON with exact array-byte encoding;
no arbitrary Python classes or pickle payloads are loaded. Large trajectory
artifacts can be sizeable; native engine files remain available in each job.
Distributed/HPC scheduling, arbitrary conditional expressions and feedback loops
are outside this first implementation.

## Candidate-level recovery and ranking

Map nodes retain their strict failure behavior by default. To allow partial
success, declare the policy and minimum explicitly:

```json
{
  "id": "relax_candidates",
  "node_type": "map",
  "resources": {"cpu_cores": 4},
  "inputs": {"items": "@search.candidates"},
  "workflow_file": "relax_candidate.json",
  "candidate_output": "candidate",
  "on_item_failure": "continue",
  "min_successful_items": 1
}
```

The child exports `structure: @relax.structure` and
`candidate: @relax.candidate`. The candidate port is a typed, versioned result
of the actual native relaxation: final geometry, energy, enthalpy, per-atom
values, maximum force, stress residual, convergence, model identity, pressure,
boundaries and termination reason. Search-stage cached energies are replaced
with newly evaluated native values. No relaxation formulas are changed.

Each map exports `records` (a candidate-record collection), `statistics`, and
lists for its child outputs. Child output names records/statistics are reserved.
Only successful items appear in child-output lists; records retain every input,
its original order, stable ID, status, result, error and provenance path. Failed
optimizations can retain actual diagnostic metrics without exposing their
structure as a successful calculation output. Stable IDs allow summary rows
from different stages to be joined. Explicit duplicate IDs are rejected.

With continue, failed candidates do not prevent successful ones from reaching
selection. Fewer successes than min_successful_items still fails the map. Stop
remains the default; any failed item fails that map. Continue defaults to a
minimum of one; strict maps keep the previous empty-collection behavior.
A succeeded map can contain partial failures: inspect its statistics, not just
its top-level status. `--resume` retries failed items, reuses successful item
checkpoints and preserves the internal map directory when the batch changes.
Unchanged item IDs and inputs can be reused even after insertion/reordering.
Changing task parameters, model or source still invalidates affected items.

For supplied inputs rather than a structure search, `collect_structures` accepts
named structure input ports and emits `structures`; the input names become
candidate IDs. It is used in examples/workflow_candidates_Ar.

A filter transform consumes the explicit records:

```json
{
  "id": "select",
  "node_type": "transform",
  "operation_type": "filter_candidates",
  "inputs": {"candidates": "@relax_candidates.records"},
  "parameters": {
    "require_converged": true,
    "max_force_ev_per_angstrom": 0.001,
    "sort_by": "energy_per_atom_ev",
    "energy_window_ev_per_atom": 0.05,
    "max_candidates": 5,
    "deduplicate": true
  }
}
```

Outputs are structures, records (including exclusions), selected_records and
selected_count. Reasons distinguish execution failure, missing candidate output,
nonconvergence, force threshold, nonfinite metric, energy window, duplicate and
maximum count. Delta values are in eV/atom relative to the lowest eligible value
in each comparison group. Under nonzero pressure, sort_by must be
enthalpy_per_atom_ev and cells must be fully periodic. Vacuum-dependent slab
volumes are not accepted for pressure ranking. Nonhydrostatic-stress ranking
is rejected until a suitable thermodynamic potential is explicitly supported.

Different reduced compositions cannot be ranked together. With
`group_by_composition: true`, each formula gets its own independent ranking,
window and count limit. Within a group, model, target pressure, boundary
conditions and static-energy definition must match. No experimental chemical
potentials, phase equilibria or formation energies are inferred. Constraint
changes invalidate the geometry-bound candidate metrics.

Deduplication reuses the existing full crystal-cell/atomic matching algorithm,
with position_tolerance_angstrom=0.05 and strain_tolerance=0.03 by default.
The lower-energy representative is retained. An exhausted mapping
search budget is explicitly marked unresolved and does not merge structures.
Use mapping_search_limit to bound matching work. Input collections are not
mutated; metadata remains linked to its actual evaluated structure.

## Limited branch predicates

Nodes accept a declarative `when` predicate:

```json
"when": {"ref": "@select.selected_count", "op": "gt", "value": 0}
```

Operators are eq, ne, lt, le, gt, ge. An optional field selects dotted dictionary
keys from a named data output. Operands must be finite scalar values of compatible
types; strings and booleans support eq/ne only. Missing fields and nonfinite
scientific values are errors. No Python expressions or arbitrary function calls
are evaluated. Predicate references automatically add graph dependencies.

A false condition produces skipped/condition_false and dependent nodes become
skipped/skipped_dependency. These intentional skips do not fail unrelated
outputs. A required public output of a skipped node is unavailable and cannot
be silently substituted. Conditions do not override actual failed dependencies.

## Unified reports and live inspection

Each completed or interrupted run writes summary.json and summary.csv. They
contain node statuses, paths, scalar property results and candidate rows with
units embedded in quantity names. Candidate-report JSON/CSV files also live
inside map/filter attempts, including attempts that fail the minimum-success
policy. Missing or nonfinite diagnostic values are represented as null/empty,
never replaced with zero. Candidate coordinates remain in checked artifacts.

```sh
canvas workflow status workflow.json
canvas workflow status ./results --json
canvas workflow summary ./results
canvas workflow summary ./results --json
```

Inspection is read-only and does not load a potential. Status includes nested
nodes and mapped item states. `counts` counts nodes, including composite and
leaf nodes; `candidate_counts` separately counts items within each map so one
failed candidate is not confused with its several failed ancestor nodes.
The original workflow JSON, run directory or workflow_state.json can be used.

See examples/workflow_candidates_Ar for a small actually executed LJ workflow
with two converged candidates, one deliberately under-optimized candidate,
energy-window filtering and subsequent dynamics. The Si example adds native
Crystor search and phonon/elasticity stages; its coarse settings are templates
requiring scientific convergence checks.

## Native covalent potentials

A calculation node can use `"potential": {"potential_type": "sw", "potential_file": "Si.sw"}`
or the equivalent `tersoff` settings. Supply the table relative to the
workflow file. Use the CPU backend. Candidate identities include the model
digest. See [model assumptions](../potentials/README.md).

For MEAM supply both `potential_file` and `library_file`. Specify
`meam_elements` in library index order unless a matching parameter
header gives one unambiguous order. Both file digests and the resolved
mapping identify the potential.

## Bulk property screening

Use an ordered prefix of `screen_tasks = ["soec", "phonon", "qha"]` under
`[crystor]`. This requires relaxed atoms and cell, 3D periodicity and zero
target pressure. Incomplete searches or absent reference phases prevent
screening. The default is an empty task list.

![Bulk screening — Screen elastic stability, then optionally check the phonon path and run QHA for eligible cells.](figures/workflow_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  A[Rank by hull gap then formation enthalpy] --> B[SOEC]
  B -.->|Passed and requested| C[Phonon path screening]
  C -.->|Passed and requested| D[QHA]
  B -->|Fail| E[Record and stop this candidate]
  C -->|Fail| E
  D --> F[Record outcome]
```

</details>

`hull_limit_ev_atom` defaults to 0.05 eV/atom. The first `screen_limit`
eligible structures (default 1) proceed. Deferred candidates have no
inferred stability. Each stage uses the same relaxed starting geometry.

1. Require the elastic stability flag and min eig(C) > 0 GPa for the
   clamped-ion stiffness matrix.
2. Require finite frequencies and min ν ≥ -0.05 THz on the sampled path.
   This test cannot rule out instabilities elsewhere in the Brillouin zone.
3. Require successful QHA fits and finite positive V(T) and B_T(T) at
   each sampled temperature. The defaults span ±6% in volume and up to
   300 K (`screen_volume_range`, `screen_temp_max`).

Use `screen_supercell` and `screen_mesh` to converge the default 2×2×2
cell and 8×8×8 integration grid. Check the per-candidate files under
`properties/<name>/<stage>` and the combined `<prefix>_screening.json`.
When property tasks are requested the summary PDF is separate from
individual calculator plots. Matching completed checks may be reused.

## Optional machine learning potentials

Pass the [checkpoint settings](../potentials/README.md#optional-ml-checkpoints)
in the calculation node's potential section. Use a path relative to the
workflow file. Relaxed candidate records include the checkpoint digest.

## Structural dependencies and potential corrections

Task nodes share potential construction with standalone calculations.
Include both ZBL radii in angstroms only for a residual potential. Recheck
older workflow results that specified ZBL. The correction may have been
absent even if the radii appeared in the request.

Use named structure ports for branching. Serial calculations use the first
available declared structural output and block a dependent step after failed
relaxation. Inspect `_omitted_fields` in serialized node data for unsupported
fields and retain the original result artifacts.

## Reviewing saved evidence

To depend on the upstream numerical decision add the following
`when` object to a node downstream of a calculation named `relax`.

```json
{"when": {"ref": "@relax.relax_result", "field": "scientific_quality.status", "op": "eq", "value": "PASS"}}
```

For a narrower check use a field such as
`scientific_quality.checks.signed_modes.status` on the phonon result.
Missing quality fields do not satisfy a gate. The workflow records the
decision and skips the gated node. Independent branches remain eligible.
Leave out `when` for the original scheduling behavior. Review a blocked
branch before explicitly resuming, without changing physical thresholds.

## MACE screening and VASP refinement

[The Si workflows](../../examples/workflow_Si_mace_vasp/README.md) demonstrate
explicit potential replacement at a node, static checks and relaxation of
the same screened candidates, and two properties inherited from a refined cell.
Supply all four local paths to the VASP node or to its child graph defaults.
Allocate at least one CPU core per MPI rank. Candidate context includes
the electronic protocol hashes. Rank only converged candidates computed
with comparable settings. Keep the raw journals when resuming nested jobs.

## Budgeted analysis batches

[run_campaign](campaign.py) binds registered in-memory analysis requests,
excluding recursive batches. List-valued grid entries are separate trials,
expanded in sorted key order. Preflight checks parameter binding. Execution
counts misses against the budget, records exceptions and never caches failures.
Feed the returned archive back to finish deferred entries. Save the archive
between calls. For process-level recovery use the existing WorkflowEngine
checkpoint and the analyze transform.
[Example](../../examples/analysis_controls/run_campaign/README.md)

Use the [two-node verification workflow](../../examples/analysis_controls/verify_campaign/workflow.json)
to check the preceding batch without launching any producers twice. Connect
`@batch.result` to the verifier's `campaign` input. The report includes
every job, including failed and deferred entries. Workflow execution
success means that the report is available. Inspect `passed` and `counts`
before accepting the numerical results.
