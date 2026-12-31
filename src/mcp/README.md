# Model Context Protocol

Start the installed CANVAS server from a stdio client with
`canvas --mcp --root .` in the intended workspace. Use
`list_operations` to check availability, `describe_operation` to inspect
a schema and `generate_call_template` to obtain a request. Execution is
disabled by default. The [single-point example](../cli/README.md) shows
the request shared with the other interfaces.

![MCP requests — Separate discovery and receipt lookup from authorized validation and execution.](figures/mcp_1.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The server separates discovery, validation, receipt lookup and authorized execution.
    A["Check tool arguments"] --> B{"Requested operation"}
    B -->|Discovery| C["Return catalog, schema or template"]
    B -->|Read result| D["Look up the receipt by run ID"]
    B -->|Validate or inspect workflow| E["Check paths and run the read-only worker"]
    B -->|Execute or resume| F{"Operation and workspace allowed?"}
    F -->|No| X["Reject the request"]
    F -->|Yes| G{"Request ID state"}
    G -->|Matching receipt| H["Return the saved result"]
    G -->|Conflict or interrupted run| X
    G -->|New| I{"Worker preflight successful?"}
    I -->|No| J["Return the diagnostic"]
    I -->|Yes| K["Record request identity and run the worker"]
    K --> L["Return the receipt and run ID"]
```

</details>

The [worker](sandbox.py) uses `/usr/bin/sandbox-exec` on macOS and
Bubblewrap on Linux, including WSL2. Launch the Linux server with a Linux
Python environment and a workspace on the Linux filesystem. The Python
runtime must be outside the workspace. Install `bwrap` in a system binary
directory or set `CANVAS_MCP_BWRAP` to a trusted absolute executable path in
the server's environment. Discovery reports whether the namespace probe
succeeded. Linux workers use isolated mount, process and network namespaces,
a read-only runtime and scratch storage. Validation mounts the workspace
read-only. Linux worker execution covers CPU computations. Native Windows
worker execution needs an isolation backend.

The `workdir` defaults to the workspace root. Keep referenced files within
that root and outside the reserved `.canvas-mcp` directory.

For a single permitted calculation, start the server with
`canvas --mcp --root . --allow-execute --allow-operation single_point`.
Use `validate_request` before `execute_request`. Training, active learning,
workflows and calculation sequences require explicit operation approval.
VASP requires an explicitly allowed operation and a server-approved
executable inside the workspace. See the direct execution notes below.

Use `workflow_status` or `workflow_summary` to inspect a workflow and
`resume_workflow` with the original workflow request to continue it.
For execution, a repeated `request_id` with the same request, directory
and resume flag can return the existing receipt. Inspect interrupted
requests before retrying. Pass the returned `run_id` to `read_result`
to retrieve the stored receipt.

## Discover, preflight and read numerical evidence

The following examples give the `name` and `arguments` of a `tools/call`
request in an initialized MCP session.

```json
{"name":"list_operations","arguments":{"query":"已有轨迹，检查锂扩散","input_kind":"trajectory","limit":5}}
```

Set `standalone_only` when the client can only run standalone operations. Use
`output_quantity` with a catalog tag such as `bulk_modulus`. Pass
`next_cursor` as `cursor` with the same filters to get the next page.
Descriptions identify what distinguishes similar candidates such as 3D RDF
and in-plane RDF.

```json
{"name":"generate_call_template","arguments":{"operation":"relax","compact":true}}
```

Fill `pending_inputs` before submitting a draft. The `plan` option supports
`supercell_relax`, `materials_properties`, and `trajectory_diffusion`. Plans
list dependencies, confirmation points and expected outputs. Where applicable,
the response includes a native workflow draft. The client must check the
required inputs and inspect the plan before any execution.

An offline `active_learning.campaign` can import archived labels with
campaign-only permission. It returns `waiting_for_training`, the verified
pending dataset, and the current reservation. Allow `active_learning.train`
as a separate startup operation to let the campaign train. A fresh request
ID after reconnecting reads the current campaign state. Reusing the original
request ID returns the previous receipt.

The `materials_properties` draft passes the relaxed structure to EOS, SOEC,
phonon and QHA. The QHA node waits for a positive phonon stability result
and computes new force constants at its sampled volumes. See the
[GaAs example](../../examples/workflow_GaAs/README.md) for a filled request.
The trajectory plan adds a client-managed Arrhenius step using a table of
calibrated diffusion estimates. Review the included temperature points,
phase, fit windows and independent repetitions before assembling that table.

Pass `explain: true` to `validate_request` to obtain its static checks,
effective parameters where available, and known work counts. The explanation
reports the inspected scope. For ExtXYZ it examines the first two available
frames per input. Use the full trajectory quality analysis before interpreting
diffusion. File identity and model inference are distinct checks. A model
file can pass static preflight while stress capability remains unknown.

For an authorized model check, pass `model_check: "load"` or
`model_check: "single_point"`. Both require startup permission for
`single_point`. Use local model files you trust. The load report includes
available MACE heads, effective head, checkpoint and runtime precision,
elements, model digest, cutoff and declared properties. The single-point
mode additionally evaluates energy and forces, and stress on periodic inputs
when supported. It uses one structure of up to 128 atoms, with a 180-second
worker timeout. The check uses the calculation's configured backend and
keeps model accuracy as an independent question.

After execution, pass `result_data: "detail"` to `read_result` to see
scientific checks and a catalog of registered numerical arrays. Use
`quantity` to look up a named result field with its unit and receipt pointer.
The plain `read_result` call retains its usual receipt format.

```json
{"name":"read_artifact","arguments":{"run_id":"RUN_ID","artifact_id":"result_arrays","array":"0_forces","axis":0,"start":0,"stop":2}}
```

Use the array key and checksum from the catalog. Read a half-open interval
along the selected axis, or omit `axis` for C-order flattening. Continue at
`next_start` and pass the returned `sha256` with each subsequent page.
An omitted `stop` gives the largest page within the element limit.
Pages allow up to 1024 values and 64 KiB of serialized result data.
Registered NPZ arrays are checked against the run receipt and are subject to
compressed and decompressed size limits.

Read existing workspace files without running a solver with
`read_trajectory` or `read_figure`.

```json
{"name":"read_trajectory","arguments":{"file":"md_trajectory.extxyz","start":0,"count":2,"atom_start":0,"atom_count":8}}
```

Frame and atom offsets are zero-based. Each trajectory response reports
the full-file scan, stable explicit `id` values when present, timing
anomalies, unchanged adjacent positions and variable cells. Coordinates and
cell vectors are Cartesian ångströms. Recorded times follow the CANVAS ExtXYZ
convention of femtoseconds. Verify the convention for externally produced
ExtXYZ files. The reader returns supplied coordinates without unwrapping.
Use `md.trajectory_quality` and diffusion diagnostics to interpret transport.

`read_figure` returns base64 PDF or PNG bytes with a MIME type, byte offsets
and a digest. Decode each page independently and concatenate its bytes.
Both readers accept workspace files up to 32 MiB and accept the returned
`sha256` to check later pages against the same file snapshot. Trajectory
responses are capped at 16 frames, 128 atom rows per frame and 64 KiB of
serialized data. Figure pages contain up to 32 KiB of decoded bytes.

## Launch MCP directly

```sh
python -m canvas.mcp --root /path/to/workspace
```

The standalone module and `canvas --mcp` expose the same stdio service and
startup permissions. MCP-specific discovery help, preflight presentation,
artifact reads and job management live in `canvas.mcp`. Both entry points
use the same native request validation and execution code.

## Submit a calculation and reconnect

Start with explicit execution permission for the intended operation, for
example `python -m canvas.mcp --root . --allow-execute --allow-operation md`.
After preparing the native request, send it as the `request` argument of
`execute_request` with `async: true` and a distinct `request_id`. Calculation tasks, sequences, workflow graphs, offline MD analysis, replot
and active-learning requests support background submission. The external
VASP launcher follows its synchronous route. Discovery exposes
`asynchronous` separately from execution permission. Each submission runs
the native preflight before receiving a run ID.
Use separate calculation directories for jobs that produce overlapping
output names. Calls without `async` still wait for the result.

```json
{"name":"run_status","arguments":{"run_id":"RUN_ID","verify_inputs":true}}
```

The run record persists in the workspace and is visible from a new stdio
connection. Status can be queued, running, succeeded, failed or interrupted.
Input verification compares the current files identified by preflight with
the submitted fingerprints. A repeated request ID refers to the original
run. If those files changed, assign a new request ID for a fresh run.
Use `read_result` after completion. The run state describes execution,
while result diagnostics describe convergence and other scientific checks.


Progress is reported at engine boundaries. MD reports integration steps,
relaxation reports maximum force and its threshold, and finite-displacement
phonons report the number of committed pairs. Phonon dispersion reports
processed path rows, and DOS reports its stage. Progress records also
retain the latest event for each completed stage.

Send `cancel_run` with the run ID and the current attempt. Cancellation
requires permission for the original operation. `cancel_requested` means a
stop is pending. The worker reports `cancelled` after acknowledging the
request at a safe boundary. MD commits its latest completed step, and
phonons retain committed displacement pairs. Relaxation closes its output
streams and retains completed output; the optimizer has no exact restart state.
An in-flight force evaluation can finish before the worker stops.

Use `resume_workflow` with the original request and `preview: true` to check
recovery in a read-only connection. The report lists verified cached results,
nodes that need computation and decisions deferred until an upstream result
exists. A reused attempt directory may contain a solver checkpoint. Its
compatibility is checked by the native solver during resume. Running the
actual resume re-evaluates fingerprints and artifacts under the workflow lock.


## Run history and recovery

Use `list_runs` to page run IDs and `read_run_log` to read bounded base64
byte ranges from a worker log. Decode chunks independently and advance to
`next_start`. A running log may grow between reads.

`cancel_run` requests a cooperative stop. Relaxation, MD and finite
displacement use native progress boundaries. In a sequence the dispatcher
can stop before the next calculation. A workflow drains active nodes,
persists their results, then stops with remaining nodes pending. Some
engines can finish the current calculation before they observe a stop.

`retry_run` accepts a fresh request ID and preserves a link to the original.
Retries require an unsuccessful terminal run and verified submitted files.
Use `resume: true` for workflow artifact reuse or an eligible MD or phonon
checkpoint. Native validation still decides whether the checkpoint can be
used. Keep dedicated output directories when starting independent requests.

## Batch planning, diagnostics and reports

`plan_batch` creates a native workflow across explicit structure files,
potential configurations and ordered parameter axes. It reports the
required number of nodes and returns a workflow only when `max_jobs`
covers that count. Run `validate_request` before requesting execution.
Choose the native `convergence` operation for a scalar stability target.
The preflight lists the planned grid, permitted settings and native trial
upper bound.

`read_result` detail includes available scientific diagnostics. Compare
two phonon receipts with `compare_phonons` and a tolerance in THz. Supply
results in the same fractional reciprocal basis and the same sampled
order. The operation compares ordered signed frequencies at each matched
point, carrying any changes in imaginary-mode count. It does not infer
polarization identity or unsampled-zone stability.

`report_result` accepts 1–16 saved run IDs. Outputs are structured JSON,
English or Chinese Markdown or HTML, and an English vector-text PDF
encoded as base64. The report includes source receipts and hashes, available
native diagnostics, run outcomes and provenance. Optional references give
the run ID, task index, field, numeric value, unit and source. Numerical
differences are reported when the recorded scalar and supplied reference
use exactly the same unit. Reuse the verified scientific PDFs alongside
the report where needed.

## Offline acceptance and evidence comparison

Operation discovery includes input kinds, result quantities and research
terms for each registered operation. Prefer an exact operation ID for
scripted requests. Plan steps list upstream references in `after`.
Explained preflight reports the nearest distinct pair for structures
with 2–512 atoms and lists inferred model requirements for workflow
calculation nodes. A distance is a measurement in Å. The preflight does
not infer a material-specific exclusion radius or probe deferred models.

Trajectory reads stream saved ExtXYZ files up to 512 MiB and preserve the
existing response bounds. Each request hashes and checks the complete
file. Pagination trades repeated scanning for bounded memory. Pass the
returned SHA-256 on the next page to detect changes. Figure and NPZ
limits are unchanged. Run history can be filtered by operation or status.
Use a separate working directory for independent write requests. One MCP
request at a time owns a given working directory, including a detached
worker. Configure output paths to avoid collisions across directories.

Use the read-only `assess_convergence` tool to apply the existing native
scalar plateau test to a supplied observation table. Specify observable,
unit, ordering, tolerances and minimum replicas. The caller establishes
sample independence. The output applies to the supplied window. Batch
planning lists duplicate rows and counts them against the requested limit.

Phonon comparison reports original zero-based row indices for changes in
instability, including gaps in the input paths. Use
`require_cartesian_match: true` to require matched recorded Cartesian
wavevectors in addition to matching fractional samples. Equivalent wavevectors
expressed with a reciprocal offset may still compare under the default
fractional convention. This check does not establish branch connectivity.

For report reference comparisons, optional `context` contains nonempty
`canvas` and `reference` mappings. Supply the measured phase, thermodynamic
conditions, normalization and sign convention where they affect
comparability. The report compares these mappings as provided and
converts supported like-basis units only when they match. Legacy reference
rows compare matching unit strings and the caller remains responsible for
physical comparability. Unavailable artifacts are counted. The PDF
report is in English and uses vector text.

[Example and acceptance](../../examples/mcp_c13_c20/README.md)

### Assess a model comparison or parameter scan

`compare_model_evidence` scores saved predictions against the same ordered
reference arrays. Report matching dataset fingerprints, units, coverage and
energy reference conventions. The tool uses the budgets and limits supplied
by the caller and leaves the selection to the caller. See the
[validation module](../validation/README.md#comparing-saved-model-predictions).

`assess_convergence` evaluates independent observations with the native
window criterion. Add `axes` for a Cartesian-product scan and pass
`stop_reason` when replaying a partial scan. This tool reads numerical
arguments, so it can be called with execution disabled. See the
[convergence module](../convergence/README.md#reviewing-saved-observations).

A potential load preflight reports `required_properties` alongside the
capabilities of the loaded model. When the request scans a task setting,
the requirements include those used by the nested task across its
declared settings.

## Plan a research request

Call `plan_research` with a question and, when available, `input_kind`
and `phase_dimension`. A combined bulk question covering elastic response
and thermal expansion produces a draft for relaxation, EOS, SOEC, phonons
and QHA. Fill the listed inputs and run `validate_request` with
`explain: true` to check concrete dependencies and resource counts.
The native QHA branch needs a stable phonon predicate and its own
volume-dependent force calculations. Ambiguous requests, missing RDF
dimensionality and exclusions require clarification. The planner uses
registered task vocabulary and returns a draft without launching jobs.

## Inspect historical results before reuse

Use `list_runs` with `operation`, `quantity` or `scientific_status`
to narrow history. `input_sha256` matches any file recorded by the original
preflight, such as a structure or potential file. Use `read_result` for
historical data and `inspect_reuse` before reusing it. The latter can also
take a proposed `request` and `workdir` to compare exact settings.
It checks the saved request, current inputs, package implementation,
numerical runtime and the receipt and output file digests. Native preflight
also detects newly resolved inputs. Older receipts remain available as
historical evidence when these provenance fields are missing.

Submitting the same completed request ID returns a verified result when
it is still reusable. A changed result requires a fresh request ID and
separate outputs. Use `resume_workflow` with `preview: true` to inspect
reuse, recomputation and deferral per node. Native checkpoint continuation
remains subject to the engine's own checks.

## Recover an asynchronous run

An asynchronous `execute_request` can set `max_walltime_s` and
`minimum_free_bytes`. Limits are checked at the worker's progress
boundaries, including startup. A stop can arrive after a costly
uninterruptible step. Use `run_status` and `read_run_log` after reconnecting,
and `retry_run` with a new request ID when a stopped run can be retried.
Retry limits inherit by default and can be replaced explicitly. Status
separates a resource stop, an explicit allocation or I/O error and an
interrupted worker.

For a separately submitted Slurm job, use `read_slurm_status` with a saved
`sacct -P -o JobID,JobName,State,Elapsed,ExitCode` table and exact job ID.
Supply the SHA-256 to pin the accounting snapshot. The tool returns the
scheduler state and exit code with `job_status`. Update the export yourself
to refresh the view. MCP run IDs and Slurm job IDs have separate namespaces.

The first successful `read_trajectory` validates an ExtXYZ and builds
a bounded in-memory frame index. Later pages on the same server seek to
requested frames when the open file's identity is unchanged. File changes
invalidate the index and a supplied prior SHA-256 rejects the changed
file. Reopening the MCP server rebuilds the index on demand.

## Audit archived active learning and prepare a publication report

Use `audit_campaign` with the original campaign request and the recorded
`campaign.json`. It requires explicit `single_point` permission because it
loads archived checkpoints and recomputes frozen validation and test errors in
the worker. It checks each decision, label source and retained parent
without training or publishing models. For a relocated archive, supply its
original absolute directory as `original_root` and keep its original layout
under the request directory. Keep the archive files unchanged.

Set `publication: true` on `report_result` to include available methods
and request parameters. Provide figure entries with `file` (PDF),
`data` (CANVAS plot archive), `style` and `caption`. The report records
the hashes of those files and the numerical sidecar. `references` may include
a nonnegative `uncertainty` in the reference units. A difference is withheld
when the supplied contexts disagree.

## Reviewing saved evidence

Call `read_result` with a workspace run ID and
`"result_data": "quality"`. Each returned task includes the recorded status,
scope, checks, input and model evidence, and follow-up advice. Missing
decisions remain `NOT_CHECKED`. The rule identifier used to read the receipt
is distinct from its recorded rule version. This query does not grant
execution rights. English research reports include diagnostic limits,
missing evidence and reference availability. Preserve source receipts and
the plot JSON, NPZ and PLOT.in with the vector PDF.

## Direct VASP execution

Start the server in a dedicated workspace. The operator supplies the binary
and PAW files locally. For the [Si example](../../examples/single_point_Si_vasp/README.md)
the server arguments are

~~~sh
python -m canvas.mcp --root . --allow-execute \
  --allow-operation single_point --vasp-executable vasp_std
~~~

For [Al elasticity](../../examples/soec_Al_vasp/README.md), authorize
`--allow-operation soec` or `--allow-operation tensile` explicitly.
Use synchronous requests and one rank. The worker checks the startup binary
path and digest. For workflows allow `workflow` and each VASP task explicitly.
For a live campaign allow `active_learning.campaign`, `active_learning.train`
and `active_learning.label-vasp`. Validation alone does not authorize execution.

On Linux/WSL2 the Bubblewrap worker can mount the operator's colon-separated
`CANVAS_MCP_VASP_LIBS` directories read-only. Use absolute paths to the
trusted compiler, MPI and math runtime `lib` or `lib64` directories outside
the workspace. Set this variable on the server, never in a client request.
The server and worker must import the same installed CANVAS package.

## Thermal transport and model checks

Use the registered `atomistic` request with `method = hnemd` or `nemd`.
Preflight for HNEMD requires a native heat-current evaluator. An MD
heat request also checks the selected bulk, mixture or sheet response.
Use the `validation` task's `model_action` for model management under
the same file and execution policy. Model files must be trusted and
available to the worker. See [deployment](../validation/README.md#mace-deployment-and-verification).

### Active-learning approvals

Use `execute_request` for `active_learning.split`,
`active_learning.reliability` and `active_learning.campaign`.
Production also requires the underlying task permission (`neb` for both
band variants). Training and live VASP retain separate approvals. Live
labeling requires an explicitly approved executable and synchronous MCP
execution. See the [campaign protocol](../active_learning/README.md#risk-triggered-production).

For a risk-triggered production campaign, explicitly allow
`active_learning.campaign` and the underlying calculation, for example
`--allow-operation eos`. Approve training separately with
`--allow-operation active_learning.train` if required. A scan may stop at
`waiting_for_labels`. The server does not grant external VASP access through
the calculation approval.
