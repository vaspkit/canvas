# CANVAS MCP

Use an installed MCP client with stdio transport and the CANVAS executable
from the intended Python environment. Start in an existing calculation
workspace with `canvas --mcp --root .`. Execution is disabled by default.
For authorized Ar single-point calculations, start with
`canvas --mcp --root . --allow-execute --allow-operation single_point`.
MCP workers use sandbox-exec on macOS and Bubblewrap on Linux and WSL2.
Check `filesystem_sandbox` and `execute_allowed` before submitting work.
For a trusted local checkpoint and an authorized single point, pass
`model_check: "load"` to inspect the effective model or `"single_point"`
to try the evaluator on the supplied structure. The default is static.
Use `read_trajectory` for saved ExtXYZ frames and `read_figure` for saved
PDF or PNG bytes. Pass the reported SHA-256 when requesting further pages.
See the MCP guide (CANVAS repository: `src/mcp/README.md`) for worker requirements.

1. Initialize the session, send the initialized notification and call
   `tools/list`. Use the returned tool schemas.
2. Call `list_operations` and inspect `standalone`, `execute_allowed` and
   `filesystem_sandbox`. A workflow transform is an embedded node.
3. Call `describe_operation` with `operation` and `include_schema: true`.
   Generate a template with `generate_call_template` and `format: "mcp"`.
   Fill the request using the registered JSON fields and user settings.
4. Call `validate_request` with the request and relative `workdir`. The directory
   must exist inside the approved root; input and output paths remain within
   the workspace. Avoid the reserved `.canvas-mcp` state directory.
5. After successful preflight and authorization, call `execute_request`.
   Save its `run_id` and a stable request ID. Reuse the ID only for the exact
   same request and working directory; inspect interrupted executions before
   retrying. Read the persisted receipt with `read_result`.
6. Inspect JSON-RPC errors, tool `isError`, structured status, result values,
   units and artifact paths. Workflows expose `workflow_status`,
   `workflow_summary` and `resume_workflow`.

Example arguments for `execute_request`, with a 15 Å cubic Ar pair separated
by 3.75 Å saved as `initial.POSCAR` in the workspace:

```json
{
  "request": {
    "schema_version": "1.0",
    "system": {"task_type": "single_point", "input_structure": "initial.POSCAR"},
    "potential": {
      "potential_type": "lj", "lj_epsilon": 0.01032,
      "lj_sigma": 3.405, "lj_cutoff": 5.5
    },
    "execution": {"cpu_threads": 1},
    "single_point": {}
  },
  "workdir": ".",
  "request_id": "argon-single-point"
}
```

For preflight omit request_id. Expected energy is approximately
−0.00797598931031 eV. Use the returned summary and array artifacts, not
invented values. Training, compound requests and external VASP labeling
have additional execution permissions and input requirements. Check
availability and user authorization for each scientific operation.

## Discover and check before execution

Use `list_operations` with `query`, `input_kind` and `output_quantity` when a
task ID is uncertain. Read the candidate notes before choosing between
related operations. Use `generate_call_template` with `compact: true` for
a draft and fill its pending inputs. For multi-step requests, the optional
`plan` argument accepts `materials_properties`, `supercell_relax` or
`trajectory_diffusion`. Review dependencies and supply the chosen model.
The `materials_properties` draft includes a native QHA node guarded by
`phonon_result.is_dynamically_stable`. Use the relaxed structure as QHA
input and preserve the per-volume phonon stability checks.
The `trajectory_diffusion` plan includes an Arrhenius hand-off. Assemble its
temperature table from comparable diffusion fits and retain excluded inputs
and their reasons.

For a label-only campaign, allow `active_learning.campaign` and use archived
or supplied labels. Read `labels_reserved`, `labels_used` and
`pending_dataset` in the receipt. A campaign at `waiting_for_training`
requires separate `active_learning.train` approval. After authorization,
resume with the same configuration and a fresh request ID.

Pass `explain: true` to `validate_request` and inspect each check's state.
Static file checks give limited evidence about model capabilities. Verify
the selected model's stress for variable-cell work. Confirm trajectory time
units and the fit window before reporting diffusion from existing data.

Use `read_result` with `result_data: "detail"` to inspect scientific checks and
registered arrays. Read arrays by `run_id`, `artifact_id` and array key with
`read_artifact`. Use half-open pages and retain the returned checksum across
pages. Cite the receipt field, units and observed scientific status in the
report. For a phonon path, report the available minimum, its wavevector and
its scope. For unresolved coexistence, retain the diagnostics and leave
the melting temperature unresolved.

See the MCP tool reference (CANVAS repository: `src/mcp/README.md`) for request examples.

Use `python -m canvas.mcp --root .` as the standalone launcher. For authorized
`single_point`, `relax`, `md` or `phonon` calculations, set `async: true`
and a stable `request_id` to return after preflight. On a later connection,
query the original `run_id` with `run_status`. If input verification reports
changes, use a new request ID for the changed calculation. Read the terminal
receipt before interpreting the scientific result.

## Batch work and evidence

Use `plan_batch` for an explicit grid and `convergence` for an observable
with a numeric tolerance. Ask for the preflight resource count before
submitting a new batch. Check authorization and the user's budget.
Use `list_runs`, `run_status` and `read_run_log` when reconnecting. Read the
existing receipt before starting or retrying a run. Use `retry_run` with a
fresh request ID, and request native resume only when recovery evidence exists.

Execution success, scientific convergence and model accuracy have
separate evidence. Read the native diagnostic and source arrays. Reports
can be generated from existing run IDs with `report_result` without
performing a new calculation.

Use `compare_model_evidence` on archived predictions and an independently
identified common reference set. Use `assess_convergence` to review saved
observations without executing the solver. Joint scans take ordered
secondary `axes`, and incomplete scans require the recorded `stop_reason`.

For a supported research question, use `plan_research` and fill the
pending inputs before validation. Use `inspect_reuse` with the saved
run ID to confirm input and artifact fingerprints. For workflows,
preview node decisions through `resume_workflow` before resuming.
After reconnecting, read `run_status` before retrying a job. Use archived
Slurm accounting with `read_slurm_status` when a job was submitted
separately from the MCP server.

Use `audit_campaign` with explicit static inference permission to check
archived committee decisions. For publication reports, provide saved
figure, numerical archive and style files to `report_result`. Keep the
reference condition and uncertainty separate from the model result.

## Grand-canonical sampling

Submit the example task.json to `validate_request` then `execute_request` with mc allowed.
See the GCMC examples (CANVAS repository: `examples/gcmc_Ar/README.md`).
Use one of `activity_a3_inv` and `reservoir_mu_ev`. Keep SGCMC settings separate.
For a pressure scan (CANVAS repository: `examples/gcmc_Ar/pressure/task.json`), use
`pressures` instead of either reservoir map. Supply `guest_species` or
`feed_mole_fractions`. See Pd–H (CANVAS repository: `examples/gcmc_PdH/README.md`)
for the standard-state convention.
