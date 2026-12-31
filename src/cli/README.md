# CANVAS command line and Python requests

For in-memory data analysis use [the registered tools](../analysis_tools/README.md)
and their [portable input files](../../examples/analysis_controls/README.md).

Start in a clean directory containing a periodic Ar structure named POSCAR.
Use a cell wider than twice the cutoff. This short example exercises the
interface. Choose and validate a potential for the actual material separately.

```sh
canvas --list-tasks
canvas --task single_point --help
canvas --task single_point --input-structure POSCAR --potential-type lj \
  --lj-cutoff 5.5 --validate-only
canvas --task single_point --input-structure POSCAR --potential-type lj \
  --lj-cutoff 5.5 --result-file result.json
```

## Five ways to submit one task

1. For INI, save the following as `task.in` and run `canvas --run task.in`.

   ```ini
   [system]
   task_type = single_point
   input_structure = POSCAR
   [potential]
   potential_type = lj
   lj_cutoff = 5.5
   ```

2. For direct CLI use the command above. Place `--task NAME` first. Use
   `--section.parameter` when names collide, for example
   `--system.output-prefix case01`. Hyphens and underscores are interchangeable
   in flag names. Use true or false for switches and shell-quoted JSON for
   lists and objects, for example `--supercell-matrix '[2,2,2]'` for phonons.
   Use `--task single_point,md` for an ordered calculation sequence with
   task-specific flags such as `--md.total-steps 20`. Training runs separately.
   For phonon and anharmonic tasks, both `--asr-mode` and `--asr-type` are
   accepted. In a sequence qualify the task, e.g. `--phonon.asr-mode none`
   and `--anharmonic.asr-mode iterative`. Use one spelling per parameter.
   `--anharmonic.s3-symmetrize false` disables IFC3 permutation averaging.
   See [the five transport examples](../../examples/anharmonic_transport/README.md).

3. For JSON, save the following as `task.json` and run
   `canvas --run task.json`.

   ```json
   {
     "schema_version": "1.0",
     "system": {"task_type": "single_point", "input_structure": "POSCAR"},
     "potential": {"potential_type": "lj", "lj_cutoff": 5.5}
   }
   ```

4. For MCP, start `canvas --mcp --root . --allow-execute --allow-operation single_point`
   through a stdio client. Pass the JSON object above as the `request` argument
   of `validate_request`, then `execute_request` with `workdir` set to `.`.
   The server enforces workspace, executable and operation permissions.
   Allow `calculation.sequence` explicitly for multi-task requests.
5. For Python, pass native values grouped by section.

   ```python
   from canvas.cli import run_task

   result = run_task(
       "single_point",
       system={"input_structure": "POSCAR"},
       potential={"potential_type": "lj", "lj_cutoff": 5.5},
   )
   print(result["data"]["tasks"][0]["scalars"]["energy"])
   ```

File requests resolve inputs relative to the request directory. Direct CLI
uses the working directory. Python accepts `base_dir`, `validate_only`,
`resume`, `result_data` and `result_file`. Validation and resume are mutually
exclusive. Use separate output directories for independent runs. Summary
receipts can reference NPZ data. Small calculation arrays can be requested
with `--result-data full` or `result_data="full"`.

## Offline analyses, workflow and active learning

Generate a starting deck with `canvas --template md.msd --format ini`.
An equivalent direct request is
`canvas --task md.msd --trajectories '["run.extxyz"]' --selection Na`.
Supply the correct frame spacing in fs for the trajectory.

```ini
[request]
name = md.msd
trajectories = ["run.extxyz"]
[analysis_params]
selection = "Na"
```

Start these decks with [request]. Use JSON for nested objects and arrays.
Use `canvas --template NAME` for the matching JSON form. The operation
selects the request version and discriminator automatically for direct CLI,
Python and [request] decks. Workflow transforms belong inside the nodes list.
Pass their input references and parameters through the enclosing workflow.

## Implementation and checks

![Request handling — Entry point, Task request, Input checks, Task status](figures/cli.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The five task interfaces resolve requests before validation or execution.
    A["Native INI deck"] --> B["Read calculation settings and paths"]
    C["Request INI or JSON"] --> D["Identify the operation"]
    E["Direct CLI flags or Python run_task"] --> D
    F["MCP tool request"] --> G["Check workspace and operation permissions"]
    G --> D
    B --> H["Check the task inputs"]
    D --> H
    H --> I{"Validation successful?"}
    I -->|No| X["Return the diagnostic"]
    I -->|Yes| J{"Validation only?"}
    J -->|Yes| K["Return validation status"]
    J -->|No| L["Run the selected operation and report its status"]
```

</details>

The five routes share the operation catalog and request executor. Calculation
input fields are projected from `calculation_sections()` in
`io/json_config.py`. That function assembles the global, potential, execution,
plot and task-local `ParamSpec` registries. The complete field set is exposed
by direct flags, Python section mappings, operation descriptions, JSON Schema
and MCP discovery. Templates use the registry and retain their task-specific
default presentation. The MD trajectory controls are declared in
`md/request.py` and consumed by both the native MD parser and request adapter.

For a new task parameter, declare its name, type, default, aliases,
description and path semantics in the task's schema. Implement its scientific
behavior in the existing resolver and engine. Do not add copies of that field
to CLI or MCP adapters. Shared preflight uses `validate_task_parameters()`
for the native resolver and choice checks. The native INI adapter preserves
legacy flat-deck coercion, implicit defaults and task-sequence semantics;
registered numeric and boolean values also receive type checks before
execution. JSON and Python request values retain strict native types.
The [execution section](../core/README.md#single-node-execution) also accepts
qualified CLI flags such as `--execution.num-workers 2`. Offline MD
analysis exposes separate resource settings from live integration.
For cross-route equivalence, explicitly supply physical parameters and
output settings.

Use the unified [CANVAS skill](../../.agents/skills/canvas-for-user/SKILL.md) and its
route-specific references. They discover the current schema at runtime. Run the registry and interface
regressions in `src/tests/test_cli_contract.py` and
`src/tests/test_schema_routes.py`. The development checkout also retains an analytic five-route verifier in
its local benchmark directory. The public [argon example](../../examples/single_point_Ar/README.md)
provides portable inputs for checking the installed package.

### Virtual environments on macOS

Start MCP with the installed environment's `canvas` command. Its worker
retains the interpreter launcher path so Python finds the same virtual
environment. The sandbox checks the resolved executable and keeps the
workspace and operation restrictions in effect. Check the selected package
with `python -I -c 'import canvas; print(canvas.__file__)'` before a run.

### Offline scientific diagnostics

After running `md.rdf`, `md.msd_fit` or `md.diffusion_diagnostics`, inspect
`data.scientific_diagnostic` in the receipt. Finite increasing bins do not
establish RDF normalization. Negative fitted diffusivities retain their signed
values and zero-based indices. A fit alone cannot identify a diffusive regime.
Campaign diagnostics check that committed, reserved and available labels
sum to the budget. Model acceptance remains a separate decision.

## Model actions

Use `canvas --model --help` to list actions. Place `--model ACTION` first,
then supply [validation options](../validation/README.md#mace-deployment-and-verification).
The earlier `canvas model ACTION` spelling remains available. Standalone task
commands that accept `--model FILE` still use it for the potential file.
For example, `canvas --model inspect` expands to
`canvas --task validation --model-action inspect`. Use qualified task
options where a name occurs in several sections.
