---
name: canvas-for-user
description: Help materials researchers use the installed CANVAS Python atomistic simulation package. Use CLI, INI, JSON, Python or MCP to discover operations, validate inputs, resume jobs and replay plots. Choose a calculation, prepare inputs, run authorized jobs, troubleshoot errors and interpret results. Use for CANVAS calculations and tutorials, not HTML canvas or source development.
---

# CANVAS for users

Make the first useful result easy to obtain. Answer in the user's language.
Start with one recommended route and a small working example. Read the
[quickstart](references/quickstart.md) for the bundled Ar pair and current
commands. Use the companion CANVAS manual (`manual/CANVAS-Manual.pdf` in the repository) for physical explanations.
Check commands against the installed release because older manuals use other
option names.

## Choose a task

1. Identify the quantity, material, dimensionality and available structure,
   model or trajectory. Reuse inputs the user identified. Ask only for
   missing choices that affect the result. Never choose an arbitrary potential
   for a real material or infer boundary conditions solely from vacuum.
2. Check `canvas --version`, `canvas --list-tasks` and
   `canvas --describe OPERATION`. Verify the actual interpreter if packages
   disagree. Use `canvas --help` for release-specific syntax. For existing
   trajectories prefer offline analysis. For existing plot archives prefer
   replotting without rerunning a solver.
3. Use an INI deck for a first calculation when supported, versioned JSON for
   automation, or a public Python API for scripting. Check module help before
   promising direct CLI flags. A workflow node belongs inside a workflow.
   Never assume that a listed operation supports every route.

## Select the interface

Read only the reference applicable to the user's requested route. MCP and
JSON are preferred for agent automation where supported. Use the CLI for
terminal execution, Python for programmatic access to scientific objects
and INI for researcher-edited decks.

| Interface | Read when |
| --- | --- |
| [MCP](references/mcp.md) | Discover tools or run authorized operations through an MCP client |
| [JSON](references/json.md) | Generate a machine-readable request or workflow |
| [CLI](references/cli.md) | Run direct flags, saved requests, or plot replay from a terminal |
| [Python](references/python.md) | Invoke tasks programmatically or consume scientific objects and arrays |
| [INI](references/ini.md) | Create or edit a human-readable calculation deck |

Use the installed operation registry for types, aliases and defaults.
Check `canvas --list-tasks --json`, `canvas --describe NAME --json` and
`canvas --schema NAME`, or use MCP discovery without terminal access.
All routes share the scientific engine. Set equivalent values explicitly
when comparing routes because INI retains historical defaults.

For off-lattice escape without a known final state, discover `akmc` and
read the [adaptive KMC notes](references/quickstart.md#akmc).
Use the reported physical termination reason and sampling diagnostics.

## Prepare and run

- For a standalone CLI check, use [prepare_argon.py](scripts/prepare_argon.py)
  as shown in the [README](README.md). The script refuses to replace a POSCAR.
- Follow the selected reference for preflight and resource checks.
  Resume supported jobs with their original inputs, compatible checkpoint
  and output directory. Keep validation and resume separate.

- Use a fresh user work directory and copy only the required example inputs.
  Keep the bundled examples unchanged. Use portable paths and unique output
  names. Check elements, PBC, model availability, units and estimated cost.
- Validate inputs before computation. Explain the method, expected files and
  critical parameters. Execute only within the requested scope. Never launch
  training, external labeling, long simulations or remote jobs implicitly.
- For MCP, discover operations and check execution permissions, validate the
  request, then use an authorized tool call. Keep paths inside the approved
  workspace. Preserve the request ID for retries of the same request.
  A disabled tool or unavailable sandbox is a capability limitation.
- On error, identify the first actionable cause and give the smallest safe
  correction. Preserve original data, logs and failed runs. Never silently
  replace a model, relax tolerances or erase unstable modes.

## Explain results

In a CANVAS checkout, consult `docs/user/OUTPUT_FORMATS.md` for result fields,
file layouts, units and companion files. Find other user guides through
`docs/user/README.md`. Plans in `docs/development/` describe development
work and cannot establish installed behavior. If the standalone skill has no
checkout, use the installed version's help, actual receipt and file headers.

Check the receipt status, result fields and referenced artifacts, including
NPZ arrays. Report the key value, units, normalization, convergence and location of the
result. Distinguish successful execution, convergence and physical accuracy.
Include warnings and one useful next check. Do not claim equilibrium from
a short run or independent verification from two interfaces to the same engine.
If a job was not run, label expected values as predictions or references.
