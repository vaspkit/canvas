# Formal Ar workflow

`workflow.json` runs LJ relaxation, then NVE dynamics and supercell construction
as independent branches. A vacancy edit depends on the supercell. Each node
has an isolated process, native engine checkpoint, log and immutable outputs.
The 32-atom cell and ten MD steps demonstrate orchestration, not converged
thermodynamics or experimental agreement.

```sh
canvas --run workflow.json --validate-only
canvas --run workflow.json
canvas --run workflow.json --resume
python run.py
canvas nested.json --validate-only
canvas nested.json
```

`run.py` executes the same JSON definition through `WorkflowEngine`.
`nested.json` calls `edit_child.json` as a subworkflow, then constructs a supercell.
Python and JSON write to separate subdirectories of
`benchmark/workflow_examples/workflow_Ar/`. The nested JSON example has its
own output directory under `benchmark/workflow_Ar_nested/`. No model checkpoint or download is required. The 5 Angstrom LJ cutoff is below
half the 10.5 Angstrom box length, avoiding minimum-image boundary ambiguity.

The original branched `workflow.json` example supplies Python and JSON only.
A complete equivalent
serial task list is provided separately in `../workflow_serial_md_Ar/task.in`.
The earlier partial task.in was removed to avoid suggesting that it represented
the parallel editing branch.

For batch candidate evaluation, use a map node with `inputs.items` referring
to `@search.candidates`, a child workflow declaring a structure input, and an
explicit CPU allocation. Each collection item executes an independent instance.
See `src/workflow/README.md` for the full format and recovery semantics.

## Three additional structural edits

From this directory, run canvas --run edits.json. It uses the same 32-atom
Ar input. In the output under benchmark/workflow_Ar_edits, substitute changes
only the first atom to Ne, and constrain restricts the first atom's z motion.
The collect node records three structures in input order. The take node
returns the first two candidate IDs, reference and substituted, in that
order. The example performs no potential evaluation on the Ne structure.

## Switch potentials inside a workflow

Use [switch.json](switch.json) or [switch.in](switch.in) to check how a
calculation and a nested workflow resolve potential defaults. Both read the
same [32-atom cell](initial.POSCAR). Choose one command per fresh directory
because both write to `switch_results/`.

~~~sh
canvas --run switch.json
canvas switch.in
~~~

The parent declares MACE with an inactive `lj_epsilon = 0.02064` eV. Every
actual evaluation uses LJ, so this example needs no MACE file. Switching the
backend discards the parent's potential settings. Within the LJ branch,
an omitted setting inherits the branch default and an explicit value wins.

| Output port | Effective ε (eV) | Total energy (eV per cell) |
| --- | ---: | ---: |
| `direct` | 0.01032 | −1.197559559389 |
| `same` | 0.01032 | −1.197559559389 |
| `half` | 0.00516 | −0.598779779695 |

The 10.5 Å cubic box contains 192 unique pairs within the 5 Å cutoff.
With σ = 3.405 Å and fixed positions, both the LJ energy and its cutoff
shift scale linearly with ε. Check the three energies in
`switch_results/outputs.json`. Forces, stress and virial must also scale
with ε. These values test backend selection and cell conventions.

Run `canvas --run switch.json --resume` after the first JSON run to reuse
the two completed nodes. For a comparison across both engines, see the
paired runner (external reference `../canvas++/examples/README.md`) and the
evidence index (local archive `benchmark/scenarios/r6/README.md`).
