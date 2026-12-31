# Review the archived materials panel

Use one command per fresh working copy with CANVAS installed.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --model benchmark --suite standard \
  --system.input-structure host.extxyz --system.lattice-dim 3D \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1.0 --potential.lj-cutoff 2.5 --validation.output-dir out
python -IBm canvas.mcp --root "$PWD" --allow-execute --allow-operation validation < request.jsonl
```

Read `out/materials-*/report.md`, the PDFs and `inputs.json`.
The archive contains 38 comparisons with their original criteria.
The diamond Γ optical mode misses its threshold and GeSe has no
decision limit. A label of `algorithm` on a geometry check provides
no evidence of material accuracy. No new inference is made for the
archived predictions. The common validation entry still requires the
host and potential sections. Named subsets include `geometry`, `pair`,
`phonon`, `mechanics`, `transport`, `migration` and `eos`.
Omit `suite` for the original live model timing command.

### Evaluate the loaded model

From this example directory run the following small checks in separate output
directories. Force and derivative units are eV/Å.

```bash
canvas --model benchmark --suite quick --system.input-structure host.extxyz \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1 --potential.lj-cutoff 2.5 --validation.output-dir quick
canvas --model benchmark --suite standard --live --system.input-structure host.extxyz \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1 --potential.lj-cutoff 2.5 --validation.output-dir live
```

For INI or JSON set `suite` to `quick`, or set `suite` to `standard` and
`live` to true under `validation`. The same fields work with `run_validation`
and MCP `execute_request`. Read `cases` and `recommendations` in the automation
section. This one-species LJ model exercises the pipeline only. Do not interpret
its trial geometries as realistic predictions for other elements.
