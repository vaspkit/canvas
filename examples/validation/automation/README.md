# Replay a material benchmark

Use a fresh copy of this directory for each command. The inputs contain
two independent kinds of comparison. The Al energy, volume and modulus
are compared with ASE using a shared potential. Graphene and diamond
are compared with measurements under the conditions in `input.json`.
The LJ calculator and `host.extxyz` initialize the parent validation
task only. Replay reads the stored predictions without loading MACE.

Choose one of the five equivalent inputs with CANVAS installed.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --task validation --system.input-structure host.extxyz \
  --system.lattice-dim 3D --potential.potential-type lj \
  --potential.lj-epsilon 0.1 --potential.lj-sigma 1.0 \
  --potential.lj-cutoff 2.5 --validation.output-dir out \
  --validation.automation '{"action":"materials","suite_file":"input.json"}'
python -IBm canvas.mcp --root "$PWD" --allow-execute \
  --allow-operation validation < request.jsonl
```

MCP execution requires a supported sandbox. Read `automation.directory`
in `out/validation_summary.json` and open `report.md` or `report.pdf`
in that subdirectory of `out`. Four rows pass. The diamond optical
frequency differs from the Raman value by 102.25 cm⁻¹, beyond the
5% screen. A fixed-cell calculation and a measured Raman line have
different physical conditions. The recommendation stays empty.

The [configuration guide](../../../src/validation/README.md#material-benchmarks)
explains how to supply other results and compare a new model against a baseline.
