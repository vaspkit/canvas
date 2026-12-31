# Check signed sliding energies

Use one command per fresh working copy with CANVAS installed.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --model assess --preset gsfe \
  --system.input-structure host.extxyz --system.lattice-dim 3D \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1.0 --potential.lj-cutoff 2.5 --validation.output-dir out \
  --validation.automation "$(python -c 'import json;print(json.dumps(json.load(open("task.json"))["validation"]["automation"]))')"
python -IBm canvas.mcp --root "$PWD" --allow-execute --allow-operation validation < request.jsonl
```

The Ar pair is shifted transversely inside an 8 Å cube. The first
nonzero shift lowers the LJ energy by about 0.00309526 mJ/m². The pair
interaction is the only one within 2.5 Å. The reference uses the analytic
pair potential and the prediction uses CANVAS. The energy difference
per area is relative to the initial position. Inspect
`automation.task_checks.rows` and `automation.verdict`. This checks
the signed values and file contract, not relaxation of a bulk fault.
The same header must identify the host, potential, sampling axis,
units, solver convergence and reference when replacing the data.
