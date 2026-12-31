# Propagate a matched committee archive

Use one command per fresh working copy with CANVAS installed.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --task validation \
  --system.input-structure host.extxyz --system.lattice-dim 3D \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1.0 --potential.lj-cutoff 2.5 --validation.output-dir out \
  --validation.automation "$(python -c 'import json;print(json.dumps(json.load(open("task.json"))["validation"]["automation"]))')"
python -IBm canvas.mcp --root "$PWD" --allow-execute --allow-operation validation < request.jsonl
```

Three synthetic members share the temperature grid and event order.
Check `automation.properties.activation_energy.values` for 0.10, 0.15 and
0.20 eV. Ratios are formed member by member. `haven_ratio` is the
Nernst–Einstein conductivity divided by the collective conductivity.
Only the toy thermal series has 19 separate calibration records. Its
95% maximum-error radius is 19 W/m/K. Member percentiles alone do not
establish coverage. No transport simulation is run.
