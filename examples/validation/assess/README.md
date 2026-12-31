
# Model reliability assessment on a periodic Ar pair

Run `canvas --model assess --help` for the available task presets.
Use a fresh copy of this directory per run. Select one command with CANVAS
installed. No model download or reference calculation is required.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --model assess --system.input-structure host.extxyz \
  --system.lattice-dim 3D --potential.potential-type lj \
  --potential.lj-epsilon 0.1 --potential.lj-sigma 1.0 \
  --potential.lj-cutoff 2.5 --validation.output-dir out \
  --validation.automation "$(python -c 'import json; print(json.dumps(json.load(open("task.json"))["validation"]["automation"]))')"
python -IBm canvas.mcp --root "$PWD" --allow-execute \
  --allow-operation validation < request.jsonl
```

The cell spans 8 Å in each direction. The separation is 1.12 Å and the
potential uses ε = 0.1 eV and σ = 1 Å. Only one pair lies within the
cutoff. The 2 × 1 × 1 repeat checks image counting. Inspect
`automation.status` in `out/validation_summary.json`. Expect `passed`
and a 6 × 6 Hessian in eV/Å². For the first diagonal entry use
`4 ε (156 (σ/r)^12 − 42 (σ/r)^6) / r²`. The same component changes
sign between the two atom blocks. No translational projection is applied.

MCP requires an available sandbox. A pass covers the limits in this input.
It does not measure the accuracy of a model on real argon.

For a task-specific verdict and analytic energy and force labels, see the
[phonon preset](phonon/README.md).
