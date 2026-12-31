# Is the Cartesian Hessian consistent with the potential?

Use a fresh copy of this folder for each command. Install CANVAS 1.1.0
with its usual CPU dependencies. No model download is required. A periodic
8 Å cube contains an Ar pair at 1.12 Å. One pair falls inside the 2.5 Å
cutoff of the built-in energy-shifted LJ potential (ε = 0.1 eV, σ = 1 Å).

| Entry | Command in this directory | Installed wheel |
| --- | --- | --- |
| Python | `python -IB run.py` | PASS |
| JSON | `canvas --run task.json` | PASS |
| INI | `canvas --run task.in` | PASS |
| CLI | Shell command below | PASS |
| MCP | `python -IBm canvas.mcp --root "$PWD" --allow-execute --allow-operation validation < request.jsonl` | PASS on sandbox-enabled WSL2 |

```sh
canvas --model assess --preset phonon \
  --system.input-structure host.extxyz --system.lattice-dim 3D \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1.0 --potential.lj-cutoff 2.5 \
  --validation.output-dir out \
  --validation.automation "$(python -c 'import json; print(json.dumps(json.load(open("task.json"))["validation"]["automation"]))')"
```

Inspect `out/validation_report.txt` and the `automation` object in
`out/validation_summary.json`. The expected `verdict` is `PASS` **for
the named limits**. The two numerical steps are 0.0001 and 0.00005 Å.
The 6 × 6 Hessian in eV/Å² uses centered force differences and Richardson
extrapolation. Repeating the cell along x tests periodic counting.

The accompanying reference file uses the analytic shifted pair energy
−0.09835072217917268 eV and opposite x forces of magnitude
0.0143979958145511 eV/Å. For the Hessian use the diagonal block
diag(U″, U′/r, U′/r) and its negative off diagonal. The largest absolute
difference across 36 entries was 1.74e-11 eV/Å². The raw single-step
force difference was 1.85e-7 eV/Å. The 1e-9 force limit applies to
the analytic labels. No negative curvature is removed. The exercise
does not validate real argon phonons.

Use the literal name `phonon` for this preset. Without independent
labels and explicit limits the verdict remains `INSUFFICIENT_EVIDENCE`.
The parent [diagnostics example](../README.md) also describes unscored use.
