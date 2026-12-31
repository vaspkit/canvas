# Physical challenges for an LJ pair

Use a copy of this directory. Choose **one** command per output directory.
The arbitrary LJ parameters are a numerical fixture for two Ar sites.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --task validation --system.input-structure host.extxyz --system.lattice-dim 3D \
  --potential.potential-type lj --potential.lj-epsilon 0.1 --potential.lj-sigma 1 \
  --potential.lj-cutoff 2.5 --validation.output-dir out \
  --validation.automation "$(python -c 'import json; print(json.dumps(json.load(open("task.json"))["validation"]["automation"]))')"
python -m canvas.mcp --root "$PWD" --allow-execute --allow-operation validation <mcp.jsonl
```

Read `automation` in `out/validation_summary.json`. The reference separation
is 1.12 Å. The second geometry at 1.25 Å has the higher energy.
The uniform scale, Gaussian disorder, deletion and termination checks
have fixed geometries. Their raw energies are not formation energies.
The 0.4 fs energy trace tests the integrator only.

At 2.5 Å the shifted potential is continuous. Its radial force jumps by
about 0.00389995 eV/Å. Expect a warning for the phonon criterion even
though the MD and relative-energy checks are within their stated bounds.
For comparison with a sandbox without a C compiler, export
`CANVAS_LJ_KERNEL=0` before starting the process. A second difference
of forces can magnify rounding differences between kernels.
