# Prepare EOS and elastic labels

Copy this folder to a fresh location for each entry point. Run one command
from that copy with the installed CPU package. The last command requires
a supported MCP filesystem sandbox. Only use trusted requests.

```sh
python run.py
canvas --run task.in
canvas --run task.json
canvas --task validation --system.input-structure host.extxyz \
  --system.lattice-dim 3D --potential.potential-type lj \
  --potential.lj-epsilon 0.1 --potential.lj-sigma 1.0 --potential.lj-cutoff 1.38 \
  --validation.output-dir out \
  --validation.automation '{"action":"targets","properties":{"eos":{"volume_ratios":[0.97,1.0,1.03]},"elastic":{"step":0.002}}}'
python -m canvas.mcp --root "$PWD" --allow-execute --allow-operation validation < request.jsonl
```

Check `out/targets/manifest.json`. The one-site toy cell gives three
volumes and two signs for six engineering strains. The result should be
`waiting_for_labels`, with 15 unique frames, 15 missing labels and no
training loss targets yet. No electronic-structure job is submitted.
The Lennard-Jones parameters satisfy the task setup. They do not supply
the reference energies or represent measured properties of argon.
Use [archived labels and receipts](../../../src/active_learning/README.md#generating-property-training-targets)
to finish a real dataset.

To add two tensile states to this request, include the following entry
inside `properties` alongside EOS and elastic. It produces 17 distinct
training frames in total. Request Cartesian tensile-positive stress from
the labeler. A pending target list contains no fitted predictions.

```json
{"tensile":{"direction":[1,0,0],"strains":[-0.01,0.01],"fit":true}}
```
