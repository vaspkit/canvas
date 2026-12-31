# Diffusion diagnostics

The laboratory-frame MSD grows under uniform expansion, but the fixed-
reference MSD vanishes. D_cm2_s is null. This trace contains no stochastic
motion.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.diffusion_diagnostics --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.reference '"initial_cell"' --analysis-params.selection '"all"' --result-file receipt.json

For a configured stdio MCP client, permit only md.diffusion_diagnostics under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
