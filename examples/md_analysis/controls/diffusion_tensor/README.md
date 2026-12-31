# Diffusion tensor

Fit lags 1 and 3 of a short affine expansion in the initial cell. Every entry
in the Li diffusion tensor is zero within 1e-23 square centimeters per second.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.diffusion_tensor --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.reference '"initial_cell"' --analysis-params.selection '"all"' --analysis-params.fit-lags '[1, 3]' --result-file receipt.json

For a configured stdio MCP client, permit only md.diffusion_tensor under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
