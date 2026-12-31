# Layer profile

Two atoms drift by 2 angstroms per frame along z. Following the first atom
places both in the first layer at every step. The four densities are 0.008, 0,
0 and 0 per cubic angstrom.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.layer_profile --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.follow-selection '[0]' --analysis-params.bins 4 --analysis-params.block-frames 2 --result-file receipt.json

For a configured stdio MCP client, permit only md.layer_profile under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
