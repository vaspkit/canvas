# Current spectrum

A constructed Ar velocity trace with 10 fs spacing has longitudinal and
transverse peaks at 10 and 20 THz. Their windowed areas are 0.5 and 2 in the
saved normalization.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.current_spectrum --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.q-vectors '[[1.0, 0.0, 0.0]]' --analysis-params.window '"none"' --analysis-params.weights '[2.0]' --result-file receipt.json

For a configured stdio MCP client, permit only md.current_spectrum under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
