# Reactive analysis

The O-H distances give one dissociation and one recombination. With two-frame
persistence the first break is confirmed at 8 fs. Distance thresholds do not
measure chemical bond order.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.reactive_analysis --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.thresholds '{"H-O": [0.8, 1.2]}' --analysis-params.min-frames 2 --result-file receipt.json

For a configured stdio MCP client, permit only md.reactive_analysis under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
