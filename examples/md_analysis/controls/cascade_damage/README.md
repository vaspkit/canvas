# Cascade damage

A constructed two-site Si trace has vacancy counts 0, 1, 1 and 0. The
observation ends at 1.5 fs. This test does not simulate a collision cascade.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.cascade_damage --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.reference-sites-a '[[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]]' --result-file receipt.json

For a configured stdio MCP client, permit only md.cascade_damage under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
