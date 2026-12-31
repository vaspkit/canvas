# Local temperature

Three Ar atoms share the velocity (500, 100, -100) m/s. Subtracting the local
flow leaves zero temperature for the two-atom bin. The one-atom bin has zero
degrees of freedom and its value is null.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.local_temperature --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.bins 2 --result-file receipt.json

For a configured stdio MCP client, permit only md.local_temperature under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
