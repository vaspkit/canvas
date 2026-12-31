# Trajectory quality

AgI. The four archived frames retain IDs 1 to 16 and times of 500, 510, 520
and 530 fs.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.trajectory_quality --analysis-output '"out.json"' --trajectories '["segment_a_identified.extxyz"]' --analysis-params.block-frames 2 --result-file receipt.json

For a configured stdio MCP client, permit only md.trajectory_quality under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
