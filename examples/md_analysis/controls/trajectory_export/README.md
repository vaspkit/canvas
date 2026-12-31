# Trajectory export

AgI. The subset has frames at 510 and 530 fs. Compare IDs and coordinates. The
export lists a velocity loss.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.trajectory_export --analysis-output '"out.json"' --trajectories '["segment_a_identified.extxyz"]' --analysis-params.output '"selected.extxyz"' --analysis-params.selection '"all"' --analysis-params.frame-start 2 --analysis-params.frame-stride 2 --result-file receipt.json

For a configured stdio MCP client, permit only md.trajectory_export under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
