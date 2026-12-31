# Atomic msd

In an expanding box the two Li atoms retain their fractional positions. The
initial-cell per-atom MSD stays below 1e-12 square angstroms.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.atomic_msd --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.reference '"initial_cell"' --analysis-params.selection '"all"' --result-file receipt.json

For a configured stdio MCP client, permit only md.atomic_msd under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
