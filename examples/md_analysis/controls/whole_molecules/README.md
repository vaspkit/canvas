# Whole molecules

The first O and two H atoms form a molecule across the periodic boundary. Its
first H is reconstructed at 10.6 angstroms along x.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.whole_molecules --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.bonds '[[0, 1], [0, 2]]' --result-file receipt.json

For a configured stdio MCP client, permit only md.whole_molecules under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
