# Hydrogen bonds

In a constructed O-H...O sequence one event breaks and reforms. At the final
lag the continuous correlation is zero and the intermittent correlation is
one.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.hydrogen_bonds --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.donors '[0]' --analysis-params.hydrogens '[1]' --analysis-params.acceptors '[3]' --result-file receipt.json

For a configured stdio MCP client, permit only md.hydrogen_bonds under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
