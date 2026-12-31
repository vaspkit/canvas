# Slab rdf

A three-atom slit has partly overlapping center and neighbor groups. Expect
eight ordered pairs and an ideal count of 4 times 3 times (2 pi times 8/3)
divided by 500. The density uses the accessible height.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.slab_rdf --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.center-selection '[0, 1]' --analysis-params.neighbor-selection '[1, 2]' --analysis-params.bounds-a '[0, 5]' --analysis-params.r-max 2.0 --analysis-params.n-bins 1 --result-file receipt.json

For a configured stdio MCP client, permit only md.slab_rdf under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
