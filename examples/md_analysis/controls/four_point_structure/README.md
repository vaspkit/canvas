# Four point structure

For six walkers the three lags have 11, 7 and 1 time origins. At zero wave
vector S4 equals six times the variance of the overlap fraction. The final lag
has no statistical resolving power.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.four_point_structure --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.q-vectors '[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]' --analysis-params.radial-edges-a '[0.0, 1.0, 4.0]' --analysis-params.lags '[1, 5, 11]' --analysis-params.overlap-cutoff 0.8 --analysis-params.axes '[0]' --analysis-params.fit-windows '[[0.3, 1.0]]' --result-file receipt.json

For a configured stdio MCP client, permit only md.four_point_structure under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
