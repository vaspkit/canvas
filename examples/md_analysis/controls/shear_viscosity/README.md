# Shear viscosity

The first 128 stress samples of seed 517 come from 108 LJ Ar atoms at 3 fs
spacing. A placeholder atom carries the stored pressure tensor in the original
volume. Check the first 13 correlation lags and the SI integral. The 9 to 27
fs window cannot establish a viscosity plateau.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.shear_viscosity --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.temperature-k 123.5309602847667 --analysis-params.max-lag 12 --analysis-params.block-frames 32 --analysis-params.integration-window-ps '[0.009, 0.027]' --result-file receipt.json

For a configured stdio MCP client, permit only md.shear_viscosity under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
