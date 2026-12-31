# Onsager

The two oppositely moving species in a constructed LiF trace each give a
transport number of 0.5. The two partial conductivity tensors sum to the
direct charge tensor. The example tests bookkeeping only.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.onsager --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.charges-e '{"Li": 1, "F": -1}' --analysis-params.temperature-k 400.0 --analysis-params.fit-lags '[1, 2, 3]' --analysis-params.reference '"laboratory"' --result-file receipt.json

For a configured stdio MCP client, permit only md.onsager under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
