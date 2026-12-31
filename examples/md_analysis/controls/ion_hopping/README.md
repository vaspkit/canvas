# Ion hopping

Two Li atoms exchange sites three times. Two of four hops with enough follow-
up are short returns. The return fraction is 0.5.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.ion_hopping --analysis-output '"out.json"' --trajectories '["data.extxyz"]' --analysis-params.site-fractional '[[0.1, 0.1, 0.1], [0.5, 0.1, 0.1]]' --analysis-params.selection '"all"' --analysis-params.min-dwell-frames 1 --analysis-params.return-window-frames 1 --result-file receipt.json

For a configured stdio MCP client, permit only md.ion_hopping under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
