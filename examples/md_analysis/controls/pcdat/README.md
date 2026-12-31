# Pcdat

This synthetic PCDAT stores three RDF bins at 0, 0.5 and 1 angstrom. Read
values 1, 3 and 5. It carries no dynamical trajectory.

Run one command from a fresh copy of this directory.

    python run.py
    canvas --run task.in --result-file receipt.json
    canvas --run task.json --result-file receipt.json
    canvas --task md.pcdat --analysis-output '"out.json"' --analysis-params.filename '"PCDAT"' --result-file receipt.json

For a configured stdio MCP client, permit only md.pcdat under the
chosen work root. Place the inputs in a child directory and call
execute_request with that relative workdir, a fresh request_id and
the contents of task.json as the request object.

Inspect the result in out.json. Keep the input trajectory in its original units.
