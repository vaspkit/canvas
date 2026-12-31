# Assess stored convergence observations through MCP

Start an initialized MCP SDK client connected to
`python -m canvas.mcp --root /path/to/workspace`. Send
[assess-convergence.json](assess-convergence.json) as a `tools/call`
request. These constructed observations require no structure, model or
execution permission.

The native scalar scan criterion checks the span across the requested
window, including the 95% Student-t half widths for independent samples.
For this control, the returned status is `stable` and the recommended
setting is 5, the first setting in the qualifying window. The repeated
values are a test of the calculation and carry no sampling uncertainty.
Use actual independent observations for research and choose the observable,
units, ordering and tolerances before looking for convergence. The result
applies to the supplied settings only.

Run the acceptance program (local archive `benchmark/mcp_enhancement/verify_c13_c20.py`)
with an installed CANVAS and the MCP Python SDK from the repository root.
Pass a fresh output path outside the checkout. The script tests a synthetic
large ExtXYZ, the report, scheduler controls, and the analytic Ar pair
through five entry points. It runs no MD, model training or VASP.
