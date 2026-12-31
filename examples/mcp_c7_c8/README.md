# WSL2 MCP and five-entry comparison with MACE-MH-1

Evaluate the same slightly distorted two-atom Si cell with the CPU float64
MACE-MH-1 `omat_pbe` head. The distortion gives nonzero forces that can
expose an atom-order or component mismatch. This is a numerical interface
comparison. Model accuracy requires an independent reference.

## Run

Use a Linux CANVAS Python environment on WSL2. Install the MCP Python SDK
and Bubblewrap. If Bubblewrap is outside the system binary directories,
export the absolute path of the trusted binary as `CANVAS_MCP_BWRAP`.
Obtain a trusted MACE-MH-1 checkpoint. The validation used SHA-256
`a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47`.

From the repository root, use a fresh output directory and specify the model.

```sh
python benchmark/mcp_enhancement/verify_c7_c8.py /tmp/canvas-si-check /path/to/mace-mh-1.model
```

The driver uses five routes. The INI route uses `task.in`, JSON uses
`task.json`, CLI passes the same fields as flags, Python calls
`canvas.cli.run_task`, and MCP submits the JSON asynchronously over stdio
and reads the original receipt after reconnecting. The installed `canvas`
executable should accompany the selected Python interpreter.

Compare energy in eV per input cell, Cartesian forces in eV/Å, and
tensile-positive stress in eV/Å³. The test uses an absolute tolerance of
`1e-10` in each native unit. The provided trajectory is a synthetic reader
fixture with a repeated time, unchanged consecutive positions and a changing
cell. It has explicit atom IDs. Its time samples are in fs. To also exercise
byte paging, pass `--figure /path/to/existing.pdf`.

See the acceptance report (local archive `benchmark/mcp_enhancement/C7-C8.md`) for
numbers, genuine SDK receipts and platform coverage.
