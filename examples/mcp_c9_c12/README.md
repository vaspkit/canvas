# Budgeted Si scans and MCP recovery

Use the existing Si structure and Stillinger–Weber table to check execution,
scientific diagnostics and reporting. The scan varies the EOS sample count
with the model, structure, volume range and EOS fit held fixed. The wide
20 GPa tolerance exercises the early-stop path. Set a tolerance appropriate
for the intended scientific use.

From a writable copy of the examples tree, run
`canvas --run si-eos-scan.json --result-file si-result.json`. Check
`si_scan_convergence.json` for the individual settings, bulk moduli in GPa,
recommendation, and stop reason. The absolute band is compared to the
observed span of the candidate convergence window. A scan that ends at its
budget keeps the measurements already completed.

Run the full MCP acceptance from the repository root on WSL2 or macOS with
an installed CANVAS, its filesystem sandbox, and the MCP Python SDK.

```sh
python benchmark/mcp_enhancement/verify_c9_c12.py /path/to/fresh-workspace
```

The acceptance uses the same inputs, two small phonon calculations, and
a two-node workflow assembled by `plan_batch`. It leaves asynchronous
receipts and the report outputs in the supplied directory. It requires
no new MD, training, or VASP jobs.
