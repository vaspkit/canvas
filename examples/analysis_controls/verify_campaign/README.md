# Cross-check a batch without a new simulation

Use a CANVAS wheel with `verify_campaign`. Copy [task.json](task.json) to a
fresh directory. No model files or trajectory downloads are needed. Run
these commands there with that environment active.

```sh
canvas --run task.json --result-file receipt.json
python - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("receipt.json").read_text())["data"]["result"]
Path("report.md").write_text(result["markdown"], encoding="utf-8")
print(result["counts"])
PY
```

Expect `{'passed': 3}`. The three independent reductions use the same
synthetic inputs as the producers. The table compares only these quantities.

| Tool | Result | Absolute tolerance | Relative tolerance |
| --- | --- | ---: | ---: |
| debye_cluster | Intensities 3.5 and 2.5 fm² | 1e-12 fm² | 1e-10 |
| bending_rigidity | Rigidity 2 eV | 1e-10 eV | 0 |
| basin_escape | Channel probabilities 0.5 and 0.5 | 1e-12 | 1e-11 |

Save the receipt with the Markdown. `data.result.checks` contains the
arrays, bounds, worst indices and methods. `data.result.archive` stores
the complete producer records. An execution status of `succeeded` means
the report was created. Use `data.result.passed` for the numerical decision.
For a missing limit, set both `atol` and `rtol` under the tool name in
`payload.tolerances`. Unsupported tools are listed without running them.

## Other entries and replay

- Use [task.in](task.in) with `canvas --run task.in --result-file ini.json`.
- From this example directory, run `python ../run.py verify_campaign` to
  check the expected values using the installed Python package.
- For the direct CLI, use
  `canvas --task analyze --tool verify_campaign --payload "$(python -c 'import json; print(json.dumps(json.load(open("task.json"))["payload"]))')" --result-file cli.json`.
- For [MCP](../README.md#dynamics-and-campaigns), pass the JSON request
  to `execute_request` under the `analyze` operation.
- In a fresh directory, run [workflow.json](workflow.json) with
  `canvas workflow.json`. The first node runs the batch. The second receives
  the entire result via `@batch.result` and audits the three rows with
  zero new producer attempts. Use `canvas workflow.json --resume` to
  reuse completed nodes.

To check an existing batch while retaining failed and deferred rows, supply
the full `run_campaign` result in `campaign`. For archived successes alone,
pass only `archive` and `tolerances`. To **continue** a partial batch,
send the original `requests`, its `archive`, the declared `tolerances`
and an optional new `budget`. Conditions and identities must match.

[All supported quantities](../../../src/validation/README.md#check-a-batch)
and wheel acceptance (local archive `benchmark/crosscheck-20261229-2013/REPORT.md`).

## Inspect four kinds of evidence

The [extended JSON](extended.json) and [extended INI](extended.in)
run the same four inexpensive analyses. Use either input in a fresh directory.

```sh
canvas --run extended.in --result-file mixed.json
python - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("mixed.json").read_text())["data"]["result"]
for row in result["checks"]:
    print(row["tool"], row["evidence_type"], row["status"], row["actual"])
Path("mixed.md").write_text(result["markdown"], encoding="utf-8")
PY
```

Expect four passes. The infinite-size diffusion intercept is
2.0e-5 cm²/s. The hysteresis width equals 250 K minus 150 K.
The birth, loss and persistence counts are [1, 0, 1] and [2, 1, 1].
The settings comparison detects incompatible reference energies.
Only the first check computes a new fit. The second reuses reported
crossing temperatures. The remaining two require exact results, even
when nonzero limits were supplied. Consult the
[check catalog](../../../src/validation/checks/README.md) for other tools.
