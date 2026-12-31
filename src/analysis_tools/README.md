# Analysis requests

Use `canvas.analysis_tools.analyze(tool, payload)` to evaluate one of the
explicitly registered in-memory functions. `tools()` supplies its callable,
signature and docstring. Pass keyword arguments under `payload`. Neither a
Python import path nor a shell command is accepted as a tool name.

The CLI, INI, JSON and MCP clients dispatch the same operation through
`canvas.cli.run_task("analyze", tool=name, payload=parameters)`.
The operation receipt contains `data.tool` and `data.result`. The workflow
transform takes `tool` and `payload` as parameters and exposes a result port.
Complex arrays preserve shape in separate real and imaginary components.

The operation preflight checks keyword binding. It cannot establish that
two physical records share units, compatible constraints or a stable branch.
Check the returned status and the scientific fields of each result.

[Executable requests and controls](../../examples/analysis_controls/README.md)

## Dynamics and campaigns

[dynamics](dynamics.py) registers short LJ protocols and material-independent
trajectory diagnostics. [campaign](campaign.py) exposes scan plans, diagnostic
flags, archived comparisons, Markdown output and budgeted requests. The
batch operation can reuse other registered analyses without recursive dispatch.
The direct CLI, JSON, INI, Python and MCP paths and workflow transform share
the same operation. [Tested inputs](../../examples/analysis_controls/README.md#dynamics-and-campaigns)

[Verify a batch](../../examples/analysis_controls/verify_campaign/README.md)
with `verify_campaign`. Supply per-tool absolute and relative tolerances.
It can check a list of requests, the complete result of `run_campaign`, or
stored archive records. It returns structured comparisons and Markdown.
See the [registered observables](../validation/README.md#independent-reductions-on-the-same-observations)
and [extended catalog](../validation/checks/README.md) for the scope of
each comparison. For campaign tools themselves, replay an archive instead
of nesting batches. A nested run cannot spend an unreported job budget.

## Thermal and model diagnostics

Use `analyze(name, payload)["result"]` for these tools. The
small validation cases (local archive `benchmark/thermal-model-20261230/analysis.py`)
give complete input arrays and checks.

- `heat_spectrum` uses velocity in m/s with shape (frames, atoms, 3)
  and the site heat tensor in eV with shape (frames, atoms, 3, 3).
  The one-sided velocity–virial cospectrum integrates by a bin sum
  times the frequency spacing in THz. Keep the DC and Nyquist weights.
  The optional heat drive adds a directional interaction contribution.
- `modal_heat` additionally requires site potential energy, atomic masses,
  an orthonormal real mass-weighted mode matrix (eigenvectors as columns),
  temperature, volume, interval and maximum lag. Project the peculiar
  velocity weighted by the square root of the mass. Correlate each group's
  current against the total. Group degenerate modes together and cover
  each column once. The sum recovers the isotropic bulk running integral.
  See the [spectral and modal methods](https://arxiv.org/abs/2102.03691).
- `property_spread` takes already aligned member predictions for a frequency,
  modulus, barrier or transport observable. Give one unique ID per member
  and a shared unit. Population spread, sampling standard error, finite-size
  shift and numerical error have separate fields. This step does not run a
  solver, match modes or assume independent model errors.
- `holdout_risk` takes independent scalar records by material and phase.
  Use one observation per source, list training sources for the overlap
  check and fix the member set and units. A bad prediction exceeds
  `error_limit` in absolute ensemble-mean error. An alarm starts at
  `spread_limit`. Check the miss rate, false alarm rate, shared directional
  errors, and empirical coverage of the mean ± `interval_factor` times the
  population spread (default factor 2). Coverage has a binomial 95% interval.
  Unavailable conditional rates are null.
