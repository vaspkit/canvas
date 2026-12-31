# Calculation inputs and outputs

The [execution registry](../core/parameters.py) defines process, thread
and batch settings for task decks. Conflicting repetitions in INI fail
before evaluation. Runtime scheduling is excluded from the scientific
checkpoint identity. Models and physical inputs still have to match.

With CANVAS installed, open the [argon example](../../examples/single_point_Ar/)
and keep `initial.POSCAR` beside the input files. These two commands check
the calculation decks without starting a simulation.

```sh
canvas --run task.in --validate-only
canvas --run task.json --validate-only
```

For [periodic silicon](../potentials/README.md#silicon-gpw-reference),
`gpw_kmesh = 2 2 2` in `[POTENTIAL]` selects a Monkhorst-Pack mesh.
The default is Gamma. To supply explicit weighted points instead, use
`gpw_kpoints` with a JSON array of fractional [kx, ky, kz, weight] rows.
The same [GPW reference](../potentials/README.md#silicon-gpw-reference)
describes per-site KIND labels, electronic temperature and spin settings.

For [Al elasticity](../../examples/soec_Al_vasp/README.md), preflight accepts
both `soec` and `tensile` with VASP. Native checkpoints retain scientific
inputs and executable hashes across processes. The VASP journal checks
the electronic results separately. Keep both when resuming.

![Calculation inputs — Input deck, Task settings, Validation, Run receipt](figures/io_1.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Native calculation decks use format-specific readers before checking task inputs.
    A["Resolve the calculation deck path"] --> B{"Deck format"}
    B -->|INI| C["Read sections and task-specific options"]
    B -->|JSON| D["Validate the document and typed parameters"]
    C --> E["Resolve file paths relative to the deck"]
    D --> E
    E --> F{"Required files and result destination valid?"}
    F -->|No| X["Report the input or output conflict"]
    F -->|Yes| G{"Validation only?"}
    G -->|Yes| H["Return validation status"]
    G -->|No| I["Run the task and collect results and artifact paths"]
```

</details>

[config.py](config.py) handles native INI decks. The [JSON reader](json_config.py)
checks sections against the requested task. See the [CLI guide](../cli/README.md)
for direct options, request decks, Python and MCP. A successful preflight
does not establish convergence or the accuracy of a potential.

For a calculation, omit `--validate-only` and use `--result-file run.json`
to request a separate receipt. Check the output prefix in the example before
running. [ExtXYZ](extxyz.py) carries per-frame data. A [checkpoint](checkpoint.py)
stores restart information for the task that produced it. A result receipt
alone cannot restore the integrator or optimizer state.

See [plot settings](PLOT_CONFIG.md) for figure defaults and overrides.
The [saved-plot reader](replot.py) uses exported data to redraw supported
plots without repeating the calculation. Scientific units and output
normalizations are defined in each task's README.

Native execution receipts include a scientific diagnostic where available.
They can also say that the recorded result has no applicable native
criterion. QHA records volume-window and heat-capacity-difference flags
independently. MD records the range and descriptive slope of the saved
conserved-quantity series alongside the endpoint difference. A sampling
record is distinct from a test against a physically justified tolerance.

## Interpreting scientific diagnostics

Inspect `data.tasks[].scientific_diagnostic` in a result receipt alongside
the execution status. NEB checks increasing path coordinates and reports the
native stopping flag. Relaxation reports residuals, SOEC reports the absolute
eigenvalue ratio when defined, and coexistence retains accepted and rejected
counts. Crystor records unresolved mappings and failed quenches. Training
reports the final validation loss minus its minimum. These checks do not
certify global minima, independent sampling or model transferability.

## Receipts and output protection

JSON uses `plot.auto_plot` and `system.overwrite_results`. Set both to
`false` to disable automatic rendering and protect previous results.
Manual plotting remains available. EOS preflight resolves the separate
energy and pressure filenames and the configured figure format.

Inspect `omitted_fields` in a task summary before using it as a dataset.
An omitted nested object or nonfinite scalar cannot be recovered from the
summary alone. Keep raw files and the matching array sidecar. When EOS
publication fails, check `solve_status` and `delivery` in the failed receipt.

## Default values and scientific receipts

A null JSON `traj_interval` requests the same task default as an omitted
key. An explicit zero stays zero at the logging boundary. Tasks such as MC
provide their own sampling defaults. INI `qpath_segments = none` leaves the
automatic path available. The manifest directory anchors the default log
even when the task uses a filename-only prefix.

In a task receipt, read `scientific_diagnostic` alongside `files`. For
[dimer](../dimer/README.md), check the verified count and first saddle
values in eV, eV/Å and eV/Å². For [diffusion](../diffusion/README.md),
`window_fit_only` identifies a tracer tensor in m²/s for the recorded
lags in seconds. Inspect the full native JSON for all attempts or events.
Execution success alone does not establish sampling adequacy.

## Scientific convergence fields

A completed task can still have insufficient convergence evidence. Inspect
`scientific_diagnostic` in the task receipt. QHA records the endpoint
sensitivity in `volume_window`. Phonon and anharmonic receipts identify
checks that require other settings. A native convergence scan reports
`convergence_checks` for the [supported parameters](../convergence/README.md#scientific-checks-in-native-scans).
The full scan JSON keeps the scalar decision and recommendation separately.

## Reading scientific quality checks

Run `canvas --run task.json --result-file run.json` in a fresh copy of
the argon example. Open `data.tasks[0].scientific_diagnostic.quality` in
the receipt, or inspect `structure.calculate.last_quality` after calling
`structure.calculate.run()`. In a sequence the controller retains the last
assessment. The receipt keeps the individual task records. The same checks
appear under **Scientific quality assessment** in the calculation log.
Validation alone can inspect geometry without loading a solver.

| Field | Interpretation |
| --- | --- |
| `checks` | Native numerical evidence, limits, missing tests and reasons |
| `inputs` | Lattice, effective periodicity, overlaps and short contacts |
| `model` | Reported element coverage, head, precision and training domain |
| `provenance` | Input fingerprint when available, runtime versions and resolved model metadata |

A failed criterion yields `FAIL`. Warnings and partial numerical checks
yield `WARNING`. With no applicable numerical evidence the result remains
`NOT_CHECKED`. A numerical `PASS` applies only to the recorded checks.
Missing model metadata and transferability remain separately visible
even when the numerical result passes. Inspect these fields before using
a result for a different material, thermodynamic state or property.

An overlap below 1e-8 Å fails the geometry screen. A distance below half
the sum of covalent radii flags a contact for review. Element radii alone
cannot establish a chemical bond. The input hash uses the checkpoint
representation, including resolved file paths and effective parameters.
Different work directories may produce different hashes. Compare the
physical inputs, units and measured quantities when checking parity.
No quality flag changes an optimizer tolerance or replaces the native status.

## Reviewing saved evidence

Use `from canvas.io.review import reassess, review_receipt`.
`review_receipt(receipt)` reads recorded decisions. For supported successful
version 2 calculations, `reassess("result.json", output="review.json")`
creates a separate review and refuses to overwrite it. It checks available
array identities, metadata and units. The initial mappings cover single
point, EOS, phonon, QHA, relax and NEB. Unsupported data remain unassessed.
Only stored evidence can be recovered.

`canvas.io.reuse.compare_asset(previous, current, path)` compares trusted
stage manifests. Supply kind, structure and model SHA-256, PBC, head, dtype,
scientific parameter SHA-256, algorithm identity and the original artifact
SHA-256. Exclude style from the scientific digest only for pure rendering.
`retry_review` requires a separate identity and budget review and always
leaves execution to the caller.

## Checking a saved plot against its calculation

Choose a plot from the calculation receipt and run in its directory.

~~~python
import json
from pathlib import Path
from canvas.io.replot import render_request

source = Path("run.json")
receipt = json.loads(source.read_text())
plot = receipt["data"]["plots"][0]
request = dict(plot_request_version=1, plot_data=plot["data"],
               plot_receipt=str(source), plot_output="checked.pdf")
render_request(request, validate_only=True)
render_request(request)
~~~

The optional input **plot_receipt** must reference the same archive and
array files. Both calls check their SHA-256 digests and the calculation
array sidecar when present. The rendering call reads project plot settings.
Style changes are allowed. Use the same parenthesized or bracketed trailing
unit for a new axis label. A changed unit requires conversion before export.
Older archives remain readable without a receipt and only support the
checks for which they contain evidence. Native MD and EOS JSON inputs
do not carry a plot manifest and cannot use this receipt check.

Each new plot archive identifies rendered samples by the NPZ keys in
each artist. The **samples** table gives array shapes and keys to Boolean
missing masks (true for nonfinite entries). A null mask means all entries
were finite. Lines record their draw style, meshes their shading and images
their interpolation. These describe the renderer. The original solver
sampling and upstream interpolation cannot be inferred from a fitted line.
The scene checksum binds the sample references, axis unit annotations,
legend labels and artist order. A receipt adds an external digest of the
JSON file. Keep the original receipt and all referenced arrays together.

In task records **quantity_metadata** gives known units, dimensionality,
basis, ordering, energy reference and normalization. Null denotes an
unspecified or inapplicable convention. A potential energy zero depends
on the chosen model. NEB forward and reverse energies use their respective
initial and final states. See the focused checks (external reference `src/tests/test_plot_provenance.py`).

New receipts with plotted results include a checksum of the task records.
Supplying the original receipt to a plot request verifies scalar values,
unit declarations, field order and the NPZ references before replay.
Older receipts lacking this checksum cannot authenticate task metadata.
This guards against inadvertent edits, not deliberate forgery. Unknown
dimensions remain null. Phonon velocities use Cartesian m/s, and QHA
heat capacities refer to a mole of input reference cells.

## Online risk controls

The [monitoring fields](../validation/README.md#online-risk-monitoring)
are declared once in `risk.py` and resolved within MD, Relax and NEB.
Disabled policies are removed before numerical execution. Enabled
policies require explicit local references or a committee manifest.

### Opt-in risk controls

MD, Relax and NEB share `risk_action`, `risk_committee` and `risk_interval`.
Energy and stress limits (`risk_energy_ev_atom`, `risk_stress_ev_a3`) default
to zero (disabled). A committee-bound `risk_calibration` can enable or
tighten limits. Check the report target against the deployed predictor.
See [risk-triggered production](../active_learning/README.md#risk-triggered-production).

[Risk controls](../validation/README.md#site-risk-and-md-limits) use the
shared task specifications. Pair the ExtXYZ label path with the JSON
source-group path. MD temperature and pressure limits are MD-specific.
Disabled controls are omitted from resolved checkpoint parameters.
