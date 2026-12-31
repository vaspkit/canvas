# Local campaign records

Enable `save_database = true` under `[crystor]` to store candidate snapshots
in `<output_directory>/materials.sqlite`. The SQLite store records geometry,
run inputs, model and source identity, screening results and provenance.
It covers campaign records only. Preserve the original potential files.

![Stored calculations — Structures, SQLite records, Candidates, Recovered inputs](figures/database.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  A[Candidate and checks] --> B[SQLite snapshot]
  B --> C[Filter records]
  C --> D[Verify model and implementation]
  D --> E[Recover cell and single search input]
```

</details>

From the [Ar example](../../examples/screening_Ar/README.md) directory:

```python
from canvas.database import MaterialDatabase

db = MaterialDatabase("results/materials.sqlite")
rows = db.search(formula="Ar", model="lj", property_name="soec",
                 status="passed", max_hull_ev_atom=0.05)
if rows:
    cell, task = db.recover(rows[0]["record_id"])
```

The hull filter uses eV/atom. A negative maximum disables the filter.
The database performs no new energy calculation. Run `canvas --run query.in`
without a structure or calculator to write `<output_prefix>_database.json`.
Set `record_id` in the database section to also export
`<output_prefix>_replay.json` for the generating composition and seed.
Recovery checks file hashes and implementation identity before returning
the saved structure and a request with a separate output directory.
Replaying this request runs one search, not the full grid. Use trusted
databases and inspect replay inputs before execution.

## Portable result manifests

Use [the Ar example](../../examples/database_Ar/README.md) to query
a result summary independently of the campaign database. The function
`build_receipt_index(root, entries)` reads successful versioned receipts
and returns a JSON document. Each entry provides a relative `path`, optional
`dependencies` (relative filenames), `formula`, `pressure_gpa` and
`constraints`. Attach conditions only when known from the simulation.
Save the JSON under that root. Use `receipt_index_file` and a JSON object
encoded in `receipt_filters` in the database task or call
`query_receipts(path, property_name="frame_count")`.
A hash mismatch in a receipt invalidates the query. Missing dependencies
block replay while leaving the archived observation readable. The reader
does not load weights or certify that an installed backend can reproduce it.

## Portable analysis records

[campaign_report](campaign.py) queries verified records by structure label
or SHA-256, model hash and head, tool and condition fields. Treat a label
as an index, never as cache identity. Digest checks detect changes to
records. They do not authenticate a third party. Bind use to a trusted
source. Compare units, physical definitions and settings before comparing
observables. MaterialDatabase and native receipt indices remain available.
[Example](../../examples/analysis_controls/campaign_report/README.md)

## Verification reports

[verify_campaign](../validation/README.md#independent-reductions-on-the-same-observations)
renders a Markdown table and row details alongside machine-readable arrays.
Each row links to its archive key, producer identity and result digest.
The verifier source hash is recorded separately so an older archive can be
reviewed without attributing its output to the current installation.
Keep the full receipt for failure history. An archive alone contains only
completed calculations and cannot reconstruct the full list of requests.
