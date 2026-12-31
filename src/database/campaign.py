"""Read-only record selection and portable reports on verified archives."""

import json

from canvas.workflow.campaign import verified_records


def campaign_report(archive, *, tool=None, structure_id=None, model_sha256=None,
                    conditions=None, structure_sha256=None, head=None):
    """Filter by exact identities and a subset of recorded conditions.

    Keep unlike quantities in separate rows, and interpret evidence paths
    as data. This function neither opens paths nor submits jobs.
    """
    filters = dict(tool=tool, structure_id=structure_id, model_sha256=model_sha256,
                   structure_sha256=structure_sha256, head=head)
    results = []
    for key, row in sorted(verified_records(archive).items()):
        info = row["identity"]
        if any(v is not None and info[k] != v for k, v in filters.items()):
            continue
        if any(k not in info["conditions"] or info["conditions"][k] != v
               for k, v in (conditions or {}).items()):
            continue
        results.append(dict(key=key, **row))
    return dict(matches=len(results), records=results)


def research_report(records):
    """Render a standalone Markdown audit from explicit, unit-bearing facts."""
    fields = ("task", "observable", "value", "unit", "formula", "conditions",
              "error", "limitations", "evidence")
    if not isinstance(records, list) or not records:
        raise ValueError("Provide at least one result")
    lines = ["# CANVAS research report", ""]
    for i, row in enumerate(records, 1):
        if (not isinstance(row, dict) or set(row) != set(fields) or any(
                not isinstance(row[k], str) or not row[k].strip()
                for k in ("task", "observable", "unit", "formula",
                          "limitations", "evidence"))):
            raise ValueError("Provide all report fields, units and traceable evidence")
        lines.append(f"## Observation {i}")
        lines.append("")
        # Literal JSON preserves precision and protects Markdown boundaries.
        for key in fields:
            text = json.dumps(row[key], ensure_ascii=False, sort_keys=True,
                              allow_nan=False).replace("`", "\\u0060")
            lines.append(f"- **{key}** `{text}`")
        lines.append("")
    return dict(markdown="\n".join(lines), observations=len(records))


def verification_report(rows, archive, scope, verifier):
    """Render successful and incomplete comparisons without reading any files."""
    def literal(value):
        # JSON strings cannot add physical newlines. Escape Markdown delimiters
        # even in user-defined conditions, names and exception messages.
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return "`" + text.replace("`", "\\u0060").replace("|", "\\u007c") + "`"

    passed = sum(row["status"] == "passed" for row in rows)
    lines = [
        "# CANVAS cross-module verification", "",
        f"Passed {passed} of {len(rows)} ({scope}).",
        "Scope is limited to each named observable. Identities use reported",
        "intermediates. Contracts check metadata or bookkeeping only.",
        "Discrete and contract checks require exact equality. Otherwise",
        "pass if every |actual - reference| ≤ atol + rtol × |reference|.",
        "Max rel excludes |reference| ≤ atol. Indices start at zero.",
        "Archive-only replay covers stored records. Use the full campaign",
        "receipt to include deferred and unsuccessful jobs.", "",
        f"Archive SHA-256: {literal(archive['sha256'])}",
        f"Verifier source SHA-256: {literal(verifier)}", "",
        "| Index | Tool | Execution | Status | Evidence | Observable | Unit | Max abs | "
        "Max rel | Worst index |",
        "|---:|---|---|---|---|---|---|---:|---:|---|",
    ]
    details = []
    for row in rows:
        index = row["index"]
        errors = row.get("errors", {})
        fields = (index, row["tool"], row["execution"], row["status"],
                  row.get("evidence_type"), row.get("observable"),
                  row.get("unit"), errors.get("max_absolute"),
                  errors.get("effective_relative"), errors.get("worst_index"))
        lines.append("| " + " | ".join(
            literal(v) if v is not None else "—" for v in fields
        ) + " |")
        details.extend(["", f"## Check {index}", ""])
        key = row.get("key")
        if key:
            details.append(f"- Identity: {literal(key)}")
        if "reason" in row:
            details.append(f"- Reason: {literal(row['reason'])}")
        if key in archive["records"]:
            record = archive["records"][key]
            ident = record["identity"]
            for name in ("conditions", "structure_id", "structure_sha256",
                         "model_sha256", "head", "evidence"):
                if ident.get(name) is not None:
                    details.append(f"- {name}: {literal(ident[name])}")
            source = ident.get("environment", {}).get("source_sha256")
            details.append(f"- Producer source SHA-256: {literal(source)}")
            details.append(f"- Result SHA-256: {literal(record['result_sha256'])}")
            details.append(f"- Input and environment: `archive.records.{key}.identity`")
        if errors:
            worst = errors["worst"]
            details.extend([
                f"- Actual at max absolute error: {row['actual'].flat[worst]}",
                f"- Reference there: {row['reference'].flat[worst]}",
                f"- Values outside tolerance: {errors['outside_count']}",
                f"- Method: {literal(row['source'])}",
                f"- Formula: {literal(row['formula'])}",
                f"- Bounds: atol={errors['atol']}, rtol={errors['rtol']}",
                f"- Arrays: `checks[{index}].actual`, `checks[{index}].reference`",
            ])
    return "\n".join(lines + details) + "\n"
