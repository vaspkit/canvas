"""Audit existing reference contracts without approving or regenerating them."""

import json
from hashlib import sha256


def reference_inventory(rows, baseline, candidate):
    """Bind every archived quantity to the two manifests and original rules."""
    expected = {(case, q) for case, entry in candidate.items() for q in entry["rules"]}
    seen = set()
    for row in rows:
        case, q = key = row["case"], row["quantity"]
        if key in seen or key not in expected:
            raise ValueError(f"Duplicate or unknown reference {key}.")
        seen.add(key)
        now = candidate[case]
        rule = now["rules"][q]
        protocol = now["protocol"]
        digest = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if (
            not row.get("source")
            or row["unit"] != rule["unit"]
            or json.loads(row["rule"]) != rule
            or row["protocol_sha256"] != digest
            or row["baseline_sha256"] != baseline[case]["data_sha256"]
            or row["current_sha256"] != now["data_sha256"]
        ):
            raise ValueError(f"Reference identity mismatch for {key}.")
        yield dict(
            case=case,
            quantity=q,
            source=row["source"],
            kind=row["status"],
            protocol_sha256=digest,
            conditions=protocol,
            unit=row["unit"],
            version=row.get("source_version"),
            material_state=row.get("material_state"),
            temperature_K=row.get("temperature_K"),
            pressure_GPa=row.get("pressure_GPa"),
            uncertainty=row.get("uncertainty"),
            original_rule=rule,
            review_scope=row.get("review_scope"),
            qualification="REVIEW_REQUIRED",
        )
    if expected != seen:
        raise ValueError(f"Missing {len(expected - seen)} reference quantities.")


def route_inventory(history):
    """Join route history to current discovery, keeping fresh checks separate."""
    from canvas.cli.discovery import operations

    previous = {}
    for record in history:
        key = record["operation"], record["route"]
        if key in previous:
            raise ValueError(f"Duplicate route record {key}.")
        previous[key] = record["status"]
    for name, item in sorted(operations().items()):
        for route in ("ini", "cli", "json", "python", "mcp"):
            standalone = item["standalone"]
            yield dict(
                operation=name,
                route=route,
                family=item["family"],
                mode="direct" if standalone else "workflow node",
                history=previous.get((name, route), "MISSING"),
                fresh="UNTESTED" if standalone else "NOT_STANDALONE",
            )
