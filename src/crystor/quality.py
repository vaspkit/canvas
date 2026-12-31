"""Balance independently counted candidate populations before interpreting ranks."""

from canvas.io.quality_evidence import criterion, finite, missing


def evaluate(task, f, params):
    """Separate unmapped candidates, duplicates, and rejected quenches."""
    stats = f.get("statistics") or {}
    out = {
        "trial_accounting": missing("Missing counts before output filtering."),
        "coverage": missing("Candidate frequency cannot certify a ground state."),
    }
    rows = stats.get("all_trial_records")
    out["ranking"] = missing("Need trial identities and quench dispositions.")
    if rows and f.get("structures") is not None:
        retained = [
            (s if isinstance(s, dict) else s.info)["trial_id"] for s in f["structures"]
        ]
        if stats.get("quenched") and retained:
            enthalpies = {r["trial_id"]: r.get("enthalpy_per_atom") for r in rows}
            order = [enthalpies.get(i) for i in retained]
            out["enthalpy_order"] = missing("Need all ranked enthalpies.")
            if None not in order:
                h = finite(order)
                out["enthalpy_order"] = criterion(
                    (h[1:] >= h[:-1]).all(), unit="eV/atom"
                )
        eligible = "Converged" if stats.get("quenched") else "Generated"
        pool = {row["trial_id"] for row in rows if row["status"] == eligible}
        excluded = [i for i in retained if i not in pool]
        ok = (
            len({r["trial_id"] for r in rows})
            == len(rows)
            == stats.get("raw_generated")
            and len(retained) == len(set(retained))
            and len(pool) == stats.get("accepted")
        )
        out["ranking"] = criterion(
            ok and not excluded,
            ineligible_ids=excluded,
            eligible=len(pool),
            status_required=eligible,
        )
    if "unresolved_mapping_pairs" in stats:
        count = len(stats["unresolved_mapping_pairs"])
        out["mapping"] = dict(status="WARNING" if count else "PASS", unresolved=count)
    keys = ("raw_generated", "accepted", "failed", "duplicates_removed")
    if all(k in stats for k in keys):
        total, kept, failed, duplicates = (stats[k] for k in keys)
        unique = stats.get("unique_before_output_limit")
        if unique is None:
            unique = stats.get("provisional_candidates")
        if not total:
            return out
        valid = (
            min(total, kept, failed, duplicates) >= 0
            and kept + failed == total
            and duplicates <= kept
            and (unique is None or unique == kept - duplicates)
            and len(f.get("structures", [])) <= kept - duplicates
        )
        out["trial_accounting"] = criterion(
            valid,
            generated=total,
            failed_fraction=failed / total,
            duplicate_fraction=duplicates / kept if kept else None,
        )
        if "structures" in f:
            out["retained"] = criterion(
                bool(f["structures"]), count=len(f["structures"])
            )
    return out
