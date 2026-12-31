"""Local, content-addressed MACE catalogue and matched benchmark selection."""

import hashlib
import json
from datetime import datetime, timezone
from statistics import median

from canvas.io.json_files import atomic_write, read_json


def _digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _query(report):
    """Only compare the same ordered labels, probe, conditions and execution mode."""
    m = report["manifest"]
    card = m["model"]
    scope = report["scope"]
    # Darwin's optional uname -p alias can be empty under the MCP sandbox.
    # Bind the machine architecture and hashed host, preserving the full raw
    # tuple in the manifest. Do not infer or fabricate a missing CPU family.
    hardware = m["hardware"]
    if hardware[0] == "Darwin":
        hardware = hardware[:2]
    return dict(
        probe=m["structure_sha256"],
        labels=scope["reference_sha256"],
        conditions=scope["conditions"],
        joint=scope.get("joint"),
        field=card["settings"].get("electric_field_v_a"),
        backend=card["backend"],
        head=card["head"],
        precision=card["precision"],
        device=card["device"],
        task="energy_forces_stress" if any(card["periodic_axes"]) else "energy_forces",
        runtime=[card["canvas_version"], m["torch"], m["e3nn"], m["python"]],
        hardware=hardware,
        host=m["host_id"],
        threads=m["threads"],
    )


def register(folder, report):
    """Index weights and head without copying or executing archived model paths."""
    manifest = report["manifest"]
    card = manifest["model"]
    weights = card["files"]["model"]["sha256"]
    record = dict(
        sha256=weights,
        head=card["head"],
        backend=card["backend"],
        elements=card["supported_elements"],
        cutoff_a=card["cutoff_a"],
        checkpoint_precision=card["settings"].get("checkpoint_precision"),
        scripted=manifest["scripted"],
    )
    key = _digest(record)
    dest = folder / "registry" / (key + ".json")
    if dest.exists():
        if read_json(dest) != record:
            raise ValueError(f"Damaged model registration {key}")
    else:
        atomic_write(dest, record)
    report["model_id"] = key
    if "benchmark" in report:
        report["measured_utc"] = datetime.now(timezone.utc).isoformat()
        report["query"] = _query(report)
        atomic_write(folder / "benchmarks" / (_digest(report) + ".json"), report)


def _records(folder, group):
    """Ignore incomplete atomic writes and keep old untied evidence visible."""
    for path in sorted((folder / group).glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            item = read_json(path)
            if _digest(item) == path.stem:
                yield path.stem, item
                continue
        except (OSError, ValueError):
            pass
        yield path.stem, None


def summarize(folder, report, limits):
    """Filter before ranking. Aggregate all matched runs, never just the fastest."""
    models = {}
    excluded = {}
    for key, item in _records(folder, "registry"):
        if item is None:
            excluded[key] = "invalid_registration"
        else:
            models[key] = item
    query = _query(report)
    groups = {}
    for key, item in _records(folder, "benchmarks"):
        if not item or item.get("model_id") not in models:
            excluded[key] = "unbound_or_damaged"
            continue
        # Derive both keys from immutable manifests under the same rules,
        # including records collected before processor alias normalization.
        recorded = _query(item)
        mismatch = [k for k, v in query.items() if recorded.get(k) != v]
        if mismatch:
            excluded[key] = "different_" + ",".join(mismatch)
            continue
        groups.setdefault(item["model_id"], []).append((key, item))

    rows = []
    for key, runs in groups.items():
        reasons = []
        times = [data["benchmark"] for _, data in runs]
        warm = [s for t in times for s in t["warm_s"]]
        errors = [data.get("label_errors", {}).get("all", {}) for _, data in runs]
        worst = {
            k: max(err[k]["rmse"] for err in errors)
            for k in set.intersection(*(set(err) for err in errors))
        }
        peaks = [t["process_peak_rss_bytes"] for t in times]
        peak = None if None in peaks else max(peaks)
        for name, bound in limits.items():
            measured = peak if name == "peak_rss_bytes" else worst.get(name)
            if measured is None:
                reasons.append("missing_" + name)
            elif measured > bound:
                reasons.append("exceeds_" + name)
        if not limits:
            reasons.append("no_accuracy_limits")
        scope = runs[0][1]["scope"]
        if scope["absent_from_labels"]:
            reasons.append("unsupported_species")
        if scope.get("joint"):
            if scope["joint"]["status"] != "in_range":
                reasons.append("unsupported_joint_conditions")
        elif any(c["status"] != "in_range" for c in scope["conditions"].values()):
            reasons.append("unsupported_conditions")
        rows.append(
            dict(
                model_id=key,
                sha256=models[key]["sha256"],
                name=runs[-1][1]["manifest"]["model"]["files"]["model"]["name"],
                runs=[i for i, _ in runs],
                atoms=times[0]["atoms"],
                directed_edges=times[0]["directed_edges"],
                first_s=[t["first_forward_s"] for t in times],
                warm_samples=len(warm),
                median_warm_s=median(warm),
                frames_per_s=len(warm) / sum(warm),
                peak_rss_bytes=peak,
                worst_rmse=worst,
                reasons=reasons,
            )
        )
    rows.sort(key=lambda r: (bool(r["reasons"]), r["median_warm_s"], r["model_id"]))
    result = dict(
        query=query,
        registered=models,
        candidates=rows,
        excluded=excluded,
        limits=limits,
        recommended=None,
        interpretation="Matched evidence only. Verify the selected SHA-256 before use.",
    )
    if report["action"] == "recommend":
        if rows and not rows[0]["reasons"]:
            result["recommended"] = rows[0]["model_id"]
            report["status"] = "recommended"
        else:
            report["status"] = "no_eligible_model"
    report["registry"] = result


def markdown(report):
    """Render the JSON decision with explicit units and rejection reasons."""
    data = report["registry"]
    q = data["query"]
    lines = [
        "# CANVAS model comparison",
        "",
        f"Probe `{q['probe']}`, reference `{q['labels'] or 'none'}`.",
        f"{q['backend']}, {q['head']}, {q['task']}, {q['device']}, "
        f"{q['precision']}, {q['threads']} threads.",
        f"Limits `{json.dumps(data['limits'],sort_keys=True)}`.",
        f"Registered models {len(data['registered'])}, excluded records {len(data['excluded'])}.",
        f"Selected model `{data['recommended'] or 'none'}`.",
        data["interpretation"],
        "",
        "| Weight SHA-256 | Atoms | Edges | First (s) | Median warm (s) | "
        "Frames/s | Peak RSS (bytes) | Worst RMSE (eV/atom, eV/Å, eV/Å³) | Decision |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in data["candidates"]:
        errors = ", ".join(
            str(row["worst_rmse"].get(k, "—"))
            for k in ("energy_eV_atom", "force_eV_A", "stress_eV_A3")
        )
        lines.append(
            f"| {row['sha256']} | {row['atoms']} | {row['directed_edges']} | "
            f"{row['first_s']} | "
            f"{row['median_warm_s']:.8g} | {row['frames_per_s']:.8g} | "
            f"{row['peak_rss_bytes']} | {errors} | "
            f"{', '.join(row['reasons']) or 'eligible'} |"
        )
    for key, reason in data["excluded"].items():
        lines.append(f"\nExcluded `{key}` due to {reason}.")
    return "\n".join(lines) + "\n"
