"""Matched material benchmarks with explicit reference scope and missing data."""

from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from canvas.io.checkpoint import sanitize_for_json
from canvas.io.json_files import atomic_write, digest_file, read_json

from .ranking import metrics
from .registry import _digest


def _case(case, models):
    """One observable on a fixed grid. Never interpolate or convert units."""
    header = {
        k: case[k]
        for k in (
            "id",
            "material",
            "crystal",
            "dimension",
            "property",
            "unit",
            "conditions",
            "source",
            "evidence",
            "elements",
        )
    }
    if (
        not isinstance(header["elements"], list)
        or not header["elements"]
        or not all(isinstance(v, str) and v.strip() for v in header["elements"])
        or not all(
            isinstance(v, str) and v.strip()
            for k, v in header.items()
            if k != "elements"
        )
        or len(set(header["elements"])) != len(header["elements"])
    ):
        raise ValueError(
            "Specify material, element list, geometry, observable and source"
        )
    ref = np.asarray(case["reference"], float)
    gated = "atol" in case or "rtol" in case
    atol, rtol = case.get("atol", 0.0), case.get("rtol", 0.0)
    if (
        not ref.size
        or not np.isfinite(ref).all()
        or not all(type(x) in (int, float) and 0 <= x < np.inf for x in (atol, rtol))
        or (gated and atol == rtol == 0)
        or case["predictions"].keys() - models.keys()
    ):
        raise ValueError(
            "Expected finite reference values, tolerances and known models"
        )
    bounds = atol + rtol * abs(ref)
    rows = []
    for key, entry in case["predictions"].items():
        if entry.get("status", "available") != "available":
            if not entry.get("reason"):
                raise ValueError("Give the reason for excluded predictions")
            rows.append(dict(model=key, status="unavailable", reason=entry["reason"]))
            continue
        x = np.asarray(entry["values"], float)
        if (
            entry["unit"] != header["unit"]
            or x.shape != ref.shape
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"{header['id']}: unmatched units, shape or invalid data")
        delta = abs(x - ref)
        valid = abs(ref) > atol
        # For rtol-only tests a nonzero error at zero reference is a hard veto.
        scaled = np.divide(delta, bounds, out=np.zeros_like(delta), where=bounds > 0)
        ratio = None if np.any((bounds == 0) & (delta > 0)) else float(scaled.max())
        elapsed = entry.get("seconds")
        if elapsed is not None and (
            type(elapsed) not in (int, float) or not 0 < elapsed < np.inf
        ):
            raise ValueError("Use positive elapsed seconds on matched hardware")
        row = dict(
            model=key,
            status="passed" if np.all(delta <= bounds) else "failed",
            **metrics(x, ref),
            ratio=ratio,
            seconds=elapsed,
            max_relative=(
                float((delta[valid] / abs(ref[valid])).max()) if np.any(valid) else None
            ),
            worst=list(np.unravel_index(delta.argmax(), delta.shape)),
        )
        if not gated:
            row.update(status="comparison_only", ratio=None)
        if "baseline" in entry:
            old = np.asarray(entry["baseline"], float)
            margin = entry["regression_margin"]
            if (
                old.shape != ref.shape
                or not np.isfinite(old).all()
                or not 0 <= margin < np.inf
            ):
                raise ValueError("Invalid version baseline or regression margin")
            row["error_increase"] = float((delta - abs(old - ref)).max())
            if row["error_increase"] > margin:
                row["status"] = "regressed"
        rows.append(row)
    if not rows:
        raise ValueError("Declare at least one model or a reason for missing values")
    return dict(header, atol=atol, rtol=rtol, rows=rows)


def _summarize(cases, weight):
    """Only compare complete panels with identical reference IDs and measurements."""
    groups = defaultdict(list)
    scores = defaultdict(list)
    for case in cases:
        for row in case["rows"]:
            name = row["model"]
            for field in (
                "material",
                "crystal",
                "dimension",
                "property",
                "elements",
                "evidence",
            ):
                values = case[field] if field == "elements" else [case[field]]
                for label in values:
                    groups[name, field, label].append(row)
            scores[name].append(row)
    summary = []
    for (model, field, label), rows in sorted(groups.items()):
        valid = [r["ratio"] for r in rows if r.get("ratio") is not None]
        summary.append(
            dict(
                model=model,
                axis=field,
                group=label,
                records=len(rows),
                passed=sum(r["status"] == "passed" for r in rows),
                mean_normalized_max=float(np.mean(valid)) if valid else None,
            )
        )
    ranking = []
    for name, rows in scores.items():
        reasons = sorted({r["status"] for r in rows if r["status"] != "passed"})
        if len(rows) != len(cases):
            reasons.append("incomplete_panel")
        total = (
            sum(r["seconds"] for r in rows)
            if all(r.get("seconds") for r in rows)
            else None
        )
        if weight and not total:
            reasons.append("missing_time")
        ranking.append(
            dict(
                model=name,
                reasons=reasons,
                seconds=total,
                reliability=sum(r["status"] == "passed" for r in rows) / len(cases),
                error=None if reasons else float(np.mean([r["ratio"] for r in rows])),
            )
        )
    scale = (
        max([r["seconds"] or 0 for r in ranking if not r["reasons"]], default=0) or 1
    )
    for row in ranking:
        if not row["reasons"]:
            row["score"] = (1 - weight) * row["error"] + weight * (
                row["seconds"] or 0
            ) / scale
    ranking.sort(key=lambda r: (r.get("score", np.inf), r["model"]))
    return dict(
        groups=summary,
        ranking=ranking,
        selected=ranking[0]["model"] if not ranking[0]["reasons"] else None,
    )


def _publish(folder, report, data):
    """Keep raw data and reference provenance next to the normalized figures."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from canvas.io.plot_runtime import save_plot

    folder.mkdir()
    atomic_write(folder / "inputs.json", data)
    for name in (
        "model_manifest",
        "property_validation",
        "performance",
        "recommendation",
        "physical_checks",
        "applicability",
        "calibration",
        "uncertainty",
    ):
        atomic_write(folder / f"{name}.json", report[name])
    lines = [
        "# CANVAS material benchmark",
        "",
        f"Input SHA-256 `{report['input_sha256']}`",
        "",
        f"Eligible selection: {report['recommendation']['selected'] or 'none'}",
        "",
        "| Material | Property | Model | Reference | Unit | Maximum error | Status |",
        "|---|---|---|---|---|---:|---|",
    ]
    labels = []
    values = []
    colors = []
    for case in report["property_validation"]:
        for row in case["rows"]:
            label = f"{case['id']} / {row['model']}"
            error = row.get("max_abs", row.get("reason"))
            lines.append(
                f"| {case['material']} | {case['property']} | {row['model']} | "
                f"{case['source']} | {case['unit']} | {error} | {row['status']} |"
            )
            labels.append(label + "  " + row["status"])
            values.append(row.get("ratio") if row.get("ratio") is not None else np.nan)
            colors.append("tab:blue" if row["status"] == "passed" else "tab:red")
    lines.extend(["", "## Case conditions", ""])
    for case in report["property_validation"]:
        lines.append(f"- {case['id']} ({case['evidence']}) {case['conditions']}")
    lines.extend(
        [
            "",
            "Missing results prevent selection. See inputs.json for values, "
            "conditions and provenance. Solver agreement is not material accuracy.",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with PdfPages(folder / "report.pdf") as pdf:
        for start in range(0, len(labels), 14):
            s = slice(start, start + 14)
            fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
            try:
                idx = np.arange(len(labels[s]))
                ax.barh(idx, values[s], color=colors[s])
                ax.set_yticks(idx, labels[s], fontsize=8)
                ax.axvline(1, color="black", ls="--")
                ax.set(
                    xlabel="Maximum absolute error / allowed error",
                    title="CANVAS   |   Matched property checks",
                )
                save_plot(fig, folder / "figures" / f"comparison_{start//14+1}.pdf")
                pdf.savefig(fig, bbox_inches="tight")
            finally:
                plt.close(fig)


def _live(data, potential):
    """Use the existing property probes on explicit Cartesian frames only."""
    from canvas.active_learning.properties import Probe

    ids = data.get("live_models")
    if not ids and not any("probe" in c for c in data["cases"]):
        return
    members = getattr(potential, "members", ())
    if (
        not isinstance(ids, list)
        or not members
        or len(ids) != len(members)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Bind each live committee member by ordered model ID")
    for key, model in zip(ids, members):
        card = data["models"][key]
        artifact = model._checkpoint_model_file()
        if (
            card["identity"] != artifact["sha256"]
            or digest_file(model.model_path) != card["identity"]
            or card["head"] != model._calculator.head
        ):
            raise ValueError("Live checkpoint identity or head mismatch")
    probes = []
    for case in data["cases"]:
        if "probe" not in case:
            continue
        if set(ids).intersection(case.get("predictions", {})):
            raise ValueError("Duplicate archived and live model")
        spec = dict(
            case["probe"],
            name=case["id"],
            property=case["property"],
            unit=case["unit"],
            scale=1.0,
        )
        probe = Probe(spec, labelled=False)
        if set(case["elements"]) != set(probe.frames[0].elements):
            raise ValueError("Benchmark host chemistry mismatch")
        if case["dimension"] != f"{sum(probe.frames[0].pbc)}D":
            raise ValueError("Benchmark host dimension mismatch")
        probes.append((case, probe))
    if not probes:
        raise ValueError("No live probes specified")
    for case, probe in probes:
        values = probe.evaluate(potential)
        for key, value in zip(ids, values, strict=True):
            case.setdefault("predictions", {})[key] = dict(
                values=value.tolist(), unit=case["unit"]
            )


PANELS = {
    "all": None,
    "standard": None,
    "phonon": {
        "Gamma",
        "axial IFC3 slice",
        "trial optical modes",
        "auxiliary modes from archived mass-weighted Hessian",
    },
    "mechanics": {
        "Young",
        "bulk modulus",
        "SSNEB",
        "axial third-order modulus",
        "strain energies",
        "axial Cauchy stress",
        "signed sliding energy density relative to AA",
        "sampled minimum reference energy",
    },
    "geometry": {"E", "nearest Si distance", "pbe_d3_a", "pbe_d3_mo_s"},
    "migration": {
        "forward barrier",
        "reverse barrier",
        "central saddle location",
        "SSNEB",
    },
    "transport": {"D-difference", "H-difference", "sigma-difference"},
    "eos": {"sampled energies", "equilibrium volume", "bulk modulus"},
    "pair": {"pair-energy", "radial-force"},
}


def run_suite(cell, potential, settings, folder):
    """Re-evaluate matched archived predictions without loading model paths."""
    if settings.get("live") or settings.get("panel") == "quick":
        from .live import benchmark
        return benchmark(cell, potential, settings)
    panel = settings.pop("panel", None)
    if panel is not None:
        if panel not in PANELS or "suite_file" in settings:
            raise ValueError("Select either a built-in panel or a suite_file")
        settings["suite_file"] = Path(__file__).with_name("materials.json")
    if "suite_file" not in settings:
        raise ValueError("Supply suite_file with matched reference data")
    path = settings.pop("suite_file")
    weight = settings.pop("time_weight", 0.0)
    data = read_json(path)
    if settings or type(weight) not in (float, int) or not 0 <= weight <= 1:
        raise ValueError("Use suite_file and optional time_weight in [0,1]")
    if panel and PANELS[panel]:
        data["cases"] = [c for c in data["cases"] if c["property"] in PANELS[panel]]
        names = {key for c in data["cases"] for key in c["predictions"]}
        data["models"] = {k: v for k, v in data["models"].items() if k in names}
        for field in ("physical_checks", "applicability"):
            data.pop(field, None)
    models = data["models"]
    if not models or not all(
        isinstance(v, dict)
        and isinstance(v.get("identity"), str)
        and v["identity"].strip()
        for v in models.values()
    ):
        raise ValueError("Provide an identity for each archived model")
    if len({(v["identity"], v.get("head")) for v in models.values()}) != len(models):
        raise ValueError("Repeated benchmark model identity")
    _live(data, potential)
    cases = [_case(c, models) for c in data["cases"]]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected nonempty unique benchmark case IDs")
    if weight and not data.get("timing_protocol"):
        raise ValueError("Supply a shared timing_protocol to rank by time")
    if set(models) != {r["model"] for c in cases for r in c["rows"]}:
        raise ValueError("Each model needs at least one record")
    summary = _summarize(cases, weight)
    dest = Path(folder) / ("materials-" + uuid4().hex)
    report = dict(
        input_sha256=digest_file(path),
        directory=dest.name,
        evaluated_sha256=_digest(data),
        model_manifest=models,
        property_validation=cases,
        performance=summary["groups"],
        recommendation=dict(
            ranking=summary["ranking"], selected=summary["selected"], time_weight=weight
        ),
    )
    if panel:
        report.update(
            panel=panel, scope="archived predictions only, not the supplied potential"
        )
        report["recommendation"].update(
            selected=None,
            reason="Historical comparison only. Use a matched live suite for selection.",
        )
    for section in ("physical_checks", "applicability", "calibration", "uncertainty"):
        report[section] = dict(status="not_supplied")
        if section in data:
            report[section] = dict(
                status="archived", value=data[section], digest=_digest(data[section])
            )
    if "observations" in data:
        if "uncertainty" in data or "calibration" in data:
            raise ValueError("Choose archived diagnostics or observations")
        from .error_budget import _audit

        budget = _audit(data["observations"], {})
        report["uncertainty"] = budget
        report["calibration"] = [
            item.get("calibration_curve") for item in budget["groups"]
        ]
    report = sanitize_for_json(report)
    _publish(dest, report, data)
    return report
