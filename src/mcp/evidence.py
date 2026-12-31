"""Read-only synthesis of CANVAS scientific receipts and saved arrays."""

from base64 import b64encode
from html import escape
import io
import json
import math
from pathlib import Path
from textwrap import wrap
from urllib.parse import quote

from canvas.workflow.schema import strict_json_loads

from .artifacts import open_registered, read_array


def receipt_for(server, run_id):
    """Read a bounded receipt and return its original bytes and location."""
    path = server._result_location(run_id)
    return path, open_registered(server.root, path, 8 * 1024 ** 2)


def assess_convergence(settings, observations, observable, unit, absolute_tolerance,
                       relative_tolerance, stable_steps=2, minimum_replicas=1,
                       axes=None, stop_reason=None):
    """Apply native plateau analysis without starting a calculation."""
    from canvas.convergence.assessment import assess_observations

    return assess_observations(
        settings, observations, observable, unit, absolute_tolerance,
        relative_tolerance, stable_steps, minimum_replicas,
        axes=axes, stop_reason=stop_reason,
    )


def compare_phonons(server, first, second, tolerance_thz, require_cartesian_match=False):
    """Apply the native signed-spectrum diagnostic to two recorded paths."""
    import numpy as np

    from canvas.io.result_diagnostics import compare_phonon_spectra

    def arrays(run_id):
        location, encoded = receipt_for(server, run_id)
        receipt = strict_json_loads(encoded)
        rows = [row for row in receipt["data"]["tasks"] if row["task"] == "phonon"]
        if receipt["status"] != "succeeded" or len(rows) != 1:
            raise ValueError("Each receipt must contain one successful phonon calculation.")
        fields, units = rows[0]["arrays"], rows[0].get("units", {})
        if units.get("bands", "THz") != "THz" or units.get("q_coords_frac", "fractional") != "fractional":
            raise ValueError("Use spectra in THz with fractional q coordinates.")
        names = ("q_coords_frac", "bands", "q_coords_cart")
        return [read_array(server.root, location, receipt, fields[name]["key"])
                if name in fields else None for name in names]

    qa, fa, ca = arrays(first)
    qb, fb, cb = arrays(second)
    result = compare_phonon_spectra(qa, fa, qb, fb, tolerance_thz=tolerance_thz)
    cart_state = "unavailable"
    if ca is not None and cb is not None and ca.shape == qa.shape and cb.shape == qb.shape:
        a = ca[np.isfinite(qa).all(axis=1)]
        b = cb[np.isfinite(qb).all(axis=1)]
        if np.isfinite(a).all() and np.isfinite(b).all():
            cart_state = "matched" if np.allclose(a, b, rtol=0, atol=1e-7) else "different"
    if require_cartesian_match and cart_state != "matched":
        raise ValueError("Recorded Cartesian q points are different or unavailable.")
    return {**result, "source_run_ids": [first, second], "cartesian_q_status": cart_state,
            "limitations": ["The default compares fractional paths in the supplied bases.",
                            "Frequencies alone do not identify mode polarizations."]}


def _workspace_ref(server, path):
    try:
        value = server.path(path)
        if value.is_file():
            return str(value.relative_to(server.root))
    except (ValueError, OSError, TypeError):
        pass
    return None


def summarize(server, run_ids, references=(), *, publication=False, figures=()):
    """Bring together execution status, native diagnostics and provenance."""
    from hashlib import sha256

    if not 1 <= len(run_ids) <= 16 or len(set(run_ids)) != len(run_ids):
        raise ValueError("Supply 1 to 16 distinct run IDs.")
    runs = []
    for run_id in run_ids:
        path, encoded = receipt_for(server, run_id)
        receipt = strict_json_loads(encoded)
        native = receipt.get("data", {})
        jobs = server._status(run_id)
        raw_tasks = native.get("tasks", [])
        if not raw_tasks and native.get("scientific_diagnostic"):
            raw_tasks = [dict(native, task=receipt.get("operation"))]
        tasks = []
        for task in raw_tasks:
            tasks.append({
                "task": task["task"],
                "scientific_diagnostic": task.get("scientific_diagnostic"),
                "scalars": task.get("scalars", {}),
                "units": task.get("units", {}),
                "potential": task.get("potential"),
            })
        artifacts = sorted({
            candidate for row in receipt.get("artifacts", [])
            if (candidate := _workspace_ref(server, row.get("path"))) is not None
        })
        missing_artifacts = len({
            row["path"] for row in receipt.get("artifacts", [])
            if isinstance(row.get("path"), str) and _workspace_ref(server, row["path"]) is None
        })
        request_path = path.with_name("request.json")
        request = None
        parameters = {}
        if request_path.is_file():
            raw = strict_json_loads(open_registered(server.root, request_path, 8 * 1024 ** 2))
            if "request" in raw:
                request = str(request_path.relative_to(server.root))
                if publication:
                    deck = raw["request"]
                    if isinstance(deck, dict):
                        sections = {"system", "potential", "execution",
                                    "trajectory_options", "analysis_params"}
                        sections.update(task["task"] for task in tasks)
                        parameters = {k: v for k, v in deck.items()
                                      if k in sections and isinstance(v, dict)}
        runs.append({
            "run_id": run_id, "operation": receipt.get("operation"),
            "execution_status": receipt["status"], "error": receipt.get("error"),
            "receipt": str(path.relative_to(server.root)), "sha256": sha256(encoded).hexdigest(),
            "request": request,
            "input_snapshot": jobs.get("input_snapshot"), "retry_of": jobs.get("retry_of"),
            "tasks": tasks, "artifacts": artifacts[:100],
            "missing_artifacts": missing_artifacts,
            "omitted_artifacts": max(0, len(artifacts) - 100),
            "workflow_nodes": {key: row.get("status")
                               for key, row in native.get("nodes", {}).items()},
        })
        if publication:
            runs[-1]["parameters"] = parameters
    result = {"report_version": 1, "runs": runs, "reference_comparisons": []}
    if publication or figures:
        result["figures"] = _figure_provenance(server, figures)
    for item in references:
        keys = {"run_id", "task_index", "field", "value", "unit", "source"}
        if not isinstance(item, dict) or not keys <= set(item) or set(item) - (keys | {"context", "uncertainty"}):
            raise ValueError("Each reference requires run_id, task_index, field, value, unit and source.")
        if (type(item["value"]) not in (int, float) or not math.isfinite(item["value"])
                or type(item["task_index"]) is not int or item["task_index"] < 0
                or not all(isinstance(item[key], str) and item[key].strip()
                           for key in ("field", "unit", "source"))):
            raise ValueError("A reference needs a finite value, task index, unit and source.")
        if "uncertainty" in item and (type(item["uncertainty"]) not in (float, int)
                or not math.isfinite(item["uncertainty"]) or item["uncertainty"] < 0):
            raise ValueError("Reference uncertainty must be finite and nonnegative.")
        run = next((row for row in runs if row["run_id"] == item["run_id"]), None)
        if run is None or item["task_index"] >= len(run["tasks"]):
            raise ValueError("Reference points to an unreported run or task.")
        task = run["tasks"][item["task_index"]]
        field = item["field"]
        value = task["scalars"].get(field)
        unit = task["units"].get(field)
        context = item.get("context")
        difference, factor = None, None
        if context is None:
            status = "comparable_units" if unit == item["unit"] else "comparison_unavailable"
            factor = 1.0 if status == "comparable_units" else None
        else:
            status = "context_mismatch"
            if not isinstance(context, dict) or set(context) != {"canvas", "reference"} or any(
                not isinstance(side, dict) or not side
                for side in context.values()
            ):
                raise ValueError("Context requires nonempty canvas and reference mappings.")
            if context["canvas"] == context["reference"]:
                factor = _reference_factor(item["unit"], unit)
                status = "caller_matched_context" if factor is not None else "comparison_unavailable"
        if type(value) in (int, float) and factor is not None:
            difference = value - item["value"] * factor
            if not math.isfinite(difference):
                difference = None
        if difference is None and status != "context_mismatch":
            status = "comparison_unavailable"
        result["reference_comparisons"].append({
            **item, "canvas_value": value, "canvas_unit": unit,
            "difference": difference, "reference_to_canvas_factor": factor,
            "status": status,
        })
    return result


def _figure_provenance(server, figures):
    """Bind each figure to a saved archive and the rendering style by digest."""
    from hashlib import sha256

    if len(figures) > 12:
        raise ValueError("Include up to twelve figure references.")
    rows = []
    for entry in figures:
        required = {"file", "data", "style", "caption"}
        if (not isinstance(entry, dict) or set(entry) != required
                or not all(isinstance(entry[k], str) and entry[k].strip() for k in required)
                or len(entry["caption"]) > 800):
            raise ValueError("A figure requires file, data, style and caption.")
        paths = {k: server.path(entry[k]) for k in ("file", "data", "style")}
        record = {"caption": entry["caption"]}
        for key, path in paths.items():
            data = open_registered(server.root, path, 32 * 1024 * 1024)
            if key == "file" and (path.suffix.lower() != ".pdf" or not data.startswith(b"%PDF-")):
                raise ValueError("A publication figure needs a PDF.")
            record[key] = {"path": str(path.relative_to(server.root)),
                           "sha256": sha256(data).hexdigest()}
            if key == "data":
                archive = strict_json_loads(data)
                name = archive.get("arrays")
                if (not archive.get("plot_data_version") or not isinstance(name, str)
                        or Path(name).name != name or not name.endswith(".npz")):
                    raise ValueError("A publication figure needs a saved CANVAS plot archive.")
                sidecar = path.parent / name
                raw = open_registered(server.root, sidecar, 32 * 1024 * 1024)
                digest = sha256(raw).hexdigest()
                if digest != archive.get("arrays_sha256"):
                    raise ValueError("Figure numeric sidecar checksum mismatch.")
                record["arrays"] = {"path": str(sidecar.relative_to(server.root)),
                                    "sha256": digest}
        rows.append(record)
    return rows


def _reference_factor(source, target):
    """Convert like-basis units with an explicit caller-supplied context."""
    if target is None:
        return None
    if source == target:
        return 1.0
    for group in (
        {"eV": 1.0, "meV": 0.001}, {"GPa": 1.0, "MPa": 0.001},
        {"THz": 1.0, "GHz": 0.001}, {"angstrom": 1.0, "nm": 10.0},
        {"ps": 1.0, "fs": 0.001},
    ):
        if source in group and target in group:
            return group[source] / group[target]
    return None


def _quality_lines(check):
    """Render evidence without treating a diagnostic fit as a prediction."""
    quality = check.get("quality") or {}
    yield 0, "Quality · " + quality.get("status", "NOT_CHECKED")
    if quality.get("scope"):
        yield 0, quality["scope"]
    for section in ("inputs", "model", "checks"):
        for field, item in (quality.get(section) or {}).items():
            if not isinstance(item, dict):
                continue
            parts = [field, item.get("status", "NOT_CHECKED")]
            for key in ("value", "limit", "unit", "reason", "reasons", "thresholds"):
                if item.get(key) is not None:
                    parts.append(f"{key} = {item[key]}")
            yield 0, " · ".join(parts)
            if field == "uncertainty" and item.get("estimate"):
                estimate = item["estimate"]
                for key in ("source", "samples", "confidence", "interval", "unit",
                            "assumption"):
                    if estimate.get(key) is not None:
                        yield 0, f"{key} = {estimate[key]}"
            fit = item.get("fit")
            if field == "diffusion_window" and isinstance(fit, dict):
                yield 0, (f"Window {fit.get('time_window_ps')} ps · "
                          f"apparent D = {fit.get('D_cm2_s')} cm²/s · "
                          f"R² = {fit.get('R_squared')}")
    for issue in quality.get("follow_up", {}).get("issues", []):
        yield 0, f"{issue['source']} · {issue['action']}"


def _lines(report, language):
    title, execution, source, scientific, reference, unassessed = (
        ("CANVAS 科研报告", "执行状态", "原始回执", "科学诊断", "参考对照", "未记录判定")
        if language == "zh" else
        ("CANVAS research report", "Execution status", "Source receipt",
         "Scientific diagnostic", "Reference comparison", "No recorded diagnostic")
    )
    yield 1, title
    for run in report["runs"]:
        yield 2, f"{run['operation'] or '—'} · {run['run_id']}"
        yield 0, f"{execution} · {run['execution_status']}"
        yield 0, f"{source} · {run['receipt']}"
        yield 0, f"SHA-256 · {run['sha256']}"
        if run["request"]:
            yield -1, run["request"]
        if "parameters" in run:
            methods = {
                "single_point": "Potential energy and derivatives were evaluated at fixed geometry.",
                "relax": "The supplied geometry was relaxed with the recorded constraints.",
                "eos": "The recorded energy–volume samples were fitted with an equation of state.",
                "phonon": "The harmonic spectrum was obtained from the dynamical matrix.",
                "qha": "Volume-dependent free energies were evaluated in the quasi-harmonic approximation.",
                "replot": "The figure was rendered from existing numerical plot data.",
            }
            if run["operation"] in methods:
                yield 0, methods[run["operation"]]
            for section, values in run["parameters"].items():
                for key, value in sorted(values.items()):
                    yield 0, f"{section}.{key} = {json.dumps(value, ensure_ascii=False)}"
        if run["error"]:
            yield 0, run["error"]
        if language == "en" and not any(
            row["run_id"] == run["run_id"] for row in report["reference_comparisons"]
        ):
            yield 0, "Independent reference not supplied."
        for task in run["tasks"]:
            check = task["scientific_diagnostic"] or {}
            yield 0, f"{scientific} · {task['task']} · {check.get('status', unassessed)}"
            if language == "en":
                yield from _quality_lines(check)
            if "scope" in check:
                yield 0, check["scope"]
            if check.get("latest_observation") is not None:
                yield 0, (f"{check['observable']} = {check['latest_observation']:.10g} "
                          f"{check.get('unit') or ''}".rstrip())
            for name in ("evaluated_settings", "planned_settings", "stop_reason", "recommended"):
                value = task["scalars"].get(name)
                if value is not None:
                    yield 0, f"{name} = {value}"
            potential = task["potential"] or {}
            if potential:
                yield 0, " / ".join(str(potential[key]) for key in
                                   ("backend", "head", "precision", "device") if potential.get(key))
            for field, unit in task["units"].items():
                value = task["scalars"].get(field)
                if type(value) in (int, float):
                    yield 0, f"{field} = {value:.10g} {unit or ''}".rstrip()
        for name, status in run["workflow_nodes"].items():
            yield 0, f"{name} · {status}"
        if run["missing_artifacts"]:
            label = "不可访问的产物" if language == "zh" else "Unavailable artifacts"
            yield 0, f"{label} · {run['missing_artifacts']}"
        for artifact in run["artifacts"]:
            yield -1, artifact
    for row in report["reference_comparisons"]:
        yield 2, f"{reference} · {row['field']}"
        yield 0, f"{row['value']} {row['unit']} · {row['source']}"
        if "uncertainty" in row:
            yield 0, f"Reported reference uncertainty ± {row['uncertainty']} {row['unit']}"
        yield 0, row["status"]
        if row["difference"] is not None:
            yield 0, (f"CANVAS − reference = {row['difference']:.10g} "
                      f"{row['canvas_unit']}")


    for figure in report.get("figures", ()):
        yield 2, "Figure provenance"
        yield 0, figure["caption"]
        for kind in ("file", "data", "arrays", "style"):
            yield -1, figure[kind]["path"]
            yield 0, f"SHA-256 · {figure[kind]['sha256']}"


def render(report, language, output_format):
    """Render saved facts without invoking a scientific solver."""
    if output_format == "json":
        if len(json.dumps(report, ensure_ascii=False, allow_nan=False).encode()) > 512 * 1024:
            raise ValueError("Report exceeds 512 KiB. Reduce the number of runs.")
        return {"format": output_format, "report": report}
    lines = list(_lines(report, language))
    if output_format == "markdown":
        blocks = []
        for level, value in lines:
            if level == -1:
                label = escape(value).replace("[", "&#91;").replace("]", "&#93;")
                blocks.append(f"[{label}](./{quote(value)})")
            else:
                blocks.append(("#" * level + " " if level else "") + escape(value))
        content = "\n\n".join(blocks) + "\n"
    elif output_format == "html":
        elements = {0: "p", 1: "h1", 2: "h2"}
        blocks = []
        for level, value in lines:
            if level == -1:
                blocks.append(f'<p><a href="./{quote(value)}">{escape(value)}</a></p>')
            else:
                tag = elements[level]
                blocks.append(f"<{tag}>{escape(value)}</{tag}>")
        body = "\n".join(blocks)
        content = (f'<!doctype html><html lang="{language}"><meta charset="utf-8">'
                   f"<title>{escape(lines[0][1])}</title><body>{body}</body></html>")
    else:
        if language != "en":
            raise ValueError("Use HTML or Markdown for a Chinese report.")
        from matplotlib import rc_context
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure

        buffer = io.BytesIO()
        rows = [(level, line) for level, value in lines
                for line in wrap(value, width=96) or [""]]
        if len(rows) > 480:
            raise ValueError("PDF report exceeds the page limit. Reduce the number of runs.")
        with rc_context({"pdf.fonttype": 42}), PdfPages(buffer) as pdf:
            for start in range(0, len(rows), 40):
                figure = Figure(figsize=(8.27, 11.69))
                for index, (level, line) in enumerate(rows[start:start + 40]):
                    figure.text(0.07, 0.95 - index * 0.022, line,
                                fontsize=13 if level > 0 else 8.5,
                                weight="bold" if level > 0 else "normal", usetex=False,
                                parse_math=False)
                pdf.savefig(figure)
        content = b64encode(buffer.getvalue()).decode("ascii")
        return {"format": output_format, "encoding": "base64", "content": content}
    if len(content.encode("utf-8")) > 512 * 1024:
        raise ValueError("Report exceeds 512 KiB. Reduce the number of runs.")
    return {"format": output_format, "content": content}
