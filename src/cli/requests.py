"""Validate and execute native requests for the CLI and MCP."""

from pathlib import Path

from canvas.core import mpi
from canvas.io.config_paths import check_output_path
from canvas.io.json_files import atomic_write, read_json


VERSIONS = {
    "schema_version": ("calculation", "1.0"),
    "md_analysis_version": ("md_analysis", 1),
    "md_concat_version": ("md.concat", 1),
    "analysis_version": ("analyze", 1),
    "plot_request_version": ("replot", 1),
    "workflow_version": ("workflow", "1.0"),
    "workflow_inspection_version": ("workflow_inspection", 1),
    "active_learning_version": ("active_learning", 2),
}


def identify(document):
    """Return the request family and canonical public operation."""
    from canvas.cli.discovery import operations

    if not isinstance(document, dict):
        raise ValueError("Request must be a JSON object.")
    selectors = document.keys() & VERSIONS.keys()
    if len(selectors) != 1:
        raise ValueError("Request must declare exactly one recognized version.")
    selector = next(iter(selectors))
    family, version = VERSIONS[selector]
    if type(document[selector]) is not type(version) or document[selector] != version:
        raise ValueError(f"{selector} must be {version!r}.")
    if family == "calculation":
        system = document.get("system")
        task = system.get("task_type") if isinstance(system, dict) else None
        names = [task] if isinstance(task, str) else task
        catalog = operations()
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str)
            or catalog.get(name, {}).get("family") != "calculation"
            for name in names
        ):
            raise ValueError("system.task_type requires canonical calculation IDs.")
        return family, names[0] if len(names) == 1 else "calculation.sequence"
    if family == "md_analysis":
        operation = f"md.{document.get('analysis')}"
    elif family == "active_learning":
        operation = f"active_learning.{document.get('command')}"
    elif family == "workflow_inspection":
        operation = f"workflow.{document.get('operation')}"
    else:
        operation = family
    if operation not in operations() or (
        family == "workflow_inspection"
        and operation not in {"workflow.status", "workflow.summary"}
    ):
        raise ValueError(f"Unknown request operation {operation!r}.")
    return family, operation


def _path(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A nonempty file path is required.")
    return (base / Path(value).expanduser()).resolve()


def _artifact(path):
    return {"path": str(Path(path).resolve())}


def _calculation(params, source, receipt, check, resume, result_data, observe):
    from canvas.io.config import from_config, preflight_calculation
    from canvas.io.plot_data import record_outputs, receipt_data

    from canvas.io.config_paths import check_results

    preflight = {}
    task_settings = []

    def inspect_input(event, *values):
        if event == "input_files":
            mpi.verify_files(values[0])
        if not check:
            if observe is not None:
                observe(event, *values)
            return
        if event == "task":
            from canvas.cli.inspection import task_settings as settings

            name, resolved, _, _ = values
            task_settings.append(dict(task=name, parameters=settings(name, resolved)))
        elif event == "potential":
            preflight["uses_potential"] = bool(values[1])
        if event == "structure":
            from canvas.io.config import _configured_periodicity
            from canvas.io.quality_inputs import structure_checks

            initial = _configured_periodicity(source, params, values[0])
            preflight["structure_checks"] = structure_checks(initial)
        if observe is not None:
            observe(event, *values)

    preflight_calculation(
        params, source, receipt=receipt,
        observe=inspect_input if check or mpi.current() else observe,
    )
    if not check:
        for task in params["task_type"]:
            scope = params.get("__task_parameters__", {}).get(task, {})
            check_results(
                {**params, **scope, "task_type": task}, sources=[source],
                receipt=receipt, resume=resume,
            )
    if check:
        preflight["resolved_tasks"] = task_settings
        return preflight, []
    structure = from_config(str(source), parameters=params)
    with record_outputs(archive_plots=bool(receipt)) as records:
        try:
            structure.calculate.run(**({"resume_calc": True} if resume else {}))
        except Exception as error:
            if records["tasks"] and "delivery" in records["tasks"][-1]:
                failure = dict(result_version=2, status="failed", error=str(error),
                               operation=params["task_type"][-1], artifacts=[],
                               data=receipt_data(records, receipt))
                if receipt is not None:
                    atomic_write(receipt, failure)
                error.canvas_receipt = failure
            raise
    data = receipt_data(records, receipt)
    if result_data == "full":
        from canvas.md.analysis import _to_json

        arrays = records["_arrays"]
        if sum(value.size for value in arrays.values()) <= 10000:
            data["array_values"] = _to_json(arrays)
        else:
            data["array_values"] = None
            data["array_values_reason"] = "Inline array limit exceeded."

    files = {name for task in records["tasks"] for name in task["files"]}
    files.update(row["file"] for row in records["plots"])
    if data.get("array_file") and receipt is not None:
        files.add(str(receipt.parent / data["array_file"]))
    return data, [_artifact(path) for path in sorted(files)]


@mpi.collective
def execute(document, base, *, source=None, check=False, resume=False,
            receipt=None, overrides=None, result_data="summary", allow_nested_train=None,
            allow_campaign_train=True, observe=None):
    """Return an execution envelope and use the exact same path for preflight."""
    from canvas.io.config import read_calculation_input, read_input
    from canvas.io.json_config import _effective_request, parse_json_config

    base = Path(base).resolve()
    if document is None:
        if source is None:
            raise ValueError("A request document or INI source is required.")
        family, operation = "calculation", None
    else:
        family, operation = identify(document)
    if mpi.current() and family not in ("calculation", "workflow"):
        raise ValueError(f"{family} cannot run under MPI")
    if result_data not in {"summary", "full"} or (
        result_data == "full" and family != "calculation"
    ):
        raise ValueError("This operation supports summary results and artifact references.")
    if resume and family not in {"calculation", "workflow"}:
        raise ValueError("Use the native request settings for this operation; --resume is unavailable.")
    if receipt is not None:
        receipt = Path(receipt).resolve()
        if receipt.suffix != ".json":
            raise ValueError("--result-file requires a .json destination.")
        check_output_path(receipt, [source])
    if check and receipt is not None:
        raise ValueError("--result-file is unavailable during validation.")

    status = "validated" if check else "succeeded"
    data, artifacts = {}, []
    explicit = read_input(str(source), explicit_only=True) if document is None else {}
    if explicit.get("task_type") == ["active_learning"]:
        if mpi.current():
            raise ValueError("Active learning cannot launch nested MPI jobs")
        from canvas.active_learning.input_deck import execute_deck

        operation, data, paths = execute_deck(
            explicit, source, check=check, resume=resume, receipt=receipt,
        )
        artifacts = [_artifact(path) for path in paths]
    elif family == "calculation":
        if mpi.current() and source is not None:
            mpi.verify_files([source])
        if document is None:
            params = read_calculation_input(source, overrides=overrides)
        else:
            if overrides and source is not None:
                document = _effective_request(source, overrides=overrides)
            params = parse_json_config(
                document, base_dir=base, source_path=source, validate=False,
            )
        tasks = params["task_type"]
        if allow_nested_train is False and "train" in tasks and not check:
            raise ValueError("Training requires explicit MCP authorization.")
        operation = tasks[0] if len(tasks) == 1 else "calculation.sequence"
        if receipt is None and params.get("result_json_file") and not check:
            receipt = Path(params["result_json_file"]).resolve()
            if receipt.suffix != ".json":
                raise ValueError("system.result_json_file requires a .json destination.")
        data, artifacts = _calculation(
            params, source or base / "task.json", receipt, check, resume, result_data, observe,
        )
        if check:
            from canvas.cli.inspection import calculation_report

            data["settings"] = calculation_report(
                document, params, explicit, base, data.pop("resolved_tasks"),
                data.pop("uses_potential", False), source,
            )
            if overrides and document is None:
                # Legacy decks are flat. A scoped trajectory override can
                # affect multiple stages, so keep the exact overlay for replay.
                data["settings"]["replay_overrides"] = overrides
                data["settings"]["reason"] = "Replay this INI with replay_overrides."
    elif family == "workflow":
        from canvas.workflow import WorkflowEngine

        use_file = source is not None and Path(source).suffix.lower() == ".json"
        engine = WorkflowEngine(source if use_file else document, base_dir=base)
        if document is not None:
            from canvas.io.config_paths import overwrite_enabled

            engine.overwrite_results = overwrite_enabled(document)
        if receipt is not None:
            engine._check_receipt_path(receipt, source)
        if check:
            data = engine.preview_resume() if resume else {"nodes": engine.check()}
            if observe is not None:
                observe("input_files", engine.input_files())
                observe("workflow", engine.definition)
        else:
            if allow_nested_train is False and _has_training_node(engine.definition):
                raise ValueError("Workflow training requires explicit MCP authorization.")
            result = engine.run(resume=resume)
            data = {"workflow_state": str(result.state_file), "nodes": {
                name: {field: record[field] for field in (
                    "status", "artifact_file", "work_directory", "error", "reused",
                ) if field in record}
                for name, record in result.nodes.items()
            }}
            for row in data["nodes"].values():
                if row.get("work_directory"):
                    directory = Path(row["work_directory"])
                    row["plot_data"] = sorted(
                        str(path) for path in directory.rglob("*.plot.json")
                    )
            artifacts = [_artifact(result.state_file)]
            artifacts.extend(_artifact(record["artifact_file"])
                             for record in result.nodes.values()
                             if record.get("artifact_file"))
            if not result.success:
                status = "failed"
    elif family == "workflow_inspection":
        from canvas.workflow.reporting import inspect_status, state_path

        if set(document) != {"workflow_inspection_version", "operation", "run"}:
            raise ValueError("Workflow inspection requires operation and run.")
        path = state_path(_path(base, document["run"]))
        if operation == "workflow.status":
            data = inspect_status(path)
        else:
            data = read_json(path.parent / "summary.json")
        if receipt is not None:
            check_output_path(receipt, [path, path.parent / "summary.json"])
    elif family == "md_analysis":
        from canvas.md.__main__ import _run_cli
        from canvas.md.request import arguments

        args = arguments(document, base, protected=(source, receipt))
        target = Path(args[args.index("--analysis-out") + 1])
        try:
            code = _run_cli(args, analysis_envelope=True, validate_only=check)
        except SystemExit as exc:
            raise ValueError(f"Offline MD rejected the request (exit {exc.code}).") from exc
        if code:
            raise ValueError(f"Offline MD failed (exit {code}).")
        if check:
            import json

            data["settings"] = {
                "analysis_params": json.loads(args[args.index("--analysis-params") + 1]),
                "arguments": args,
            }
        if check and observe is not None:
            observe("md", args, document)
            observe("input_files", [
                _path(base, name) for name in document.get("trajectories", [])
            ])
        if not check:
            data = {"property": operation.split(".", 1)[1], "analysis_output": str(target)}
            if operation in {"md.rdf", "md.msd_fit", "md.diffusion_diagnostics"}:
                from canvas.io.result_diagnostics import diagnostic

                data["scientific_diagnostic"] = diagnostic(operation, read_json(target))
            artifacts = [_artifact(target)]
            extra = document.get("analysis_params", {}).get("output")
            if extra:
                artifacts.append(_artifact(_path(base, extra)))
    elif family == "md.concat":
        from canvas.md.trajectory import concat_extxyz_files, inspect_extxyz_segments

        paths = document.get("trajectories")
        if set(document) != {"md_concat_version", "trajectories", "output"} or (
            not isinstance(paths, list) or not paths
        ):
            raise ValueError("Concatenation requires trajectories and output.")
        paths = [_path(base, path) for path in paths]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        target = _path(base, document["output"])
        if check and observe is not None:
            observe("input_files", paths)
        check_output_path(target, [*paths, source, receipt])
        if receipt is not None:
            check_output_path(receipt, paths)
        if not check:
            concat_extxyz_files(paths, target)
            artifacts = [_artifact(target)]
        data = inspect_extxyz_segments(paths) if check else {"segments": len(paths)}
    elif family == "analyze":
        from canvas.analysis_tools import analyze

        if set(document) != {"analysis_version", "tool", "payload"}:
            raise ValueError("Expected analysis_version, tool and payload")
        data = analyze(document["tool"], document["payload"], check=check)
    elif family == "replot":
        from canvas.io.replot import render_request

        outputs = render_request(document, base, validate_only=check,
                                 request_path=source, protected_paths=(receipt,),
                                 observe=observe if check else None)
        artifacts = [_artifact(path) for path in outputs]
    else:
        from canvas.active_learning.request import run

        data, paths = run(document, base, check=check, protected=(source, receipt),
                          allow_campaign_train=allow_campaign_train, observe=observe)
        artifacts = [_artifact(path) for path in paths]
        if not check and operation == "active_learning.campaign":
            from canvas.io.result_diagnostics import diagnostic

            data["scientific_diagnostic"] = diagnostic(operation, data)
        status = data.get("request_status", status)
    if check and document is not None and family != "calculation":
        # Retain required envelopes. Optional nulls may be meaningful to the
        # request validator, so only omit documented empty analysis sections.
        replay = dict(document)
        if family == "md_analysis":
            for key in ("trajectory_options", "analysis_params", "execution"):
                if replay.get(key) == {}:
                    replay.pop(key)
        data = dict(data)
        data.setdefault("settings", {}).setdefault("minimal_request", replay)
    result = {"result_version": 2, "operation": operation, "status": status,
              "data": data, "artifacts": artifacts}
    if receipt is not None:
        atomic_write(receipt, result)
    return result



def _has_training_node(value):
    """Find training inside normalized calculation, map or nested workflows."""
    if isinstance(value, dict):
        return value.get("task_type") == "train" or any(
            _has_training_node(item) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_has_training_node(item) for item in value)
    return False
