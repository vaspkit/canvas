"""Local stdio MCP endpoint for the canonical CANVAS request interface."""

import errno
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from canvas.cli.discovery import describe_operation, operations, request_schema
from canvas.cli.requests import identify
from canvas.settings import __version__
from canvas.workflow.artifacts import atomic_write, digest, digest_file
from canvas.workflow.schema import read_json

from . import planning
from .sandbox import external_executable_supported, run_worker, supported


_REQUEST = {
    "request": {"type": "object"},
    "workdir": {"type": "string"},
}
_LIMITS = {
    "max_walltime_s": {"type": "number", "minimum": 0, "maximum": 604800},
    "minimum_free_bytes": {"type": "integer", "minimum": 0},
}
_EXECUTE = {**_REQUEST, "request_id": {"type": "string", "minLength": 1}}
_OPERATION = {"type": "string"}
_INTEGER = {"type": "integer", "minimum": 0}
_SEARCH = {
    key: {"type": "string"}
    for key in ("family", "query", "input_kind", "output_quantity", "cursor")
}
_SEARCH.update(standalone_only={"type": "boolean"},
               limit={"type": "integer", "minimum": 1, "maximum": 1000})
_TOOL_SPECS = {
    "list_operations": ("List canonical operations and available execution modes.",
                        _SEARCH, ()),
    "describe_operation": ("Describe parameters and optionally the JSON Schema.",
                           {"operation": _OPERATION, "include_schema": {"type": "boolean"}},
                           ("operation",)),
    "generate_call_template": (
        "Build a native JSON request or a complete MCP call.",
        {"operation": _OPERATION, "format": {"enum": ["json", "mcp"]},
         "compact": {"type": "boolean"},
         "plan": {"enum": ["materials_properties", "supercell_relax",
                           "trajectory_diffusion"]}}, (),
    ),
    "plan_research": (
        "Draft a native plan from a common materials research question.",
        {"question": {"type": "string"},
         "input_kind": {"enum": ["structure", "trajectory", "plot_data", "table"]},
         "phase_dimension": {"type": "integer", "minimum": 0, "maximum": 3}},
        ("question",),
    ),
    "validate_request": ("Validate inputs with optional authorized model loading or single-point evaluation.",
                         {**_REQUEST, "explain": {"type": "boolean"},
                          "model_check": {"enum": ["static", "load", "single_point"]}},
                         ("request",)),
    "execute_request": ("Execute one validated scientific request.",
                        {**_EXECUTE, **_LIMITS, "async": {"type": "boolean"}}, ("request",)),
    "run_status": ("Read persisted run state and optionally recheck submitted inputs.",
                   {"run_id": {"type": "string"}, "verify_inputs": {"type": "boolean"}},
                   ("run_id",)),
    "list_runs": (
        "Page previously recorded runs.",
        {"after": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 100},
         "status": {"type": "string"}, "operation": {"type": "string"},
         "quantity": {"type": "string"}, "scientific_status": {"type": "string"},
         "input_sha256": {"type": "string"}},
        (),
    ),
    "inspect_reuse": (
        "Check exact request, input, implementation and artifact provenance.",
        {"run_id": {"type": "string"}, "request": {"type": "object"},
         "workdir": {"type": "string"}},
        ("run_id",),
    ),
    "read_slurm_status": (
        "Read an exact job status from saved Slurm accounting.",
        {"file": {"type": "string"}, "job_id": {"type": "string"},
         "sha256": {"type": "string"}},
        ("file", "job_id"),
    ),
    "read_run_log": (
        "Read a byte page of the asynchronous worker log.",
        {"run_id": {"type": "string"}, "start": _INTEGER,
         "count": {"type": "integer", "minimum": 1, "maximum": 32768}},
        ("run_id",),
    ),
    "retry_run": (
        "Retry a stopped asynchronous request under a fresh request ID.",
        {"run_id": {"type": "string"}, "request_id": {"type": "string"},
         "resume": {"type": "boolean"}, **_LIMITS},
        ("run_id", "request_id"),
    ),
    "cancel_run": (
        "Request cancellation at the next safe engine boundary.",
        {"run_id": {"type": "string"}, "attempt": {"type": "integer", "minimum": 1}},
        ("run_id", "attempt"),
    ),
    "workflow_status": ("Inspect node status.", {"run": {"type": "string"}}, ("run",)),
    "workflow_summary": ("Read the workflow summary.", {"run": {"type": "string"}}, ("run",)),
    "resume_workflow": ("Preview or resume a workflow using its original request.",
                        {**_EXECUTE, "preview": {"type": "boolean"}, "async": {"type": "boolean"}}, ("request",)),
    "read_result": ("Read a result receipt by its run ID.",
                    {"run_id": {"type": "string"},
                     "result_data": {"enum": ["summary", "detail", "quality", "evidence"]},
                     "quantity": {"type": "string"}}, ("run_id",)),
    "read_trajectory": (
        "Read saved ExtXYZ frames and report whole-file trajectory checks.",
        {"file": {"type": "string"}, "sha256": {"type": "string"}, "start": _INTEGER,
         "count": {"type": "integer", "minimum": 1, "maximum": 16},
         "atom_start": _INTEGER,
         "atom_count": {"type": "integer", "minimum": 1, "maximum": 128}},
        ("file",),
    ),
    "read_figure": (
        "Read a bounded base64 byte page of a saved PNG or PDF.",
        {"file": {"type": "string"}, "sha256": {"type": "string"}, "start": _INTEGER,
         "count": {"type": "integer", "minimum": 1, "maximum": 32768}},
        ("file",),
    ),
    "plan_batch": (
        "Build a native workflow for a budgeted grid of explicit input settings.",
        {"task": _OPERATION, "structures": {"type": "array", "items": {"type": "string"}},
         "potentials": {"type": "array", "items": {"type": "object"}},
         "output_directory": {"type": "string"},
         "max_jobs": {"type": "integer", "minimum": 1, "maximum": 256},
         "max_workers": {"type": "integer", "minimum": 1, "maximum": 8},
         "parameters": {"type": "object"}, "axes": {"type": "object"},
         "workdir": {"type": "string"}},
        ("task", "structures", "potentials", "output_directory", "max_jobs"),
    ),
    "audit_campaign": (
        "Verify archived committee decisions by static inference on frozen splits.",
        {"request_file": {"type": "string"}, "state_file": {"type": "string"},
         "batch_size": {"type": "integer", "minimum": 1, "maximum": 64},
         "original_root": {"type": "string"},
         "timings": {"type": "boolean"}},
        ("request_file", "state_file"),
    ),
    "compare_model_evidence": (
        "Compare archived energy, force and stress predictions on common labels.",
        {"reference": {"type": "object"},
         "candidates": {"type": "array", "minItems": 1, "maxItems": 64,
                        "items": {"type": "object"}},
         "limits": {"type": "object"}},
        ("reference", "candidates"),
    ),
    "assess_convergence": (
        "Assess an archived single-axis or joint parameter scan.",
        {"settings": {"type": "array", "minItems": 1, "maxItems": 128,
                       "items": {"anyOf": [
                           {"type": "number"},
                           {"type": "array", "items": {"type": "integer"}},
                           {"type": "array", "minItems": 3, "maxItems": 3,
                            "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                      "items": {"type": "integer"}}},
                       ]}},
         "axes": {"type": "object"},
         "stop_reason": {"enum": ["scan_complete", "target_reached", "cancelled",
                                  "setting_budget", "walltime_budget"]},
         "observations": {"type": "array", "items": {"type": "array"}},
         "observable": {"type": "string"}, "unit": {"type": "string"},
         "minimum_replicas": {"type": "integer", "minimum": 1, "maximum": 64},
         "stable_steps": {"type": "integer", "minimum": 1, "maximum": 127},
         "absolute_tolerance": {"type": "number", "minimum": 0},
         "relative_tolerance": {"type": "number", "minimum": 0}},
        ("settings", "observations", "observable", "unit",
         "absolute_tolerance", "relative_tolerance"),
    ),
    "compare_phonons": (
        "Compare two saved signed frequency sets on the same fractional q path.",
        {"first": {"type": "string"}, "second": {"type": "string"},
         "tolerance_thz": {"type": "number", "minimum": 0},
         "require_cartesian_match": {"type": "boolean"}},
        ("first", "second", "tolerance_thz"),
    ),
    "report_result": (
        "Build a report from existing receipts and optional numeric reference values.",
        {"run_ids": {"type": "array", "items": {"type": "string"}},
         "references": {"type": "array", "items": {"type": "object"}},
         "publication": {"type": "boolean"},
         "figures": {"type": "array", "items": {"type": "object"}},
         "language": {"enum": ["en", "zh"]},
         "format": {"enum": ["json", "markdown", "html", "pdf"]}},
        ("run_ids",),
    ),
    "read_artifact": (
        "Read a bounded page of a registered numerical result array.",
        {"run_id": {"type": "string"}, "artifact_id": {"type": "string"},
         "array": {"type": "string"}, "axis": _INTEGER, "start": _INTEGER,
         "stop": _INTEGER, "sha256": {"type": "string"}},
        ("run_id", "artifact_id", "array"),
    ),
}


def _example(arguments, name):
    return {"name": name, "arguments": arguments}


def _call_examples():
    document = {
        "schema_version": "1.0",
        "system": {"task_type": "single_point", "input_structure": "POSCAR"},
        "potential": {"potential_type": "lj"},
        "single_point": {},
    }
    return {
        "list_operations": {"family": "calculation"},
        "describe_operation": {"operation": "single_point", "include_schema": True},
        "generate_call_template": {"operation": "single_point", "format": "mcp"},
        "plan_research": {"question": "Plan thermal expansion and elastic properties",
                          "input_kind": "structure", "phase_dimension": 3},
        "validate_request": {"request": document},
        "execute_request": {"request": document},
        "workflow_status": {"run": "workflow_output"},
        "workflow_summary": {"run": "workflow_output"},
        "resume_workflow": {"request": describe_operation("workflow")["template"]},
        "read_result": {"run_id": "RUN_ID"},
        "run_status": {"run_id": "RUN_ID"},
        "cancel_run": {"run_id": "RUN_ID", "attempt": 1},
        "list_runs": {"limit": 20},
        "inspect_reuse": {"run_id": "RUN_ID"},
        "read_slurm_status": {"file": "accounting.tsv", "job_id": "1918"},
        "read_run_log": {"run_id": "RUN_ID", "start": 0},
        "retry_run": {"run_id": "RUN_ID", "request_id": "new-request-id"},
        "read_trajectory": {"file": "trajectory.extxyz", "count": 2},
        "read_figure": {"file": "rdf.pdf"},
        "plan_batch": {"task": "single_point", "structures": ["POSCAR"],
                       "potentials": [{"potential_type": "mace", "potential_file": "model.model"}],
                       "output_directory": "batch", "max_jobs": 1},
        "audit_campaign": {"request_file": "campaign.request.json",
                           "state_file": "campaign/campaign.json"},
        "compare_model_evidence": {
            "reference": {"sha256": "0" * 64, "frames": 1,
                          "labels": {"force_eV_A": [0.1, 0.0, 0.0]}},
            "candidates": [{
                "id": "candidate", "model": {"sha256": "1" * 64},
                "reference_sha256": "0" * 64,
                "predictions": {"force_eV_A": [0.12, 0.0, 0.0]},
            }],
        },
        "assess_convergence": {
            "settings": [1, 2, 3], "observations": [[10.0], [10.01], [10.02]],
            "observable": "bulk_modulus", "unit": "GPa",
            "absolute_tolerance": 0.05, "relative_tolerance": 0.0,
        },
        "compare_phonons": {"first": "RUN_ID_A", "second": "RUN_ID_B", "tolerance_thz": 0.02},
        "report_result": {"run_ids": ["RUN_ID"], "format": "markdown"},
        "read_artifact": {"run_id": "RUN_ID", "artifact_id": "result_arrays",
                          "array": "0_forces"},
    }


def _tools():
    examples = _call_examples()
    return [
        {
            "name": name, "description": description,
            "inputSchema": {
                "type": "object", "properties": properties,
                "required": list(required), "additionalProperties": False,
                "examples": [examples[name]],
                **({"oneOf": [{"required": ["operation"]}, {"required": ["plan"]}]}
                   if name == "generate_call_template" else {}),
            },
            "_meta": {"canvas/callExample": _example(examples[name], name)},
            "annotations": {"readOnlyHint": name not in {"execute_request", "resume_workflow", "cancel_run", "retry_run"}},
        }
        for name, (description, properties, required) in _TOOL_SPECS.items()
    ]


def _check_arguments(name, arguments):
    _, properties, required = _TOOL_SPECS[name]
    if not isinstance(arguments, dict) or set(required) - arguments.keys() or (
        arguments.keys() - properties.keys()
    ):
        raise ValueError(f"Unexpected or missing arguments for {name}.")
    types = {"string": (str,), "object": (dict,), "boolean": (bool,),
             "integer": (int,), "number": (int, float), "array": (list,)}
    for key, value in arguments.items():
        spec = properties[key]
        if ("enum" in spec and value not in spec["enum"]) or (
            "type" in spec and type(value) not in types[spec["type"]]
        ) or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Invalid argument {key!r} for {name}.")
        if type(value) in (int, float) and not (
            spec.get("minimum", value) <= value <= spec.get("maximum", value)
        ):
            raise ValueError(f"Invalid argument {key!r} for {name}.")
        item_schema = spec.get("items", {})
        item_types = item_schema.get("anyOf", [item_schema])
        allowed_types = tuple(
            cls for option in item_types for cls in types.get(option.get("type"), ())
        )
        if allowed_types and any(type(item) not in allowed_types for item in value):
            raise ValueError(f"Invalid array item in {key!r} for {name}.")


def _is_workspace_symlink(path):
    """A long scalar like an explicit k-point list cannot be a directory entry."""
    try:
        return path.is_symlink()
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        return False


class _Server:
    def __init__(self, root, *, allow_execute, allowed, vasp_executable):
        from canvas.potentials.dft.vasp import VASP_TASKS

        if root is None:
            raise ValueError("--mcp requires --root DIR.")
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("--root must be a directory.")
        self.catalog = operations()
        self.allow_execute = allow_execute
        if allowed and not allow_execute:
            raise ValueError("--allow-operation requires --allow-execute.")
        if allowed and set(allowed) - (self.catalog.keys() | {"calculation.sequence"}):
            raise ValueError("Unknown --allow-operation value.")
        self.allowed = set(allowed or ())
        self.vasp = self.path(vasp_executable) if vasp_executable is not None else None
        if self.vasp is not None and (
            not self.vasp.is_file() or not os.access(self.vasp, os.X_OK)
            or not self.allowed.intersection(
                VASP_TASKS
                | {"active_learning.label-vasp", "workflow", "calculation.sequence"}
            )
        ):
            raise ValueError("VASP requires an approved executable and operation.")
        self.vasp_sha256 = digest_file(self.vasp) if self.vasp is not None else None
        self.results = self.root / ".canvas-mcp"
        self.trajectory_indexes = {}

    def path(self, value, base=None):
        target = ((base or self.root) / Path(value).expanduser()).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError("Path is outside the authorized workspace.")
        return target

    def enabled(self, operation):
        if not supported() or not self.allow_execute:
            return False
        if operation == "active_learning.label-vasp":
            return (operation in self.allowed and self.vasp is not None
                    and external_executable_supported())
        restricted = (
            operation.startswith("active_learning.") or operation in {
                "train", "workflow", "calculation.sequence",
            }
        )
        return operation in self.allowed if self.allowed or restricted else True

    def _result_location(self, run_id):
        if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
            raise ValueError("Invalid run ID.")
        location = self.results / run_id / "result.json"
        if self.path(location) != location:
            raise ValueError("Result location may not be a symlink.")
        return location

    def _run(self, request, workdir=".", request_id=None, *, check=False, resume=False,
             explain=False, background=False, model_check="static", retry_of=None,
             limits=None):
        from . import history, jobs

        from canvas.core import mpi

        if mpi.current():
            raise ValueError(
                "Start a single MCP server, with CANVAS_MCP_MPI_PROCS for MPI workers"
            )
        family, operation = identify(request)
        if limits and not background:
            raise ValueError("Job limits require asynchronous execution.")
        if resume and family != "workflow" and retry_of is None:
            raise ValueError("resume_workflow requires a workflow JSON request.")
        if not check and not self.enabled(operation):
            raise ValueError(f"Execution is disabled for {operation}.")
        if background and not jobs.asynchronous(family, operation):
            raise ValueError(f"Asynchronous execution is unavailable for {operation}.")
        base = self.path(workdir)
        if not base.is_dir() or self.results == base or self.results in base.parents:
            raise ValueError("workdir must be an existing workspace directory.")
        executable = None
        if (operation == "active_learning.campaign" and not check
                and "sampling" in request["parameters"]["settings"]
                and not self.enabled("active_learning.explore")):
            raise ValueError("Campaign sampling requires active_learning.explore")
        if operation == "active_learning.campaign" and not check:
            prod = request["parameters"]["settings"].get("production")
            if prod is not None:
                task = prod.get("task") if isinstance(prod, dict) else None
                if task == "ssneb":
                    task = "neb"
                from canvas.io.risk import SCREENED_SCANS

                supported_tasks = SCREENED_SCANS | {"md", "relax", "neb"}
                if (not isinstance(task, str) or task not in supported_tasks
                        or not self.enabled(task)):
                    raise ValueError("Production requires approval for its calculation task")
        live = (request.get("parameters", {}).get("settings", {}).get("vasp")
                if operation == "active_learning.campaign" else None)
        backend = request.get("potential")
        direct_vasp = isinstance(backend, dict) and backend.get("potential_type") == "vasp"
        if direct_vasp and not check and (background or self.vasp is None):
            raise ValueError("VASP requires synchronous execution and approval")
        if operation == "active_learning.label-vasp" or live is not None:
            if not check and not self.enabled("active_learning.label-vasp"):
                raise ValueError("Live VASP requires active_learning.label-vasp")
            if background:
                raise ValueError("Use synchronous execution for live VASP")
            settings = live if live is not None else request["parameters"]["settings"]
            executable = self.path(settings["executable"], base)
            if not check and (
                executable != self.vasp or digest_file(executable) != self.vasp_sha256
            ):
                raise ValueError("The VASP executable does not match the startup approval.")
        elif not check and operation in self.allowed and (
            family == "workflow" or direct_vasp
        ):
            if self.vasp is not None:
                if digest_file(self.vasp) != self.vasp_sha256:
                    raise ValueError("The approved VASP executable has changed")
                executable = self.vasp
        self._check_paths(request, base)
        arguments = {
            "document": request, "base": str(base), "check": check, "resume": resume,
            "allow_nested_train": "train" in self.allowed,
            "allow_campaign_train": "active_learning.train" in self.allowed,
        }
        if check:
            if model_check != "static":
                if family not in {"calculation", "calculation.sequence"}:
                    raise ValueError("Runtime model preflight requires a calculation request.")
                if not self.enabled("single_point"):
                    raise ValueError("Runtime model preflight requires single_point execution approval.")
                arguments["model_check"] = model_check
            if explain:
                arguments["details"] = {"checks": []}
            result = run_worker(arguments, self.root, base)
            if explain:
                result["preflight"]["execute_allowed"] = self.enabled(operation)
                if operation == "active_learning.campaign" and result["status"] == "validated":
                    settings = request["parameters"]["settings"]
                    result["preflight"]["campaign"] = {
                        "label_budget": settings["label_budget"],
                        "max_rounds": settings["max_rounds"],
                        "training_allowed": self.enabled("active_learning.train"),
                    }
            return result

        identity_fields = {"request": request, "workdir": str(base), "resume": resume}
        if retry_of is not None:
            identity_fields["retry_of"] = retry_of
        if limits:
            identity_fields["limits"] = limits
        identity = digest(identity_fields)
        run_id = digest(request_id)[:32] if request_id is not None else uuid4().hex
        receipt = self._result_location(run_id)
        record_path = receipt.with_name("request.json")
        if record_path.exists():
            if read_json(record_path)["identity"] != identity:
                raise ValueError("request_id already belongs to a different request.")
            if receipt.with_name("job.json").is_file():
                state = jobs.status(self.root, receipt, verify_inputs=True)
                if background or not receipt.is_file() or state["inputs_changed"]:
                    return state
            if receipt.is_file():
                previous = read_json(receipt)
                if previous["status"] == "succeeded":
                    verification = self._verified_reuse(receipt)
                    if not verification["eligible"]:
                        reasons = ", ".join(verification["reasons"])
                        raise ValueError(f"Cannot reuse this request ID ({reasons}). "
                                         "Read the historical result or submit a fresh ID.")
                    return {**previous, "run_id": run_id, "reused": True}
                return {**previous, "run_id": run_id}
            raise ValueError("An interrupted execution owns this request ID; inspect its artifacts.")
        preflight_arguments = {**arguments, "check": True, "snapshot_root": str(self.root)}
        preflight = run_worker(preflight_arguments, self.root, base)
        if preflight["status"] != "validated":
            return preflight
        if self.path(self.results) != self.results:
            raise ValueError("MCP state directory may not be a symlink.")
        with jobs.work_directory_lease(self.results, base) as work_fd:
            try:
                receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
            except FileExistsError as error:
                raise ValueError("This request ID is already being registered; retry it.") from error
            record = {
                "identity": identity, "request": request, "workdir": str(base),
                "authorized_operation": operation, "resume": resume,
                "input_snapshot": preflight["input_snapshot"],
                "implementation": history.implementation(),
            }
            if retry_of is not None:
                record["retry_of"] = retry_of
            atomic_write(record_path, record)
            if background:
                return jobs.submit(self.root, receipt, arguments, operation,
                                   preflight["input_snapshot"], retry_of=retry_of,
                                   work_fd=work_fd, limits=limits)
            result = run_worker(
                {**arguments, "receipt": str(receipt), "snapshot_root": str(self.root),
                 "expected_inputs": preflight["input_snapshot"]}, self.root,
                base, write=True, executable=executable,
                executable_sha256=self.vasp_sha256, vasp_tasks=self.allowed,
            )
            if not receipt.exists():
                atomic_write(receipt, result)
            history.register(self.root, receipt, result)
            return {**result, "run_id": run_id}

    def _verified_reuse(self, receipt, candidate=None):
        """Confirm that native preflight still resolves the original inputs."""
        from .history import inspect

        result = inspect(self.root, receipt, candidate_identity=candidate)
        if result["eligible"]:
            base = self.path(result["workdir"])
            current = run_worker({
                "document": result["request"], "base": str(base),
                "check": True, "resume": result["resume"], "snapshot_root": str(self.root),
            }, self.root, base)
            if current["status"] != "validated" or current["input_snapshot"] != result["inputs"]:
                result["eligible"] = False
                result["reasons"].append("resolved_inputs_or_preflight_changed")
        return result

    def _check_paths(self, value, base):
        # Explicit path values receive a useful diagnostic. The worker sandbox
        # also checks paths read from external artifact manifests.
        if isinstance(value, dict):
            for key, item in value.items():
                self._check_paths(key, base)
                self._check_paths(item, base)
        elif isinstance(value, list):
            for item in value:
                self._check_paths(item, base)
        elif isinstance(value, str) and not value.startswith("@") and (
            value.startswith(("/", ".", "~")) or "/" in value
            or _is_workspace_symlink((base or self.root) / value)
        ):
            if "\n" in value or "\r" in value:
                return
            leading = value.split("/", 1)[0]
            if leading.endswith(":"):
                return
            path = self.path(value, base)
            if path == self.results or self.results in path.parents:
                raise ValueError("Request references the reserved MCP state directory.")

    def _read(self, name, args):
        from canvas.workflow.schema import strict_json_loads

        from .artifacts import array_catalog, open_registered, read_page

        run_id = args["run_id"]
        location = self._result_location(run_id)
        if name == "read_result" and args.get("result_data", "summary") == "summary" and (
            "quantity" not in args
        ):
            return {**read_json(location), "run_id": run_id}
        receipt = strict_json_loads(open_registered(self.root, location, 8 * 1024 ** 2))
        if name == "read_result" and args.get("result_data") == "evidence":
            from canvas.database.receipts import evidence_for

            return {"run_id": run_id, **evidence_for(receipt, args.get("quantity"))}
        if name == "read_result" and args.get("result_data") == "quality":
            from canvas.io.review import review_receipt

            if "quantity" in args:
                raise ValueError("Use detail for quantity queries.")
            return {"run_id": run_id, **review_receipt(receipt)}
        if name == "read_artifact":
            options = {key: value for key, value in args.items() if key != "run_id"}
            return {"run_id": run_id, **read_page(self.root, location, receipt, **options)}
        result = {**receipt, "run_id": run_id, "readable_arrays": array_catalog(receipt)}
        result["scientific_checks"] = [
            {"task": task["task"], "source": f"/data/tasks/{index}",
             **task["scientific_diagnostic"]}
            for index, task in enumerate(receipt.get("data", {}).get("tasks", []))
            if "scientific_diagnostic" in task
        ]
        if "quantity" in args:
            quantity = args["quantity"]
            result = {key: value for key, value in result.items() if key != "data"}
            result["quantity"] = quantity
            result["matches"] = [
                {"task_index": index, "source": f"/data/tasks/{index}/{kind}/{quantity}",
                 "value": task[kind][quantity], "unit": task.get("units", {}).get(quantity)}
                for index, task in enumerate(receipt.get("data", {}).get("tasks", []))
                for kind in ("scalars", "arrays") if quantity in task.get(kind, {})
            ]
        return result

    def _status(self, run_id, verify_inputs=False):
        from . import jobs
        from .artifacts import open_registered
        from canvas.workflow.schema import strict_json_loads

        location = self._result_location(run_id)
        if location.with_name("job.json").is_file():
            return jobs.status(self.root, location, verify_inputs=verify_inputs)
        if location.is_file():
            result = strict_json_loads(open_registered(self.root, location, 8 * 1024 ** 2))
            return {"run_id": run_id, "status": result["status"],
                    "operation": result.get("operation"), "attempt": 1,
                    "input_snapshot": None}
        raise ValueError("No status is available for this run.")

    def _retry(self, run_id, request_id, resume=False, **limits):
        from .artifacts import open_registered
        from canvas.workflow.schema import strict_json_loads

        location = self._result_location(run_id)
        if not location.with_name("job.json").is_file():
            raise ValueError("Retry requires an asynchronous run.")
        state = self._status(run_id, verify_inputs=True)
        if state["status"] not in {"cancelled", "failed", "interrupted"}:
            raise ValueError("Retry requires a failed, cancelled or interrupted run.")
        if state["inputs_changed"]:
            raise ValueError("Original inputs changed. Submit a fresh calculation request.")
        if resume and state["operation"] != "workflow":
            progress = state.get("progress") or {}
            checkpoint = progress.get("checkpoint_file")
            if state["operation"] not in {"md", "phonon"} or not checkpoint or (
                not self.path(checkpoint).is_file()
            ):
                raise ValueError("No native resume checkpoint is available. Retry from the start.")
        record = strict_json_loads(open_registered(
            self.root, location.with_name("request.json"), 8 * 1024 ** 2,
        ))
        return self._run(record["request"], state["workdir"], request_id,
                         resume=resume, background=True, retry_of=run_id,
                         limits={**state.get("limits", {}), **limits})

    def call(self, name, args):
        _check_arguments(name, args)
        if name == "list_operations":
            from . import jobs

            entries = [
                dict(entry, execute_allowed=entry["standalone"] and self.enabled(operation),
                     filesystem_sandbox=supported(),
                     asynchronous=entry["standalone"] and jobs.asynchronous(
                         entry["family"], operation))
                for operation, entry in self.catalog.items()
            ]
            if args.keys() - {"family"}:
                return planning.search(entries, **args)
            return {"operations": [{**entry, **planning.guidance(entry)} for entry in entries
                                   if args.get("family", entry["family"]) == entry["family"]]}
        if name == "plan_research":
            return planning.research_plan(**args)
        if name == "describe_operation":
            entry = describe_operation(args["operation"])
            if args.get("include_schema"):
                entry["schema"] = request_schema(args["operation"])
            entry["guidance"] = planning.guidance(entry)
            return entry
        if name == "generate_call_template":
            if ("operation" in args) == ("plan" in args):
                raise ValueError("Supply either an operation or a plan.")
            if "plan" in args:
                return planning.plan_template(args["plan"])
            entry = describe_operation(args["operation"])
            if args.get("compact"):
                return planning.compact_template(entry)
            document = entry["template"]
            result = {"operation": entry["operation"], "request": document,
                      "standalone": entry["standalone"]}
            if args.get("format") == "mcp" and entry["standalone"]:
                result["call"] = _example({"request": document}, "execute_request")
            return result
        if name == "cancel_run":
            from . import jobs

            location = self._result_location(args["run_id"])
            return jobs.cancel(self.root, location, args["attempt"], self.enabled)
        if name == "run_status":
            return self._status(args["run_id"], args.get("verify_inputs", False))
        if name == "retry_run":
            return self._retry(**args)
        if name == "read_slurm_status":
            from .scheduler import slurm_status

            return slurm_status(self.root, self.path(args["file"]), args["job_id"],
                                args.get("sha256"))
        if name == "read_run_log":
            from .jobs import read_log

            run_id = args["run_id"]
            return {"run_id": run_id, **read_log(
                self.root, self._result_location(run_id),
                args.get("start", 0), args.get("count", 8192),
            )}
        if name == "inspect_reuse":
            candidate = None
            if "request" in args:
                candidate = digest({"request": args["request"],
                                    "workdir": str(self.path(args.get("workdir", "."))),
                                    "resume": False})
            elif "workdir" in args:
                raise ValueError("Supply request with workdir to compare a proposed calculation.")
            return {"run_id": args["run_id"], **self._verified_reuse(
                self._result_location(args["run_id"]), candidate,
            )}
        if name == "list_runs":
            if self.path(self.results) != self.results:
                raise ValueError("MCP state directory may not be a symlink.")
            from .jobs import _read_optional

            checksum = args.get("input_sha256")
            if checksum is not None and (
                len(checksum) != 64 or any(ch not in "0123456789abcdef" for ch in checksum)
            ):
                raise ValueError("input_sha256 must be a lowercase SHA-256.")
            after = args.get("after", "")
            if after:
                self._result_location(after)
            limit = args.get("limit", 25)
            page = []
            if self.results.is_dir():
                for item in sorted(self.results.iterdir()):
                    run_id = item.name
                    if run_id <= after or item.is_symlink() or len(run_id) != 32 or (
                        any(c not in "0123456789abcdef" for c in run_id)
                    ):
                        continue
                    if not any((item / file).is_file() for file in ("job.json", "result.json")):
                        continue
                    row = self._status(run_id)
                    if any(key in args and row.get(key) != args[key]
                           for key in ("status", "operation")):
                        continue
                    if checksum is not None:
                        record = _read_optional(self.root, item / "request.json") or {}
                        if checksum not in record.get("input_snapshot", {}).values():
                            continue
                    if "quantity" in args or "scientific_status" in args:
                        location = self._result_location(run_id)
                        if not location.is_file():
                            continue
                        result = self._read("read_result", {"run_id": run_id, "result_data": "detail"})
                        tasks = result.get("data", {}).get("tasks", [])
                        if not any(
                            ("quantity" not in args or args["quantity"] in (
                                task.get("scalars", {}).keys() | task.get("arrays", {}).keys()
                            )) and ("scientific_status" not in args or
                                    task.get("scientific_diagnostic", {}).get("status") ==
                                    args["scientific_status"]) for task in tasks
                        ):
                            continue
                    page.append({key: value for key, value in row.items()
                                 if key in {"run_id", "operation", "status", "attempt", "retry_of"}})
                    if len(page) > limit:
                        break
            return {"runs": page[:limit],
                    "next_cursor": page[limit - 1]["run_id"] if len(page) > limit else None}
        if name in {"read_figure", "read_trajectory"}:
            from .artifacts import read_figure, read_trajectory

            path = self.path(args["file"])
            suffixes = {".pdf", ".png"} if name == "read_figure" else {".xyz", ".extxyz"}
            lexical = Path(os.path.abspath(self.root / Path(args["file"]).expanduser()))
            if (path != lexical or path.suffix.lower() not in suffixes
                    or self.results in path.parents):
                raise ValueError("Use a supported, non-symlink workspace file.")
            reader = read_figure if name == "read_figure" else read_trajectory
            options = {k: v for k, v in args.items() if k != "file"}
            if name == "read_trajectory":
                options["index_cache"] = self.trajectory_indexes
            return reader(self.root, path, **options)
        if name == "plan_batch":
            from .batch import plan

            base = self.path(args.get("workdir", "."))
            if not base.is_dir() or base == self.results or self.results in base.parents:
                raise ValueError("Use an existing calculation workspace.")
            self._check_paths(args, base)
            return plan(base, **{key: value for key, value in args.items() if key != "workdir"})
        if name == "audit_campaign":
            if not self.enabled("single_point"):
                raise ValueError("Campaign audit requires static inference approval.")
            options = {**args, **{key: str(self.path(args[key]))
                                  for key in ("request_file", "state_file")}}
            return run_worker({"campaign_audit": options}, self.root, self.root)
        if name == "compare_model_evidence":
            from canvas.validation.applicability import compare_model_evidence

            return compare_model_evidence(**args)
        if name == "assess_convergence":
            from .evidence import assess_convergence

            return assess_convergence(**args)
        if name == "compare_phonons":
            from .evidence import compare_phonons

            return compare_phonons(self, **args)
        if name == "report_result":
            from .evidence import render, summarize

            references = args.get("references", [])
            if len(references) > 128:
                raise ValueError("Limit reference values to 128 per report.")
            report = summarize(self, args["run_ids"], references,
                               publication=args.get("publication", False),
                               figures=args.get("figures", ()))
            return render(report, args.get("language", "en"),
                          args.get("format", "markdown"))
        if name in {"read_result", "read_artifact"}:
            return self._read(name, args)
        if name == "validate_request" and (args.get("explain") or "model_check" in args):
            try:
                return self._run(args["request"], args.get("workdir", "."),
                                 check=True, explain=True,
                                 model_check=args.get("model_check", "static"))
            except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                return {"status": "failed", "error": str(error),
                        "preflight": {"checks": [{
                            "code": "MCP_REQUEST", "state": "failed",
                            "evidence": str(error),
                        }]}}
        if name in {"workflow_status", "workflow_summary"}:
            document = {"workflow_inspection_version": 1,
                        "operation": name.split("_", 1)[1], "run": args["run"]}
            result = self._run(document, check=True)
            if result["status"] == "validated":
                result["status"] = "succeeded"
            return result
        return self._run(**{"request": args["request"],
                            "workdir": args.get("workdir", "."),
                            "request_id": args.get("request_id")},
                         check=name == "validate_request" or args.get("preview", False),
                         resume=name == "resume_workflow",
                         background=args.get("async", False) and not args.get("preview", False),
                         limits={key: args[key] for key in _LIMITS if key in args})


def _error(code, message):
    return {"error": {"code": code, "message": message}}


def _tool_call(server, params):
    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
        return _error(-32602, "Invalid tool call parameters.")
    name = params["name"]
    if name not in _TOOL_SPECS:
        return _error(-32602, f"Unknown tool {name!r}.")
    try:
        result = server.call(name, params.get("arguments", {}))
        failed = name != "run_status" and result.get("status") == "failed"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        result = {"status": "failed", "error": str(error)}
        failed = True
    return {"result": {
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
        "structuredContent": result,
        "isError": failed,
    }}


def _dispatch(server, request, initialized):
    method = request["method"]
    params = request.get("params", {})
    if method == "initialize":
        if not isinstance(params, dict) or not isinstance(params.get("protocolVersion"), str):
            return _error(-32602, "protocolVersion is required.")
        versions = {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
        version = params["protocolVersion"]
        return {"result": {
            "protocolVersion": version if version in versions else "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "CANVAS", "version": __version__},
        }}
    if method == "ping":
        return {"result": {}}
    if not initialized:
        return _error(-32002, "MCP initialization is required.")
    if method == "tools/list":
        return {"result": {"tools": _tools()}}
    if method == "tools/call":
        return _tool_call(server, params)
    return _error(-32601, "Unknown method.")


def serve(root, *, allow_execute=False, allowed=None, vasp_executable=None):
    """Serve line-delimited JSON-RPC and keep protocol stdout clean."""
    from canvas.workflow.schema import strict_json_loads

    server = _Server(root, allow_execute=allow_execute, allowed=allowed,
                     vasp_executable=vasp_executable)
    initialized = False
    negotiated = False
    for line in sys.stdin:
        response_id = None
        try:
            request = strict_json_loads(line)
        except ValueError:
            response = _error(-32700, "Malformed JSON.")
        else:
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or (
                not isinstance(request.get("method"), str)
                or ("id" in request and type(request["id"]) not in {str, int})
            ):
                response = _error(-32600, "Invalid JSON-RPC request.")
            elif "id" not in request:
                if request["method"] == "notifications/initialized" and negotiated:
                    initialized = True
                continue
            else:
                response_id = request["id"]
                response = _dispatch(server, request, initialized)
                if request["method"] == "initialize" and "result" in response:
                    negotiated = True
        print(json.dumps({"jsonrpc": "2.0", "id": response_id, **response},
                         ensure_ascii=False, allow_nan=False), flush=True)
    return 0
