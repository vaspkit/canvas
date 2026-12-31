"""Explicit native task ports and isolated calculation adapters."""

from pathlib import Path

import numpy as np

from canvas.core import mpi
from canvas.core.structure import Structure
from canvas.io.json_config import canonical_task, parse_json_config, task_specs
from canvas.core.task_policy import (
    OFFLINE_TASKS, STRUCTURE_PORTS, run_offline, structural_outputs,
)
from canvas.potentials.factory import build_potential
from canvas.potentials.mlip.ml import ML_TYPES
from canvas.workflow.artifacts import clone_structure, encode
from canvas.workflow.edits import check_edited_structure
from canvas.workflow.properties import PORTS, property_port


def input_ports(task):
    """Return supported input names; incompatible scientific connections fail."""
    task = canonical_task(task)
    if task == "train" or task in OFFLINE_TASKS:
        return set()
    if task == "neb":
        return {"structure", "final_structure"}
    if task == "unfolding":
        return {"structure", "force_constants", "reference_primitive"}
    return {"structure"}


def output_ports(task):
    """Declare outputs independently of engine result attribute guessing."""
    task = canonical_task(task)
    ports = {f"{task}_result": "data"}
    for port, attr in STRUCTURE_PORTS.get(task, {}).items():
        ports[port] = "structures" if attr == "structures" else "structure"
    if task == "relax":
        ports.update(
            energy="number",
            converged="boolean",
            candidate="candidate",
        )
    elif task == "phonon":
        ports.update(structure="structure", force_constants="force_constants")
    elif task == "md":
        ports.update(trajectory="data")
    if task in PORTS:
        ports[PORTS[task][0]] = "data"
    return ports


def prepare_parameters(node, base):
    """Resolve one task through the existing canonical schema, without a model."""
    task = node["task_type"]
    system = dict(node.get("system", {}))
    if set(system) - {"pbc_dimension", "lattice_dim"}:
        raise ValueError(
            "Workflow system overrides support only lattice_dim (legacy pbc_dimension)"
        )
    payload = {
        "schema_version": "1.0",
        "system": {**system, "task_type": task},
        "potential": node.get("potential", {}),
        "plot": node.get("plot", {}),
        "execution": {"cpu_threads": mpi.workflow_threads(node["resources"]["cpu_cores"])},
        task: node.get("parameters", {}),
    }
    # The DAG owns the outer budget. Legacy task-specific pools must fit
    # inside this node and share its existing thread allocation.
    local_key = {
        "crystor": "quench_workers",
        "atomistic": "window_workers",
        "neb": "vibration_workers",
    }.get(task)
    if local_key:
        # JSON task keys are case-insensitive, including old decks.
        count = next((value for key, value in payload[task].items()
                      if key.strip().lower() == local_key), 1)
        cores = payload["execution"]["cpu_threads"]
        if type(count) is not int or not 1 <= count <= cores:
            raise ValueError(f"{local_key} must fit the node's {cores} cpu_cores")
        payload["execution"]["cpu_threads"] = cores // count
    if payload["potential"].get("potential_type") == "vasp":
        payload["execution"]["cpu_threads"] = 1
    parsed = parse_json_config(payload, base_dir=base)
    params = dict(parsed)
    if task == "unfolding":
        from canvas.unfolding.schema import restore_legacy_unfolding_matrix

        if params.get("unfold_band") is False:
            raise ValueError("An unfolding workflow node requires unfold_band=True to produce its result.")
        params = restore_legacy_unfolding_matrix(params, parsed.sources)
    # Inputs are resolved exclusively through named ports, never through
    # engine path defaults that could point to a different structure.
    if "input_structure" in node.get("parameters", {}):
        raise ValueError("Use inputs.structure to declare a workflow geometry")
    return params


def _result_data(result):
    """Export supported native numerical fields without unsafe pickling."""
    if isinstance(result, dict):
        source = result
    elif hasattr(result, "__dict__"):
        source = vars(result)
    else:
        return {"value": result} if type(result) in (int, float, str, bool) else {}
    values = {}
    omitted = {}
    for key, value in source.items():
        if key.startswith("_") or key in ("params", "potential"):
            continue
        try:
            encode(value)
        except TypeError as error:
            omitted[key] = str(error)
            continue
        values[key] = value
    if omitted:
        values["_omitted_fields"] = omitted
    return values


def _reviewed_data(task, result, quality=None):
    """Expose quality on the existing result port for explicit when predicates."""
    from canvas.io.result_diagnostics import diagnostic

    values = _result_data(result)
    if quality is None:
        fields = result if isinstance(result, dict) else getattr(result, "__dict__", {})
        quality = diagnostic(task, fields)["quality"]
    values.setdefault("scientific_quality", quality)
    return values


def calculate(node, inputs, base, work_directory, resume=False):
    """Run one engine with independent structure state and output paths."""
    from canvas.controller import CalculateController
    from canvas.core.task_policy import _requires_no_potential
    from canvas.io.plot_config import load_plot_config
    from canvas.io.plot_runtime import plot_config_context

    task = node["task_type"]
    quality = None
    params = prepare_parameters(node, base)
    params["resume_calc"] = bool(resume)
    directory = Path(work_directory)
    for spec in task_specs(task):
        if (
            spec.is_path
            and spec.name.startswith(("output", "checkpoint"))
            and params.get(spec.name)
        ):
            params[spec.name] = str(directory / Path(params[spec.name]).name)
    if task in ("md", "akmc") and resume:
        from canvas.io.checkpoint import resolve_checkpoint_read_path

        params["resume_calc"] = resolve_checkpoint_read_path(
            directory / Path(params.get("checkpoint_file") or "checkpoint.json").name
        ).is_file()
    log_file = Path(params["output_logfile"])
    if log_file.is_absolute():
        params["output_logfile"] = str(directory / log_file.name)
    if task in ("train", "akmc"):
        params["output_dir"] = str(directory)
        if task == "akmc":
            params["output_prefix"] = node["id"]
            params["checkpoint_file"] = Path(
                params.get("checkpoint_file") or "checkpoint.json"
            ).name
    else:
        params["output_prefix"] = str(directory / node["id"])
    if task == "crystor":
        params["output_prefix"] = node["id"]
        params["output_directory"] = str(directory / "candidates")
    with plot_config_context(load_plot_config(params, launch_dir=base)):
        if task == "unfolding" and "force_constants" in inputs:
            from canvas.unfolding.engine import PhononUnfoldingEngine

            fc = inputs["force_constants"]
            if "structure" in inputs:
                supplied = inputs["structure"]
                if (
                    supplied.elements != fc.primitive.elements
                    or supplied.pbc != fc.primitive.pbc
                    or not np.array_equal(supplied.lattice, fc.primitive.lattice)
                    or not np.array_equal(
                        supplied.frac_coords, fc.primitive.frac_coords
                    )
                ):
                    raise ValueError(
                        "IFC reference structure differs from supplied structure"
                    )
            result = PhononUnfoldingEngine(
                fc,
                params=params,
                reference_primitive=inputs.get("reference_primitive"),
            ).run(path_definition=params.get("qpath_segments"))
            return {"unfolding_result": _reviewed_data(task, result)}
        if task == "train":
            from canvas.train.engine import TrainEngine

            result = TrainEngine(params=params).run()
        else:
            structure = (
                clone_structure(inputs["structure"]) if "structure" in inputs else None
            )
            if structure is not None and node.get("system"):
                if structure.pbc_dimension != params["pbc_dimension"]:
                    raise ValueError(
                        "Inherited structure PBC cannot be silently overridden"
                    )
            if "final_structure" in inputs:
                endpoint = clone_structure(inputs["final_structure"])
                if (
                    endpoint.elements != structure.elements
                    or endpoint.pbc != structure.pbc
                    or not np.array_equal(
                        endpoint._site_properties["workflow_atom_id"],
                        structure._site_properties["workflow_atom_id"],
                    )
                ):
                    raise ValueError(
                        "NEB endpoints require matching species, atom IDs and PBC"
                    )
                params["final_structure"] = endpoint
            potential_type = params.get("potential_type", "mace")
            if _requires_no_potential(task, params):
                potential = None
            else:
                potential = build_potential(dict(params, potential_type=potential_type))
                base = getattr(potential, "base", potential)
                if potential_type == "vasp":
                    params["vasp_identity"] = dict(base.config)
                elif potential_type == "meam":
                    params["meam_elements"] = " ".join(base.config["meam_elements"])
                elif potential_type == "eam":
                    params = dict(
                        params, pair_style=base.pair_style,
                        eam_model_sha256=base._checkpoint_model_file()["sha256"],
                    )
                elif potential_type in ML_TYPES:
                    params["tensor_dtype"] = base.dtype
            check_edited_structure(structure, params, getattr(potential, "base", potential))
            if task in OFFLINE_TASKS:
                result = run_offline(task, params)
            elif structure is None:
                # Crystor is generative and does not consume a launch geometry.
                from canvas.crystor.engine import CrystorEngine

                result = CrystorEngine(params=params, potential=potential).run()
            else:
                controller = CalculateController(structure, potential, params)
                result = controller.run(task_type=task)
                quality = controller.last_quality
    if (
        task == "relax"
        and node.get("require_convergence", True)
        and not result.converged
    ):
        from canvas.workflow.artifacts import save_artifact
        from canvas.workflow.candidates import relaxed_candidate

        save_artifact(
            directory / "failed_candidate.json",
            {"candidate": relaxed_candidate(result, result.structure, params)},
        )
        raise RuntimeError("Relaxation did not converge; dependent nodes are blocked")
    contents = _reviewed_data(task, result, quality)
    outputs = {f"{task}_result": contents}
    if task in PORTS:
        outputs[PORTS[task][0]] = property_port(task, contents, inputs["structure"], params)
    if task == "phonon":
        outputs["force_constants"] = result.fc_data
        outputs["structure"] = clone_structure(result.fc_data.primitive)
    if task == "relax":
        outputs.update(energy=result.final_energy, converged=result.converged)
    for port, value in structural_outputs(task, result).items():
        if value is not None:
            if isinstance(value, Structure) and structure is not None:
                value = clone_structure(value)
                if (
                    not (task == "mc" and params.get("mc_mode") in {"gcmc", "gibbs"})
                    and value.elements == structure.elements
                    and value.num_atoms == structure.num_atoms
                ):
                    value._site_properties["workflow_atom_id"] = (
                        structure._site_properties["workflow_atom_id"].copy()
                    )
            outputs[port] = value
    if task == "relax":
        from canvas.workflow.candidates import relaxed_candidate

        outputs["candidate"] = relaxed_candidate(result, outputs["structure"], params)
        outputs["structure"] = outputs["candidate"]["structure"]
    if task == "md":
        outputs["trajectory"] = {
            key: getattr(result, key)
            for key in (
                "trajectory_coords",
                "trajectory_cells",
                "trajectory_velocities",
                "trajectory_times_fs",
                "elements",
                "pbc",
            )
        }
    return outputs
