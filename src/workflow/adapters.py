"""Explicit native task ports and isolated calculation adapters."""

from pathlib import Path

import numpy as np

from canvas.core.structure import Structure
from canvas.io.json_config import canonical_task, parse_json_config, task_specs
from canvas.potentials.ml import ML_TYPES, from_parameters
from canvas.workflow.artifacts import clone_structure, encode


def input_ports(task):
    """Return supported input names; incompatible scientific connections fail."""
    task = canonical_task(task)
    if task in ("train", "phase", "database", "battery", "free_energy"):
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
    if task == "relax":
        ports.update(
            structure="structure",
            energy="number",
            converged="boolean",
            candidate="candidate",
        )
    elif task == "phonon":
        ports.update(structure="structure", force_constants="force_constants")
    elif task == "md":
        ports.update(final_structure="structure", trajectory="data")
    elif task == "crystor":
        ports.update(candidates="structures")
    elif task == "mc":
        ports.update(final_structure="structure", best_structure="structure")
    elif task == "neb":
        ports.update(transition_state="structure")
    return ports


def prepare_parameters(node, base):
    """Resolve one task through the existing canonical schema, without a model."""
    task = node["task_type"]
    system = dict(node.get("system", {}))
    if set(system) - {"pbc_dimension"}:
        raise ValueError(
            "Workflow system overrides currently support only pbc_dimension"
        )
    payload = {
        "schema_version": "1.0",
        "system": {**system, "task_type": task},
        "potential": node.get("potential", {}),
        "plot": node.get("plot", {}),
        "execution": {"cpu_threads": node["resources"]["cpu_cores"]},
        task: node.get("parameters", {}),
    }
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
    for key, value in source.items():
        if key.startswith("_") or key in ("params", "potential"):
            continue
        try:
            encode(value)
        except TypeError:
            continue
        values[key] = value
    return values


def calculate(node, inputs, base, work_directory, resume=False):
    """Run one engine with independent structure state and output paths."""
    from canvas.controller import CalculateController, _requires_no_potential
    from canvas.io.plot_config import load_plot_config
    from canvas.io.plot_runtime import plot_config_context

    task = node["task_type"]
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
    if task == "md" and resume:
        from canvas.io.checkpoint import resolve_checkpoint_read_path

        params["resume_calc"] = resolve_checkpoint_read_path(
            directory / Path(params.get("checkpoint_file") or "checkpoint.json").name
        ).is_file()
    log_file = Path(params["output_logfile"])
    if log_file.is_absolute():
        params["output_logfile"] = str(directory / log_file.name)
    if task == "train":
        params["output_dir"] = str(directory)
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
            return {"unfolding_result": _result_data(result)}
        if task == "train":
            from canvas.train.engine import TrainEngine

            result = TrainEngine(params=params).run()
        else:
            structure = (
                clone_structure(inputs["structure"]) if "structure" in inputs else None
            )
            if structure is not None and "pbc_dimension" in node.get("system", {}):
                if structure.pbc_dimension != node["system"]["pbc_dimension"]:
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
            elif potential_type == "lj":
                from canvas.potentials.lennard_jones import LennardJonesPotential

                potential = LennardJonesPotential(
                    epsilon=params.get("lj_epsilon", 0.01032),
                    sigma=params.get("lj_sigma", 3.405),
                    cutoff=params.get("lj_cutoff", 5.5),
                )
            elif potential_type in ("sw", "tersoff", "meam"):
                from canvas.potentials import get_potential
                from canvas.potentials.meam import meam_options

                if params.get("compute_device", "cpu") != "cpu":
                    raise ValueError(f"{potential_type} requires compute_device=cpu")
                potential = get_potential(
                    potential_type, model_path=params.get("potential_file"),
                    **meam_options(params),
                )
                if potential_type == "meam":
                    params["meam_elements"] = " ".join(potential.config["meam_elements"])
            elif potential_type == "eam":
                from canvas.potentials.eam import EAMPotential

                potential = EAMPotential(params.get("potential_file"),
                                         pair_style=params.get("pair_style"))
                params = {**params, "pair_style": potential.pair_style,
                          "eam_model_sha256": potential._checkpoint_model_file()["sha256"]}
            elif potential_type in ML_TYPES:
                potential = from_parameters(params)
                params["tensor_dtype"] = potential.dtype
            elif potential_type == "mace":
                from canvas.potentials.mace import MACEPotential

                potential = MACEPotential(
                    params.get("potential_file"),
                    device=params.get("compute_device", "cpu"),
                    dtype=params.get("tensor_dtype", "float64"),
                    dataset_type=params.get("dataset_type"),
                )
            elif potential_type == "hyff":
                from canvas.potentials.hyff import HyFFPotential

                potential = HyFFPotential(
                    params.get("potential_file"),
                    device=str(params.get("compute_device", "cpu")),
                )
            else:
                raise ValueError(f"Unsupported workflow potential: {potential_type}")
            if potential is not None and potential_type in (
                "lj", "eam", "sw", "tersoff", "meam"
            ):
                from canvas.potentials.precision import configure_precision

                configure_precision(potential, params.get("tensor_dtype", "auto"))
            if task == "free_energy":
                from canvas.free_energy import run_free_energy

                result = run_free_energy(params)
            elif task == "battery":
                from canvas.battery import run_battery

                result = run_battery(params)
            elif task in ("phase", "database"):
                from canvas.database import run_database
                from canvas.phase import run_phase

                result = (run_phase if task == "phase" else run_database)(params)
            elif structure is None:
                # Crystor is generative and does not consume a launch geometry.
                from canvas.crystor.engine import CrystorEngine

                result = CrystorEngine(params=params, potential=potential).run()
            else:
                result = CalculateController(structure, potential, params).run(
                    task_type=task
                )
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
    outputs = {f"{task}_result": _result_data(result)}
    if task == "phonon":
        outputs["force_constants"] = result.fc_data
        outputs["structure"] = clone_structure(result.fc_data.primitive)
    names = {
        "relax": {
            "structure": "structure",
            "energy": "final_energy",
            "converged": "converged",
        },
        "md": {"final_structure": "final_structure"},
        "crystor": {"candidates": "structures"},
        "mc": {
            "final_structure": "final_structure",
            "best_structure": "lowest_energy_structure",
        },
        "neb": {"transition_state": "transition_state"},
    }
    for port, attribute in names.get(task, {}).items():
        value = getattr(result, attribute, None)
        if value is None and task == "mc" and port == "best_structure":
            value = getattr(result, "lowest_structure", None)
        if value is not None:
            if isinstance(value, Structure) and structure is not None:
                value = clone_structure(value)
                if (
                    value.elements == structure.elements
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
