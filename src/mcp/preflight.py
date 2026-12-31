"""Evidence for opt-in MCP validation without a scientific calculation."""

import json
import sys
from pathlib import Path

import numpy as np

from canvas.workflow.artifacts import digest_file


def check(details, code, state, evidence, **fields):
    """Append one independently interpretable preflight item."""
    details["checks"].append(dict(code=code, state=state, evidence=evidence, **fields))


def structure(details, value, path):
    """Report the inspected input geometry."""
    check(details, "STRUCTURE_READ", "passed", "Structure parser", path=str(path),
          atom_count=value.num_atoms, elements=sorted(set(value.elements)),
          pbc=[bool(p) for p in value.pbc], cell_angstrom=value.lattice.tolist(),
          fixed_coordinate_components=int(np.count_nonzero(~value.selective_mask)))
    from canvas.geometry.geometry.periodic_geometry import minimum_image

    basis = np.asarray(value.lattice)[np.asarray(value.pbc, dtype=bool)]
    positions = np.asarray(value.cart_coords, dtype=float)
    finite = bool(np.isfinite(positions).all() and np.isfinite(value.lattice).all())
    independent = finite and (not len(basis) or np.linalg.matrix_rank(basis) == len(basis))
    check(details, "PERIODIC_BASIS", "passed" if independent and finite else "failed",
          "Finite coordinates and an independent periodic basis.", rank=len(basis))
    if not independent or not finite or not 2 <= len(positions) <= 512:
        check(details, "CONTACT_DISTANCE", "unknown",
              "Pair measurement requires valid geometry and 2 to 512 atoms.")
        return
    closest = np.inf
    pair = None
    for index, position in enumerate(positions[:-1]):
        displacement = positions[index + 1:] - position
        if len(basis):
            displacement = minimum_image(displacement, basis)
        lengths = np.linalg.norm(displacement, axis=1)
        neighbor = int(lengths.argmin())
        if lengths[neighbor] < closest:
            closest = lengths[neighbor]
            pair = [index + 1, index + neighbor + 2]
    check(details, "CONTACT_DISTANCE", "reported",
          "Shortest distinct atom pair with periodic images. No chemical cutoff applied.",
          distance_angstrom=float(closest), atom_indices_one_based=pair)


def workflow(details, definition):
    """Expose requirements per normalized node, including deferred structures."""
    from canvas.workflow.schema import reference

    rows = []
    for node in definition["nodes"]:
        task_name = node.get("task_type")
        if task_name is None:
            continue
        parameters = node.get("parameters", {})
        model = node.get("potential", {})
        requirements = required_properties({task_name: parameters}, periodic=None)
        rows.append({
            "id": node["id"], "task": task_name, "required_forces": requirements[0],
            "required_stress": requirements[1], "required_atomic_heat_current": requirements[2],
            "structure_from_upstream": any(
                source is not None and source[0] != "inputs"
                for source in map(reference, node.get("inputs", {}).values())
            ),
            "potential": {k: model[k] for k in
                          ("potential_type", "compute_device", "dataset_type", "tensor_dtype")
                          if isinstance(model, dict) and k in model},
            "model_capabilities": "not_probed",
        })
    details["workflow_nodes"] = rows


def required_properties(tasks, periodic):
    """Identify model properties requested by known native task settings."""
    from canvas.core.task_policy import _requires_no_potential

    relax, md = tasks.get("relax", {}), tasks.get("md", {})
    ensemble = str(md.get("ensemble_type", "")).lower()
    forces = any(
        not _requires_no_potential(name, params) and name not in
        {"eos", "single_point", "validation", "train", "convergence"}
        for name, params in tasks.items()
    )
    forces |= bool(tasks.keys() & {"single_point", "validation"})
    stress = bool(tasks.keys() & {"soec", "toec", "tensile"}) or bool(
        "relax" in tasks and relax.get("relax_cell", True)
        and relax.get("relax_mode", "both") != "positions" and periodic is not False
    ) or ensemble.startswith(("npt", "nph"))
    forces |= bool(tasks.get("eos", {}).get("relax_atoms"))
    heat = bool(md.get("calculate_thermal_conductivity"))
    heat |= tasks.get("atomistic", {}).get("method") == "hnemd"
    if tasks.get("convergence", {}).get("scan_task"):
        scan = tasks["convergence"]
        task_name = scan["scan_task"]
        axes = {scan["scan_parameter"]: scan["scan_values"], **scan.get("scan_axes", {})}
        fixed = dict(scan.get("fixed_parameters", {}))
        # Only parameters used in the requirements above affect this union.
        relevant = {
            "relax": ("relax_cell", "relax_mode"),
            "eos": ("relax_atoms",),
            "md": ("ensemble_type", "calculate_thermal_conductivity"),
        }
        from itertools import product

        keys = [key for key in relevant.get(task_name, ()) if key in axes]
        for values in product(*(axes[key] for key in keys)):
            required = required_properties(
                {task_name: {**fixed, **dict(zip(keys, values))}}, periodic,
            )
            forces |= required[0]
            stress |= required[1]
            heat |= required[2]
    return forces, stress, heat


def task(details, name, resolved, values, initial):
    """Use native resolver values for applicable controls and known work counts."""
    from canvas.cli.inspection import task_settings

    params = resolved if isinstance(resolved, dict) else vars(resolved)
    effective = task_settings(name, resolved)
    details.setdefault("effective_tasks", []).append(
        {"task": name, "parameters": effective},
    )
    resource = {"task": name}
    if initial is not None:
        resource["input_atoms"] = initial.num_atoms
    if name == "relax":
        resource["maximum_steps"] = params.get("relax_steps")
    if name == "md":
        resource["integration_steps"] = params.get("total_steps")
        if params.get("traj_interval") and resource["integration_steps"] is not None:
            resource["output_intervals"] = (
                resource["integration_steps"] // params["traj_interval"]
            )
    if name == "phonon" and initial is not None and not values.get("input_fc_file"):
        matrix = np.asarray(params["supercell_matrix"])
        count = abs(round(np.linalg.det(matrix))) if matrix.ndim == 2 else abs(
            int(np.prod(matrix))
        )
        from canvas.convergence.resources import displacement_cost

        if count and initial.num_atoms:
            resource["central_fd_scenario"] = displacement_cost(int(initial.num_atoms), count)
        resource["supercell_multiplier"] = count
        resource["supercell_atoms_if_input_is_primitive"] = count * initial.num_atoms
    if name == "convergence":
        from math import prod

        total = len(params["scan_values"]) * prod(map(len, params["scan_axes"].values()))
        maximum = total + params["refine_steps"]
        if params["scan_budget"]:
            maximum = min(maximum, params["scan_budget"])
        resource.update(
            planned_settings=total, maximum_settings=maximum,
            max_native_trials=maximum * params["scan_replicas"] *
            (2 if params["compare_precision"] else 1),
            max_walltime_s=params["max_walltime_s"],
            stop_when_stable=params["stop_when_stable"], scan_task=params["scan_task"],
        )
    details.setdefault("resources", []).append(resource)


def potential(details, params, required, initial, source, *, model_check="static"):
    """Distinguish a readable model file from target-system evidence."""
    name = params.get("potential_type", "lj")
    if not required:
        check(details, "POTENTIAL", "not_applicable", "No force evaluation requested.")
        return
    values = {"backend": name, "device": params.get("compute_device", "cpu"),
              "precision": params.get("tensor_dtype"),
              "model_head": params.get("dataset_type")}
    file = params.get("potential_file") or (
        Path(source).parent / "mace_model.model" if name == "mace" else None
    )
    path = Path(file) if file else None
    if path and path.is_file():
        values.update(file=str(path), sha256=digest_file(path))
    check(details, "POTENTIAL_PREFLIGHT", "passed", "Native input checks", **values)
    if model_check != "static":
        runtime_potential(details, params, initial, source, model_check)
        check(details, "MODEL_APPLICABILITY", "unknown",
              "An independent reference is needed to assess model accuracy.")
        return
    known_table = name in {"eam", "sw", "tersoff", "meam"}
    known_native = known_table or name == "lj"
    if initial is not None:
        checked_elements = known_table and not (
            params["task_type"][0] == "mc" and "Vac" in initial.elements
        )
        check(details, "ELEMENT_COVERAGE", "passed" if checked_elements else "unknown",
              "Native table check" if checked_elements else
              "Full coverage was not verified in this preflight.",
              elements=sorted(set(initial.elements)))
    scopes = params.get("__task_parameters__", {})
    relax = {**params, **scopes.get("relax", {})}
    if ("relax" in params["task_type"] and relax.get("relax_cell", True)
            and relax.get("relax_mode", "both") != "positions"):
        check(details, "STRESS_CAPABILITY", "passed" if known_native else "unknown",
              "Native backend declares stress support." if known_native else
              "Preflight did not evaluate model stress.",
              required_for="variable-cell relaxation",
              next_action="Check stress on a representative structure before execution.")
    check(details, "MODEL_APPLICABILITY", "unknown",
          "No independent validation for this target system was performed.")



def runtime_potential(details, params, initial, source, mode):
    """Use the native configuration and evaluator on one supplied geometry."""
    from canvas.io.config import from_config
    from canvas.potentials import check_potential

    if initial is None or initial.num_atoms == 0:
        raise ValueError("Runtime model preflight requires an input structure with atoms.")
    if mode == "single_point" and initial.num_atoms > 128:
        raise ValueError("Single-point preflight accepts at most 128 input atoms. Use load.")
    device = str(params.get("compute_device", "cpu")).lower()
    stage = "MODEL_LOAD"
    try:
        if sys.platform == "linux" and device != "cpu":
            raise ValueError("The Linux MCP worker exposes CPU devices only.")
        if params.get("potential_type") in ("mace", "mace_field"):
            import torch

            target = torch.device(device)
            if target.type == "cuda" and (
                not torch.cuda.is_available()
                or target.index is not None and target.index >= torch.cuda.device_count()
            ):
                raise ValueError(f"Requested CUDA device {device!r} is unavailable.")
            if target.type == "mps" and not torch.backends.mps.is_available():
                raise ValueError("Requested MPS device is unavailable.")
        struct = from_config(str(source), struct=initial, parameters=params)
        model = struct.calculate.potential
        if model is None:
            raise ValueError("The native configuration did not initialize a potential.")
        tasks = {item["task"]: item["parameters"] for item in details["effective_tasks"]}
        # The single-point probe evaluates forces even for an energy-only task.
        forces, stress, heat = required_properties(tasks, any(struct.pbc))
        forces |= mode == "single_point"
        needed = ["energy"] + [key for key, use in (
            ("forces", forces), ("stress", stress), ("heat_current", heat)
        ) if use]
        info = check_potential(
            model, struct, forces=forces, stress=stress, heat=heat,
            heat_response=tasks.get("md", {}).get("heat_response", "bulk"),
        )
        check(details, "MODEL_LOAD", "passed", "Native potential initialized.",
              capabilities=info, requested_device=device, required_properties=needed,
              effective_pbc=list(map(bool, struct.pbc)))
        if mode == "load":
            return

        stage = "MODEL_SINGLE_POINT"
        want_stress = bool(any(struct.pbc) and
                           (info is None or "stress" in info.get("properties", ())))
        energy, forces, stress = model.compute(
            struct, compute_forces=True, compute_stress=want_stress,
        )
        if not np.isfinite(energy) or np.shape(forces) != (struct.num_atoms, 3) or (
            not np.isfinite(forces).all()
        ):
            raise ValueError("Single-point model returned invalid energy or forces.")
        if want_stress and (np.shape(stress) != (3, 3) or not np.isfinite(stress).all()):
            raise ValueError("Single-point model did not return a finite 3×3 stress tensor.")
        check(details, "MODEL_SINGLE_POINT", "passed",
              "Native evaluator returned finite values for the supplied structure.",
              energy_ev=float(energy), max_force_ev_a=float(
                  np.max(np.linalg.norm(forces, axis=1))
              ), stress_status="evaluated" if want_stress else "not_applicable",
              stress_ev_a3=np.asarray(stress).tolist() if want_stress else None)
    except Exception as error:
        check(details, stage, "failed", str(error),
              error_type=type(error).__name__, requested_device=device)
        raise ValueError(f"Runtime model preflight failed: {error}") from error

def md(details, args, document):
    """Inspect a bounded ExtXYZ prefix using the native trajectory reader."""
    from canvas.md.trajectory import _iter_extxyz_frames

    section = document.get("trajectory_options", {})
    spacing_explicit = (
        "frame_spacing" in section or {"dt", "traj_interval"} <= section.keys()
    )
    files = document.get("trajectories", [])
    if not files:
        check(details, "TRAJECTORY", "not_applicable", "Standalone analysis input.")
        return
    if not spacing_explicit:
        check(details, "TIME_CALIBRATION", "unknown",
              "Native timing defaults do not establish the source trajectory time.",
              next_action="Supply the saved-frame spacing or verify recorded times.")
    else:
        check(details, "TIME_CALIBRATION", "passed", "Explicit time settings supplied.")
    details["effective_analysis"] = {
        "parameters": json.loads(args[args.index("--analysis-params") + 1]),
        "trajectory_options_supplied": section,
    }
    first = args.index("--traj") + 1
    for path in args[first:first + len(files)]:
        fmt = section.get("traj_format", "auto")
        if fmt == "xdatcar" or fmt == "auto" and "XDATCAR" in Path(path).name.upper():
            check(details, "TRAJECTORY_PREFIX", "unknown",
                  "XDATCAR contents not scanned.", path=path)
            continue
        frames = list(_iter_extxyz_frames(path, end_frame=2))
        if not frames:
            raise ValueError(f"Empty trajectory: {path}")
        first_frame = frames[0]
        times = [frame[6] for frame in frames]
        repeat_positions = len(frames) == 2 and np.array_equal(frames[0][0], frames[1][0])
        if any(t is not None and not np.isfinite(t) for t in times):
            raise ValueError(f"Nonfinite recorded frame time: {path}")
        check(details, "TRAJECTORY_PREFIX", "passed", "Native ExtXYZ parser",
              path=path, frames_inspected=len(frames), atoms=len(first_frame[0]),
              pbc=list(first_frame[3]), declared_unwrapped=first_frame[4],
              frame_times=times,
              nonincreasing_time=(len(times) == 2 and None not in times
                                  and times[1] <= times[0]),
              repeated_positions=repeat_positions,
              variable_cell_seen=len(frames) == 2 and
              not np.array_equal(frames[0][1], frames[1][1]))
        check(details, "TRAJECTORY_QUALITY", "unknown",
              "Full time axis, atom IDs and the diffusion fit window need validation.",
              next_action="Run md.trajectory_quality before quantitative transport.")
