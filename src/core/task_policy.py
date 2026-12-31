"""Shared input requirements and structural outputs of calculations."""

_UNFOLDING_TASKS = ("unfold", "unfolding", "phonon_unfold", "phonon_unfolding", "ebs")


ANHARMONIC_ALIASES_CORE = ('anharmonicity', 'ifc3', 'third_order', 'three_phonon')


def _has_all_force_constants(params):
    """Identify anharmonic runs that can proceed without a potential."""
    return bool(params.get("input_fc3_file")) and (
        bool(params.get("input_fc2_file"))
        or (params.get("calculate_scattering") is False
            and not params.get("output_fc2_file"))
    )


def _requires_no_potential(task, params):
    """Identify data-only calculations before any calculator is initialized."""
    if task == "ferroelectricity":
        if params.get("fe_mode") in ("phase_transition", "electrocaloric"):
            return bool(params.get("polar_grid_file"))
        if params.get("fe_mode") == "temperature_scan":
            return bool(params.get("polar_trajectory")) and not params.get("polar_reinfer")
        if params.get("fe_mode") == "local_polarization":
            return not params.get("local_model_born")
    return task in OFFLINE_TASKS or task in (
        "diffraction", "local_structure", "diffusion",
    ) or _uses_imported_force_constants(task, params)


def _uses_imported_force_constants(task, params):
    """Return whether the task can run with externally supplied tensors alone."""
    if task in ("phonon", "phonons", "vibrational", *_UNFOLDING_TASKS):
        return bool(params.get("input_fc_file"))
    if not params.get("input_fc3_file"):
        return False

    return task in ("anharmonic", *ANHARMONIC_ALIASES_CORE) and _has_all_force_constants(
        params
    )


STRUCTURE_PORTS = {
    "piezoelectricity": {"structure": "structure"},
    "ferroelectricity": {
        "structure": "structure",
        "positive_structure": "positive_structure",
        "negative_structure": "negative_structure",
    },
    "relax": {"structure": "structure"},
    "md": {"final_structure": "final_structure"},
    "akmc": {"final_structure": "final_structure"},
    "crystor": {"candidates": "structures"},
    "mc": {
        "best_structure": "lowest_energy_structure",
        "final_structure": "final_structure",
        "second_structure": "second_structure",
    },
    "dimer": {"transition_states": "structures"},
    "neb": {"transition_state": "transition_state"},
}


def structural_outputs(task, result):
    """Resolve named ports without selecting arbitrary attributes."""
    if task == "akmc" and getattr(result, "status", None) == "initial_invalid":
        # A failed stationarity check leaves no committed minimum to hand off.
        return {}
    ports = {}
    for name, attr in STRUCTURE_PORTS.get(task, {}).items():
        value = getattr(result, attr, None)
        # The plural registry tag also declares the workflow port type.
        # DimerResult stores verified saddles under its public field name.
        if name == "transition_states" and value is None:
            value = getattr(result, "transition_states", None)
        if name == "best_structure" and value is None:
            value = getattr(result, "lowest_structure", None)
        if value is not None:
            ports[name] = value
    return ports


OFFLINE_TASKS = frozenset({
    "phase", "database", "free_energy", "battery", "acoustics", "vibronic",
    "cluster_expansion", "hydrogen", "dislocation", "markov", "microkinetics",
})


def run_offline(task, params):
    """Use one allow-listed, calculator-free dispatch for CLI and workflows."""
    from importlib import import_module

    if task not in OFFLINE_TASKS:
        raise ValueError(f"Unknown offline task {task}")
    return getattr(import_module(f"canvas.{task}"), f"run_{task}")(params)
