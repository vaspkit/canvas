"""Translate native active-learning INI decks into the shared request."""

from pathlib import Path

from canvas.core.execution import execution_context, validate_execution_support
from canvas.core.parameters import EXECUTION_SPECS
from canvas.md.schema import sanitize_md_params

from .schema import SELECTION_PARAMETERS


def execute_deck(params, filename, *, check, resume, receipt=None):
    """Translate a standalone INI deck into the canonical inline request."""
    from .request import run

    params = dict(params)
    if params.pop("task_type") != ["active_learning"]:
        raise ValueError("active_learning requires its own INPUT.in deck")
    resume_setting = params.pop("resume_calc", False)
    if resume or resume_setting is not False:
        raise ValueError("Use a fresh output directory for select or explore")
    mode = params.pop("active_learning_mode", "select")
    if mode not in ("select", "explore"):
        raise ValueError("active_learning_mode must be select or explore")
    resources = {
        spec.name: params.pop(spec.name)
        for spec in EXECUTION_SPECS if spec.name in params
    }
    validate_execution_support(resources, task="active_learning")
    potential_type = params.pop("potential_type", "mace")
    if potential_type != "mace":
        if params.setdefault("committee_type", potential_type) != potential_type:
            raise ValueError("Conflicting committee_type and potential_type")
    for native, selection in (("compute_device", "device"), ("tensor_dtype", "dtype")):
        if native in params:
            params[selection] = params.pop(native)
    base = Path(filename).resolve().parent
    initial, steps, md = None, None, {}
    if mode == "explore":
        initial = params.pop("input_structure", None)
        if not isinstance(initial, str) or not initial.strip():
            raise ValueError("explore requires an ExtXYZ input_structure")
        initial = (base / Path(initial).expanduser()).resolve(strict=True)
        if not initial.is_file() or initial.suffix.lower() not in (".xyz", ".extxyz"):
            raise ValueError("explore requires an ExtXYZ input_structure")
        steps = params.pop("total_steps", None)
        if type(steps) is not int or steps < 1:
            raise ValueError("explore requires positive integer total_steps")
        md_keys = ("ensemble_type", "timestep_fs", "temperature_k", "random_seed",
                   "friction_per_fs", "fix_com", "zero_angular_momentum",
                   "cell_mode", "target_pressure", "target_pressure_2d", "target_force_1d",
                   "taut_fs", "taup_fs", "nhc_length", "num_subcycles",
                   "exact_initial_temperature")
        md = {key: params.pop(key) for key in md_keys if key in params}
        md.setdefault("ensemble_type", "nve")
        if md["ensemble_type"] not in ("nve", "nvt_langevin", "npt_mtk", "npt_berendsen"):
            raise ValueError("explore requires NVE, Langevin NVT or NPT")
        sanitize_md_params(dict(md, total_steps=steps))
    selection_keys = {spec.name for spec in SELECTION_PARAMETERS}
    if params.keys() - selection_keys:
        raise ValueError(f"Unknown INPUT.in active-learning fields: {sorted(params.keys() - selection_keys)}")
    parameters = params if mode == "select" else {
        "initial": str(initial), "steps": steps, "md": md, "selection": params,
    }
    request = {"active_learning_version": 2, "command": mode, "parameters": parameters}
    with execution_context(resources):
        data, paths = run(request, base, check=check, protected=(filename, receipt))
    return f"active_learning.{mode}", data, paths
