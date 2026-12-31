"""Parameter scans using an existing CANVAS task and a scalar result."""

import json
import math

from canvas.io.schema import ParamSpec

TASK_NAME = "convergence"
TASK_DESCRIPTION = "Scan ordered parameters and identify a stable observable window."
TASK_ALIASES = ()
TASKS = (
    "soec",
    "toec",
    "eos",
    "phonon",
    "qha",
    "md",
    "anharmonic",
    "relax",
    "neb",
    "gsfe",
    "defect",
    "surface",
    "fracture",
    "interface",
    "coexistence",
)
CONVERGENCE_SPECS = [
    ParamSpec(
        key,
        default,
        type(default),
        section="CONVERGENCE",
        description=description,
        is_path=key == "output_prefix",
    )
    for key, default, description in (
        ("compare_precision", False, "Compare identical FP32 and FP64 scans."),
        ("scan_task", "soec", "Calculation to repeat."),
        ("scan_parameter", "strain_range", "Canonical task parameter."),
        ("scan_values", [0.002, 0.001, 0.0005],
         "Ordered trials or one preset name (fast, standard, accurate)."),
        ("scan_axes", {}, "Additional coarse-to-fine arrays for a joint scan."),
        ("refine_steps", 0, "Maximum extra scalar midpoint trials."),
        ("reuse_trials", False, "Resume matching completed native trials."),
        ("export_settings", False, "Save a separate recommended task INI section."),
        ("fixed_parameters", {}, "Other canonical task settings."),
        ("observable", "stiffness_matrix.0.0", "Result field, indices or final mean."),
        ("observable_unit", "GPa", "Label used for reports."),
        ("absolute_tolerance", 0.0, "Absolute error in observable units."),
        ("relative_tolerance", 0.01, "Fraction of larger absolute endpoint."),
        ("stable_steps", 2, "Required consecutive stable intervals."),
        ("scan_replicas", 1, "Independent MD seeds per setting."),
        ("scan_budget", 0, "Maximum settings, zero uses the supplied list."),
        ("max_walltime_s", 0.0, "Stop scheduling settings after this elapsed time."),
        ("stop_when_stable", False, "Stop at the first stable single-axis window."),
        ("output_prefix", "canvas", "Output path stem."),
    )
]


def resolve_convergence_params(params=None):
    """Check scan names and reject accidental changes of output destinations."""
    from canvas.io.json_config import _finite_values, _typed_value, task_specs

    raw = params or {}
    p = {s.name: raw.get(s.name, s.default) for s in CONVERGENCE_SPECS}
    task = p["scan_task"]
    if task not in TASKS:
        raise ValueError(f"scan_task must be one of {TASKS}")
    fixed = p["fixed_parameters"]
    if isinstance(fixed, str):
        fixed = p["fixed_parameters"] = json.loads(fixed)
    if not isinstance(fixed, dict):
        raise ValueError("fixed_parameters must be a mapping")
    key = p["scan_parameter"]
    axes = p["scan_axes"]
    if isinstance(axes, str):
        axes = p["scan_axes"] = json.loads(axes)
    if not isinstance(axes, dict) or key in axes or len(axes) > 7:
        raise ValueError("Use up to seven additional distinct scan_axes.")
    if type(p["compare_precision"]) is not bool:
        raise ValueError("Expected boolean compare_precision")
    if p["compare_precision"] and (
        p["refine_steps"] or p["scan_axes"] or p["scan_task"] not in
        ("soec", "toec", "eos", "phonon", "relax")
    ):
        raise ValueError(
            "Precision comparison needs a fixed single-axis scan of "
            "soec, toec, eos, phonon or relax without refinement"
        )
    deadline = p["max_walltime_s"]
    if isinstance(deadline, bool) or not math.isfinite(deadline) or deadline < 0:
        raise ValueError("max_walltime_s must be finite and nonnegative")
    if type(p["stop_when_stable"]) is not bool:
        raise ValueError("Expected boolean stop_when_stable")
    if p["compare_precision"] and (deadline or p["stop_when_stable"]):
        raise ValueError("Paired precision scans use their existing setting budget.")
    if p["stop_when_stable"] and (
        axes or p["refine_steps"] or task == "coexistence"
        or task == "soec" and (fixed.get("temperature_k") or
                              fixed.get("thermal_temperatures") or
                              key in {"temperature_k", "thermal_temperatures"})
    ):
        raise ValueError(
            "Early stopping requires one axis and the standard single-axis stability criterion."
        )
    for name in ("reuse_trials", "export_settings"):
        if type(p[name]) is not bool:
            raise ValueError(f"Expected boolean {name}")
    if type(p["refine_steps"]) is not int or p["refine_steps"] < 0:
        raise ValueError("Expected nonnegative integer refine_steps")
    from .presets import expand_trials

    replicas = p["scan_replicas"]
    if type(replicas) is not int or replicas < 1:
        raise ValueError("Invalid scan_replicas")
    p["scan_values"] = expand_trials(task, key, p["scan_values"], replicas)
    axes = p["scan_axes"] = {
        name: expand_trials(task, name, values, replicas)
        for name, values in axes.items()
    }
    for secondary, values in axes.items():
        resolve_convergence_params(
            dict(
                p,
                scan_axes={},
                scan_parameter=secondary,
                scan_values=values,
                refine_steps=0,
            )
        )
    specs = {s.name: s for s in task_specs(task)}
    if task in ("md", "soec", "coexistence") and key == "cell_repeat":
        specs[key] = ParamSpec("cell_repeat", [], list)
        if "cell_repeat" in fixed or p["export_settings"]:
            raise ValueError(
                "cell_repeat transforms the structure. Disable export_settings."
            )
        for repeat in p["scan_values"]:
            if (
                not isinstance(repeat, list)
                or len(repeat) != 3
                or any(type(n) is not int or n < 1 for n in repeat)
            ):
                raise ValueError("cell_repeat requires positive integer triples.")
    unknown = ({key} | set(fixed)) - set(specs)
    if unknown or key in fixed or specs[key].is_path:
        raise ValueError(f"Invalid or repeated scan setting: {unknown or key}")
    if any(k.startswith(("output", "checkpoint", "resume")) for k in [key, *fixed]):
        raise ValueError("Trial outputs and checkpoints are managed by convergence.")
    values = p["scan_values"]
    if (
        not isinstance(values, list)
        or len(values) < 2
        or len(set(map(str, values))) != len(values)
    ):
        raise ValueError("Provide at least two distinct ordered scan_values")
    if p["refine_steps"]:
        if (
            axes
            or specs[key].type not in (int, float)
            or not (
                all(x < y for x, y in zip(values, values[1:]))
                or all(x > y for x, y in zip(values, values[1:]))
            )
        ):
            raise ValueError("Refinement requires one monotone numeric axis.")
    _finite_values(values, "scan_values")
    _finite_values(fixed, "fixed_parameters")
    for name, value in fixed.items():
        _typed_value(value, specs[name], name)
    for value in values:
        if key in ("qpoint_mesh", "supercell_matrix") and type(value) is int:
            if value < 1:
                raise ValueError("Mesh sizes must be positive.")
            continue
        _typed_value(value, specs[key], key)
    if any(value in values[:i] for i, value in enumerate(values)):
        raise ValueError("Duplicate scan setting after numeric conversion.")
    for k in ("stable_steps", "scan_budget"):
        if type(p[k]) is not int or p[k] < (0 if k == "scan_budget" else 1):
            raise ValueError(f"Invalid {k}")
    if p["reuse_trials"] and (
        task == "coexistence"
        or (
            task == "soec"
            and (
                fixed.get("temperature_k", 0)
                or fixed.get("thermal_temperatures")
                or "temperature_k" in {key, *axes}
                or "thermal_temperatures" in {key, *axes}
            )
        )
    ):
        raise ValueError(
            "Disable reuse_trials for trials requiring statistical intervals."
        )
    if p["scan_replicas"] > 1 and fixed.get("random_seed", 617) is None:
        raise ValueError("MD replicas need a numeric base random_seed.")
    if p["scan_replicas"] > 1 and (task != "md" or key == "random_seed"):
        raise ValueError("Replicas require MD with a fixed base seed.")
    for k in ("absolute_tolerance", "relative_tolerance"):
        if isinstance(p[k], bool) or not math.isfinite(p[k]) or p[k] < 0:
            raise ValueError(f"Invalid {k}")
    if task == "md" and p["observable"] == "thermal_conductivity.plateau_w_m_k":
        if (
            p["scan_replicas"] < 3
            or p["reuse_trials"]
            or not fixed.get("calculate_thermal_conductivity")
        ):
            raise ValueError(
                "Set calculate_thermal_conductivity=true, scan_replicas>=3 and reuse_trials=false."
            )
    if (
        task == "md"
        and p["reuse_trials"]
        and p["scan_replicas"] == 1
        and fixed.get("random_seed") is None
        and key != "random_seed"
    ):
        raise ValueError("Set random_seed before reusing MD trials.")
    return p
