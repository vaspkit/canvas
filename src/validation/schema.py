"""Shared configuration for potential validation."""

import json
import math
from pathlib import Path

from canvas.io.schema import ParamSpec

TASK_NAME = "validation"
TASK_DESCRIPTION = "Validate interatomic models against labels and physical identities."
TASK_ALIASES = ()
MODEL_ACTION_HELP = {
    "inspect": "Show model metadata and supported elements.",
    "export": "Export and verify a TorchScript model.",
    "verify": "Check an export against the original model.",
    "benchmark": "Measure inference speed or run a test suite.",
    "compare": "Compare predictions on the same structure.",
    "register": "Add model metadata to the local registry.",
    "report": "Summarize recorded timings and errors.",
    "recommend": "Find the fastest model that meets the limits.",
    "assess": "Assess reliability for a structure or task.",
}
MODEL_ACTIONS = tuple(MODEL_ACTION_HELP)


def canonical_model_action(name):
    """Resolve the legacy spelling without advertising it as a separate action."""
    return "assess" if name == "doctor" else name


VALIDATION_SPECS = [
    ParamSpec(
        key,
        default,
        type(default),
        section="VALIDATION",
        description=description,
        is_path=key
        in ("output_dir", "reference_file", "property_file", "spectrum_file",
            "domain_reference", "domain_holdout"),
    )
    for key, default, description in (
        ("automation", {}, "One confidence, targets, extended, physical, lifecycle, "
         "deploy, assess, drift, data_audit, convergence, error_budget or materials action."),
        ("suite", "none", "Archive panel, quick live input, or standard with live."),
        ("live", False, "Compute current model predictions for a benchmark panel."),
        ("preset", "none", "Task-specific reliability checks for model assess."),
        ("model_action", "none", ", ".join(MODEL_ACTIONS)),
        ("model_conditions", {}, "Temperature, pressure, strain and field conditions."),
        ("model_condition_widths", {}, "Joint neighborhood widths in native units."),
        ("model_limits", {}, "Maximum native RMSEs and optional peak_rss_bytes."),
        ("model_repeats", 3, "Number of timed warm inference calls."),
        ("model_atol", 1e-8, "Absolute deployment error in each native unit."),
        ("model_rtol", 1e-8, "Relative deployment error away from zero."),
        ("output_dir", "validation_results", "Validation output directory."),
        ("reference_file", "none", "Labeled ExtXYZ dataset, optional."),
        ("reliability_target", "none", "Target for capability and error checks."),
        ("domain_reference", "none", "Reference environments in ExtXYZ."),
        ("domain_holdout", "none", "Independent ExtXYZ with config_type labels."),
        ("environment_cutoff", 4.0, "Local descriptor radius in angstrom."),
        ("environment_threshold", 0.2, "Warn at or above this local distance."),
        ("property_file", "none", "Material references in JSON, YAML, CSV or DAT."),
        ("compare_files", [], "Independent single-file models for property checks."),
        ("compare_types", [], "Potential type for each independent model."),
        ("properties", [], "Static, phonon, scenario and performance checks."),
        ("application", "general", "Select the target property family for ranking."),
        ("frequency_unit", "THz", "Spectrum input unit: THz, GHz, cm^-1 or meV."),
        ("sparse_spectrum", False, "Accept incomplete frequency observations."),
        ("track_branches", False, "Connect modes using eigenvector subspaces."),
        ("propagation", {}, "Committee settings for phonon, elastic, barrier or thermal."),
        ("task_options", {}, "Scenario settings keyed by native task name."),
        ("replot_only", False, "Regenerate comparison figures from the saved summary."),
        ("reuse_results", False, "Reuse verified completed native stages."),
        ("check_convergence", False, "Run an explicit convergence scan per model."),
        ("convergence_options", {}, "Shared CANVAS convergence scan settings."),
        ("relax_each_model", False, "Relax a fresh copy for each potential."),
        ("compare_heads", [], "Optional dataset heads aligned to compare_files."),
        ("finite_disp", 0.01, "Phonon central displacement in angstrom."),
        ("dos_mesh", [8, 8, 8], "Regular phonon DOS mesh."),
        ("spectrum_file", "none", "Reference fractional q and THz or Phonopy YAML."),
        ("check_accuracy", True, "Compare available labels when a file is provided."),
        ("check_forces", True, "Check Cartesian energy derivatives."),
        ("check_stress", False, "Check six homogeneous strain derivatives."),
        ("check_precision", True, "Enable automatic float32 or custom probes."),
        ("compare_precision", False, "Compare FP32 and FP64 on the same cell."),
        ("force_tol", 0.001, "Target atomic force norm in eV/angstrom."),
        ("energy_tolerance", 1e-5, "Precision budget in eV per atom."),
        ("stress_tolerance", 1e-5, "Stress budget in eV per cubic angstrom."),
        ("frequency_tolerance", 0.05, "Gamma frequency budget in THz."),
        ("stiffness_tolerance", 0.5, "Elastic component budget in GPa."),
        ("force_steps", [], "Additional force probe displacements in angstrom."),
        ("stress_steps", [], "Additional dimensionless stress probe strains."),
        ("check_symmetry", True, "Check translations, rotations and permutations."),
        ("check_elastic", False, "Clamped-ion stiffness by small strains in 3D."),
        ("check_phonon", False, "Gamma frequencies by finite displacement in 3D."),
        ("phonon_supercell", [1, 1, 1], "Positive repeats for Gamma IFCs."),
        ("check_nve", False, "Compare NVE drift at two time steps."),
        ("temperature", 300.0, "Initial kinetic temperature in K."),
        ("time_step", 1.0, "Coarser Verlet time step in fs."),
        ("md_steps", 100, "Number of coarse time steps."),
        ("displacement", 1e-4, "Central difference displacement in angstrom."),
        ("strain_step", 1e-5, "Dimensionless strain increment."),
        ("volume_scales", [], "Optional volume ratios for static EOS checks."),
        ("element_metrics", True, "Resolve force errors by species."),
        ("group_metrics", True, "Resolve errors by config_type."),
        ("committee_files", [], "Additional checkpoints with a common reference."),
        ("committee_types", [], "Optional potential types for added members."),
    )
]


def _propagation_settings(selection):
    if isinstance(selection, str):
        selection = json.loads(selection)
    if not isinstance(selection, dict):
        raise ValueError("propagation requires a JSON object")
    allowed = {
        "phonon": {"relax", "qpoints", "degen_tol"},
        "elastic": {"relax"},
        "eos": {"relax", "volume_ratios", "fit"},
        "defect": {"relax", "path", "chemical_potentials"},
        "barrier": {"optimize", "path"},
        "thermal": {"trajectory", "interval_fs", "max_lag", "thickness_a"},
    }
    for key, options in selection.items():
        if (
            key not in allowed
            or not isinstance(options, dict)
            or set(options) - allowed[key] - {"errors"}
        ):
            raise ValueError(f"Invalid propagation settings for {key}")
        for field in ("relax", "optimize"):
            if field not in options:
                continue
            values = options[field]
            keys = {"force_tol", "max_iters"}
            if field == "optimize":
                keys.update(("image_count", "climb_image", "interp_method",
                             "variable_cell", "stress_tol", "in_plane_stress_tol"))
            if not isinstance(values, dict) or values.keys() - keys:
                raise ValueError(f"Invalid {key}.{field} settings")
            for name, v in values.items():
                if name in ("climb_image", "variable_cell"):
                    valid = type(v) is bool
                elif name == "interp_method":
                    valid = v in ("linear", "idpp")
                elif name in ("max_iters", "image_count"):
                    valid = type(v) is int and v > 0
                else:
                    valid = type(v) in (float, int) and math.isfinite(v) and v > 0
                if not valid:
                    raise ValueError(f"Invalid {key}.{field}.{name}")
        errors = options.get("errors", {})
        if not isinstance(errors, dict) or set(errors) - {
            "sampling_se",
            "numerical_error",
            "size_shift",
        }:
            raise ValueError(f"Invalid separate error estimates for {key}")
    if "eos" in selection:
        from .materials import volume_grid

        data = selection["eos"]
        grid, _ = volume_grid(data.get("volume_ratios"))
        if type(data.get("fit", False)) is not bool or (data.get("fit") and len(grid) < 4):
            raise ValueError("Use boolean fit and at least four volumes for SJEOS")
    if "thermal" in selection:
        data = selection["thermal"]
        dt = data.get("interval_fs")
        lag = data.get("max_lag")
        thickness = data.get("thickness_a", 0.0)
        if (
            type(dt) not in (int, float)
            or not math.isfinite(dt)
            or dt <= 0
            or type(lag) is not int
            or lag < 1
        ):
            raise ValueError(
                "Require positive interval_fs and positive integer max_lag"
            )
        if (
            type(thickness) not in (int, float)
            or not math.isfinite(thickness)
            or thickness < 0
        ):
            raise ValueError("thickness_a must be finite and nonnegative")
    if "phonon" in selection:
        import numpy as np

        q = np.asarray(selection["phonon"].get("qpoints", [[0, 0, 0]]))
        tol = selection["phonon"].get("degen_tol", 1e-5)
        if (
            q.ndim != 2
            or q.shape[1] != 3
            or not len(q)
            or q.dtype.kind not in "fiu"
            or not np.isfinite(q).all()
            or type(tol) not in (int, float)
            or not math.isfinite(tol)
            or tol < 0
        ):
            raise ValueError(
                "Require finite fractional qpoints (Q,3) and degen_tol >= 0"
            )
    propagation_files(selection)
    return selection


def propagation_files(selection):
    """Resolve file fields consistently for preflight and calculation."""
    if isinstance(selection, str):
        selection = json.loads(selection)
    if not isinstance(selection, dict):
        raise ValueError("propagation requires a JSON object")
    files = {}
    for key, name in (("barrier", "path"), ("thermal", "trajectory"), ("defect", "path")):
        if key in selection:
            if not isinstance(selection[key], dict):
                raise ValueError(f"Invalid propagation settings for {key}")
            source = selection[key].get(name)
            if not isinstance(source, (str, Path)) or not str(source).strip():
                raise ValueError(f"Provide {key}.{name} as an ExtXYZ file")
            files[key] = Path(source).expanduser()
    return files


def resolve_validation_params(params=None):
    """Validate finite increments and reference inputs before evaluating."""
    raw = params or {}
    p = {s.name: raw.get(s.name, s.default) for s in VALIDATION_SPECS}
    for spec in VALIDATION_SPECS:
        if spec.type is bool and type(p[spec.name]) is not bool:
            raise ValueError(f"{spec.name} must be true or false")
    from .automation import resolve_automation

    operation = p["automation"] = resolve_automation(p["automation"])
    if p["suite"] != "none" or p["live"]:
        from .suite import PANELS

        panel = p["suite"]
        request = {"action": "materials", "panel": panel}
        if p["live"] or panel == "quick":
            request["live"] = True
        if (not isinstance(panel, str)
                or panel not in (("quick", "standard") if request.get("live") else PANELS)
                or p["model_action"] not in ("none", "benchmark")
                or operation not in ({}, request)):
            raise ValueError("Use a benchmark panel, quick or standard --live")
        p["model_action"] = "none"
        operation = p["automation"] = request
    if canonical_model_action(p["model_action"]) == "assess":
        if operation and canonical_model_action(operation["action"]) != "assess":
            raise ValueError("model assess requires an assessment request")
        # Preserve the requested action in old JSON receipts and caller-owned data.
        operation = p["automation"] = operation or {"action": p["model_action"]}
        p["model_action"] = "none"
    assessment = canonical_model_action(operation.get("action")) == "assess"
    if p["preset"] != "none":
        if not assessment or operation.get("preset", p["preset"]) != p["preset"]:
            raise ValueError("Use one preset with model assess")
        operation = p["automation"] = dict(operation, preset=p["preset"])
    if assessment and "preset" in operation:
        from .presets import PRESETS
        if operation["preset"] not in PRESETS:
            raise ValueError(f"Unknown model assess preset. Choose {PRESETS}")
    if operation and (p["model_action"] != "none" or p["replot_only"] or p["propagation"]):
        raise ValueError("Run automation separately from other validation actions")
    selection = p["propagation"] = _propagation_settings(p["propagation"])
    if selection and (p["model_action"] != "none" or p["replot_only"]):
        raise ValueError("Run propagation separately from model actions and replay")
    action = p["model_action"]
    if action != "none" and action not in MODEL_ACTIONS:
        raise ValueError("Unsupported model_action")
    from .applicability import QUANTITIES

    limits = p["model_limits"]
    if isinstance(limits, str):
        limits = p["model_limits"] = json.loads(limits)
    if (not isinstance(limits, dict)
            or set(limits) - set(QUANTITIES) - {"peak_rss_bytes"}
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   for v in limits.values())):
        raise ValueError("Expected finite nonnegative model_limits in native units")
    if action == "recommend":
        if not set(limits).intersection(QUANTITIES):
            raise ValueError("Recommendation requires explicit label RMSE limits")
        if str(p["reference_file"]).lower() in ("none", "", "null"):
            raise ValueError("Recommendation requires matched reference_file")
    elif limits:
        raise ValueError("Use model_limits with model_action=recommend")
    conditions = p["model_conditions"]
    if isinstance(conditions, str):
        conditions = p["model_conditions"] = json.loads(conditions)
    if (not isinstance(conditions, dict)
            or set(conditions) - {"temperature_k", "pressure_gpa", "strain",
                                  "field_norm_v_a"}
            or any(type(x) not in (int, float) or not math.isfinite(x)
                   for x in conditions.values())
            or conditions.get("temperature_k", 0) < 0
            or conditions.get("field_norm_v_a", 0) < 0):
        raise ValueError("Supply finite temperature_k, pressure_gpa, strain or field_norm_v_a")
    widths = p["model_condition_widths"]
    if isinstance(widths, str):
        widths = p["model_condition_widths"] = json.loads(widths)
    if (not isinstance(widths, dict)
            or set(widths) - {"temperature_k", "pressure_gpa", "strain",
                              "field_norm_v_a", "density_g_cm3", "coordination"}
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                   for x in widths.values())
            or widths and set(conditions) - set(widths)):
        raise ValueError("Use positive joint widths for every requested condition")
    if action == "none" and (conditions or widths):
        raise ValueError("model_conditions requires a model action")
    if action != "none":
        if p["replot_only"] or p["properties"] or p["committee_files"]:
            raise ValueError("Use model actions separately from validation suites")
        if bool(p["compare_files"]) != (action == "compare"):
            raise ValueError("Only compare requires compare_files and compare_types")
        if type(p["model_repeats"]) is not int or p["model_repeats"] < 1:
            raise ValueError("model_repeats must be a positive integer")
        for key in ("model_atol", "model_rtol"):
            v = p[key]
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
    if p["replot_only"]:
        return p
    from .reliability import TARGETS

    target = str(p["reliability_target"]).strip().lower()
    if target != "none" and target not in TARGETS:
        raise ValueError(f"Unknown reliability_target. Choose none or {list(TARGETS)}")
    p["reliability_target"] = target
    for key in ("domain_reference", "domain_holdout"):
        if str(p[key]).lower() in ("none", "", "null"):
            p[key] = None
        elif not Path(p[key]).is_file():
            raise FileNotFoundError(p[key])
    if p["domain_holdout"] and not p["domain_reference"]:
        raise ValueError("domain_holdout requires domain_reference")
    for key in ("environment_cutoff", "environment_threshold"):
        x = p[key]
        if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if p["environment_threshold"] > 1:
        raise ValueError("environment_threshold cannot exceed 1")
    for key in ("properties", "compare_heads"):
        if not isinstance(p[key], (list, tuple)) or not all(
            isinstance(v, str) and v.strip() for v in p[key]
        ):
            raise ValueError(f"{key} requires a list of nonempty strings")
    from .scenarios import TASKS
    from .sources import frequency_factor

    choices = {"eos", "elastic", "phonon", "dos", "performance", *TASKS}
    if p["application"] not in {
        "general",
        "relax",
        "crystor",
        "eos",
        "elastic",
        "phonon",
        *TASKS,
    }:
        raise ValueError("Unknown validation application")
    frequency_factor(p["frequency_unit"])
    for key in ("task_options", "convergence_options"):
        if isinstance(p[key], str):
            p[key] = json.loads(p[key])
        if not isinstance(p[key], dict):
            raise ValueError(f"{key} requires a JSON object")
    from canvas.io.json_config import task_specs

    for task, settings in p["task_options"].items():
        if (
            task not in TASKS
            or task not in p["properties"]
            or not isinstance(settings, dict)
        ):
            raise ValueError(
                f"Select {task} in properties and provide a settings object"
            )
        valid = {
            s.name
            for s in task_specs(task)
            if not s.is_path
            and not s.name.startswith(("output", "checkpoint", "resume", "restart"))
        }
        if task == "md":
            valid.update(("analysis_selection", "rdf_radius_A"))
            valid.discard("analysis_options_file")
            radius = settings.get("rdf_radius_A")
            if radius is not None and (
                type(radius) not in (int, float)
                or not math.isfinite(radius)
                or radius <= 0
            ):
                raise ValueError("rdf_radius_A must be positive and finite")
        if set(settings) - valid:
            raise ValueError(
                f"Unsupported {task} settings: {sorted(set(settings)-valid)}"
            )
    if "md" in p["properties"] and "total_steps" not in p["task_options"].get("md", {}):
        raise ValueError("Provide task_options.md.total_steps explicitly")
    if "gsfe" in p["properties"] and not p["task_options"].get("gsfe", {}).get(
        "path_segments"
    ):
        raise ValueError("Provide task_options.gsfe.path_segments")
    if p["check_convergence"]:
        from canvas.convergence.schema import (
            CONVERGENCE_SPECS,
            resolve_convergence_params,
        )

        scan = p["convergence_options"]
        if (
            not {"scan_task", "scan_parameter", "scan_values", "observable"}
            <= scan.keys()
        ):
            raise ValueError(
                "Specify scan_task, scan_parameter, scan_values and observable"
            )
        if set(scan) - {spec.name for spec in CONVERGENCE_SPECS} or scan.get(
            "compare_precision"
        ):
            raise ValueError("Use canonical single-precision-setting scan options")
        resolve_convergence_params(scan)
    elif p["convergence_options"]:
        raise ValueError("Enable check_convergence to use convergence_options")
    if set(p["properties"]) - choices:
        raise ValueError(f"Choose validation properties from {sorted(choices)}")
    if str(p["spectrum_file"]).lower() in ("none", "", "null"):
        p["spectrum_file"] = None
    elif "phonon" not in p["properties"]:
        raise ValueError("spectrum_file requires phonon in properties")
    elif not Path(p["spectrum_file"]).is_file():
        raise FileNotFoundError(p["spectrum_file"])
    if p["sparse_spectrum"] and not p["spectrum_file"]:
        raise ValueError("sparse_spectrum requires spectrum_file")
    if p["track_branches"] and "phonon" not in p["properties"]:
        raise ValueError("track_branches requires phonon")
    if (
        not isinstance(p["dos_mesh"], (tuple, list))
        or len(p["dos_mesh"]) != 3
        or any(type(n) is not int or n < 2 for n in p["dos_mesh"])
    ):
        raise ValueError("dos_mesh needs three integers >= 2")
    if "elastic" in p["properties"]:
        p["check_elastic"] = True
    if {"phonon", "dos"}.intersection(p["properties"]):
        p["check_phonon"] = True
    if p["compare_precision"] or target != "none":
        for key in (
            "force_tol",
            "energy_tolerance",
            "stress_tolerance",
            "frequency_tolerance",
            "stiffness_tolerance",
        ):
            value = p[key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be positive and finite")
    for key in ("temperature", "time_step", "md_steps", "displacement", "strain_step"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if p["strain_step"] >= 1 or type(p["md_steps"]) is not int:
        raise ValueError("Require strain_step < 1 and integer md_steps")
    for key in (
        "compare_files",
        "compare_types",
        "committee_files",
        "committee_types",
        "volume_scales",
        "force_steps",
        "stress_steps",
        "phonon_supercell",
    ):
        if not isinstance(p[key], (tuple, list)):
            raise ValueError(f"{key} requires a list")
    for key, flag in (
        ("force_steps", "check_forces"),
        ("stress_steps", "check_stress"),
    ):
        steps = p[key]
        if not steps:
            continue
        if not p["check_precision"] or not p[flag]:
            raise ValueError(f"{key} requires check_precision and {flag}")
        if any(
            type(h) not in (int, float) or not math.isfinite(h) or h <= 0 for h in steps
        ):
            raise ValueError(f"{key} requires positive finite steps")
        if key == "stress_steps" and max(steps) >= 1:
            raise ValueError("stress_steps must be below 1")
    if any(
        type(x) not in (float, int) or not math.isfinite(x) or x <= 0
        for x in p["volume_scales"]
    ):
        raise ValueError("volume_scales must be positive finite ratios")
    if any(
        not isinstance(entry, str) or not entry.strip()
        for key in (
            "committee_files",
            "committee_types",
            "compare_files",
            "compare_types",
        )
        for entry in p[key]
    ):
        raise ValueError("Model settings require lists of nonempty strings")
    if p["committee_types"] and len(p["committee_types"]) != len(p["committee_files"]):
        raise ValueError("Provide one committee type per additional file")
    if len(p["compare_types"]) != len(p["compare_files"]):
        raise ValueError("Match compare_types to compare_files one-to-one")
    if p["compare_heads"] and len(p["compare_heads"]) != len(p["compare_files"]):
        raise ValueError("Match compare_heads to compare_files one-to-one")
    if "eos" in p["properties"] and not p["volume_scales"]:
        p["volume_scales"] = [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06]
    if "eos" in p["properties"] and len(set(p["volume_scales"])) < 5:
        raise ValueError("EOS comparison needs at least five distinct volume scales")
    if p["compare_files"] and p["committee_files"]:
        raise ValueError("Run independent comparisons separately from committees")
    if str(p["property_file"]).lower() in ("none", "", "null"):
        p["property_file"] = None
    elif not Path(p["property_file"]).is_file():
        raise FileNotFoundError(p["property_file"])
    if str(p["reference_file"]).lower() in ("none", "", "null"):
        p["reference_file"] = None
    elif not Path(p["reference_file"]).is_file():
        raise FileNotFoundError(p["reference_file"])
    if len(p["phonon_supercell"]) != 3 or any(
        type(n) is not int or n < 1 for n in p["phonon_supercell"]
    ):
        raise ValueError("phonon_supercell needs three positive integers")
    if {"phonon", "dos"}.intersection(p["properties"]) and min(
        p["phonon_supercell"]
    ) < 2:
        raise ValueError("Dispersion and DOS need phonon_supercell >= 2 on all axes")
    for key in ["finite_disp"] + (["force_tol"] if p["relax_each_model"] else []):
        if type(p[key]) not in (float, int) or not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    from canvas.core.execution import validate_execution_support

    p["inference_batch"] = validate_execution_support(raw, "validation")[
        "inference_batch"
    ]
    if p["inference_batch"] > 1 and not (p["check_accuracy"] and p["reference_file"]):
        raise ValueError(
            "Batched validation requires check_accuracy and reference_file"
        )
    if (selection or operation) and (
        p["application"] != "general" or target != "none" or any(
            p[key] for key in (
                "properties", "compare_files", "reference_file", "domain_reference",
                "property_file", "volume_scales", "check_convergence", "compare_precision",
                "check_nve", "check_elastic", "check_phonon", "relax_each_model",
                "force_steps", "stress_steps",
            )
        )
    ):
        raise ValueError("Run propagation or automation separately from diagnostic suites")
    p["auto_plot"] = raw.get("auto_plot", True)
    return p
