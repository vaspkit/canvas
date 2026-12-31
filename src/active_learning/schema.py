"""Configuration for offline active-learning selection."""

import math
from pathlib import Path

from canvas.io.schema import ParamSpec, specs_to_defaults
from canvas.potentials.base import BasePotential

from .committee import read_accepted_committee


def _spec(name, default, kind, description, *, is_path=False):
    return ParamSpec(name, default, kind, section="ACTIVE_LEARNING",
                     description=description, is_path=is_path)


SELECTION_PARAMETERS = (
    _spec("trajectories", None, list, "Ordered ExtXYZ input paths."),
    _spec("model_paths", None, list, "Distinct local potential files."),
    _spec("committee_type", "mace", str, "Backend for explicit model_paths."),
    _spec("accepted_committee", None, str, "Published committee manifest for inference.",
          is_path=True),
    _spec("output_dir", "active_learning_selection", str, "New output directory.",
          is_path=True),
    _spec("lower_threshold", None, float, "Candidate threshold in eV/Angstrom."),
    _spec("upper_threshold", None, float, "Quarantine threshold in eV/Angstrom."),
    _spec("disagreement_top_k", 1, int, "Number of highest atomic disagreements averaged for ranking."),
    _spec("budget", None, int, "Maximum selected frames, including audits."),
    _spec("min_frame_spacing", 1, int, "Minimum frame-index separation per trajectory."),
    _spec("frame_stride", 1, int, "Evaluate every nth frame starting at frame zero."),
    _spec("audit_fraction", 0.0, float, "Fraction of the budget reserved for audits."),
    _spec("random_audit_fraction", 0.0, float, "Share of audit slots reserved for random draws."),
    _spec("training_reference", None, str,
          "Training ExtXYZ used to prioritize configurations outside its coverage.",
          is_path=True),
    _spec("error_feedback", None, str, "Reference force error report from an earlier round.",
          is_path=True),
    _spec("feedback_radius", None, float, "Maximum descriptor distance for feedback audits."),
    _spec("feedback_weight", None, float, "Maximum additive feedback contribution to the audit score."),
    _spec("property_acquisition", {}, dict,
          "Unlabelled material probes and noise scales for variance reduction."),
    _spec("property_budget", {}, dict,
          "Candidate slots by target_property, excluding reserved audits."),
    _spec("stratify_by", [], list,
          "Balance defect_environment, strain_bin and/or reaction_channel groups."),
    _spec("balance_trajectories", False, bool,
          "Prioritize trajectories with fewer selected frames."),
    _spec("seed", 42, int, "Random seed for low-disagreement audits."),
    _spec("descriptor_type", "radial", str, "radial or radial_angular descriptor."),
    _spec("local_coverage_top_k", None, int,
          "Use the mean of the k least-covered same-element atomic environments."),
    _spec("descriptor_cutoff", 5.0, float, "Pair histogram cutoff in Angstrom."),
    _spec("descriptor_bins", 24, int, "Number of bins per radial or angular channel."),
    _spec("min_distance_angstrom", None, float, "Optional minimum atomic separation."),
    _spec("dataset_type", "default", str, "Common MACE prediction head."),
    _spec("device", "cpu", str, "MACE execution device."),
    _spec("dtype", "auto", str, "Committee model precision."),
)


def resolve_active_learning_params(params, *, base_dir=None):
    """Validate offline selection settings without initializing MACE."""
    return _resolve_selection(params, base_dir=base_dir, offline=True)


def _resolve_selection(params, *, base_dir, offline):
    """Validate types, scientific bounds and paths without initializing MACE."""
    if not isinstance(params, dict):
        raise ValueError("Selection configuration must be a JSON object")
    if "tensor_dtype" in params:
        params = dict(params)
        requested = params.pop("tensor_dtype")
        if params.setdefault("dtype", requested) != requested:
            raise ValueError("Conflicting tensor_dtype and dtype")
    values = specs_to_defaults(SELECTION_PARAMETERS)
    if not offline:
        del values["trajectories"]
    unknown = params.keys() - values.keys()
    if unknown:
        raise ValueError(f"Unknown active-learning parameters: {sorted(unknown)}")
    values.update(params)
    base = Path.cwd() if base_dir is None else Path(base_dir).expanduser().resolve()
    for spec in SELECTION_PARAMETERS:
        if spec.name not in values:
            continue
        value = values[spec.name]
        if value is None and spec.name in (
            "min_distance_angstrom", "training_reference", "accepted_committee", "model_paths",
            "error_feedback", "feedback_radius", "feedback_weight", "local_coverage_top_k",
        ):
            continue
        if spec.type is float:
            valid = type(value) in (float, int) and math.isfinite(value)
        else:
            valid = type(value) is spec.type
        if not valid or (spec.type is str and not value.strip()):
            raise ValueError(f"{spec.name} requires a finite {spec.type.__name__} value")
        if spec.is_path:
            values[spec.name] = str((base / Path(value).expanduser()).resolve())
    if values["property_acquisition"]:
        from .properties import PropertyAcquisition

        PropertyAcquisition(values["property_acquisition"])
    quotas = values["property_budget"]
    if quotas:
        if (any(not isinstance(k, str) or not k.strip() or type(v) is not int or v < 1
                for k, v in quotas.items())
                or sum(quotas.values()) != values["budget"] - round(
                    values["budget"] * values["audit_fraction"])):
            raise ValueError("property_budget must allocate exactly the non-audit slots")
    strata = values["stratify_by"]
    if (any(field not in ("defect_environment", "strain_bin", "reaction_channel")
            for field in strata) or len(set(strata)) != len(strata)):
        raise ValueError("stratify_by needs distinct defect_environment, strain_bin "
                         "or reaction_channel fields")
    committee_path = values["accepted_committee"]
    if values["committee_type"] != "mace":
        from canvas.potentials import list_available_potentials

        kind = values["committee_type"]
        if kind not in list_available_potentials() or kind in ("meam", "lj", "lennard_jones", "lennardjones", "mace_mp"):
            raise ValueError("Use a supported single-file committee_type")
        if committee_path or values["error_feedback"] or values["dataset_type"] != "default":
            raise ValueError("Non-MACE selection needs model_paths and the default head")
        if values["device"] != "cpu":
            raise ValueError("Non-MACE committee selection currently requires CPU")
    if committee_path is not None and values["model_paths"] is not None:
        raise ValueError("Supply either accepted_committee or model_paths")
    if values["model_paths"] is None and committee_path is None:
        raise ValueError("Supply accepted_committee or at least two model_paths")
    for key, minimum in (("trajectories", 1), ("model_paths", 2)):
        if key not in values or (key == "model_paths" and values[key] is None):
            continue
        paths = values[key]
        if len(paths) < minimum or any(not isinstance(p, str) or not p.strip() for p in paths):
            raise ValueError(f"{key} requires at least {minimum} nonempty file path(s)")
        paths = [str(BasePotential.require_potential_file(
            base / Path(p).expanduser(), owner=key)) for p in paths]
        if len(set(paths)) != len(paths):
            raise ValueError(f"{key} must contain distinct paths")
        values[key] = paths
    reference = values["training_reference"]
    if reference is not None and not Path(reference).is_file():
        raise ValueError(f"training_reference must be an existing ExtXYZ file: {reference}")
    if not 0 <= values["lower_threshold"] < values["upper_threshold"]:
        raise ValueError("Require 0 <= lower_threshold < upper_threshold")
    for name in ("budget", "min_frame_spacing", "frame_stride", "descriptor_bins",
                 "descriptor_cutoff", "disagreement_top_k"):
        if values[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if values["seed"] < 0 or not 0 <= values["audit_fraction"] <= 1:
        raise ValueError("Require seed >= 0 and audit_fraction in [0, 1]")
    if not 0 <= values["random_audit_fraction"] <= 1:
        raise ValueError("random_audit_fraction must be in [0, 1]")
    feedback = values["error_feedback"]
    radius = values["feedback_radius"]
    if (feedback is None) != (radius is None):
        raise ValueError("Supply error_feedback and feedback_radius together")
    if feedback is not None:
        if not Path(feedback).is_file() or reference is None or radius <= 0:
            raise ValueError("Feedback requires an existing report, training_reference and a positive radius")
        if values["lower_threshold"] <= 0:
            raise ValueError("Feedback requires a positive lower_threshold for audit candidates")
        if round(values["budget"] * values["audit_fraction"]) < 1:
            raise ValueError("Feedback requires at least one audit slot")
    weight = values["feedback_weight"]
    if weight is not None and not 0 <= weight <= 1:
        raise ValueError("feedback_weight must be in [0, 1]")
    distance = values["min_distance_angstrom"]
    if distance is not None and not 0 < distance <= values["descriptor_cutoff"]:
        raise ValueError("Require 0 < min_distance_angstrom <= descriptor_cutoff")
    if values["descriptor_type"] not in ("radial", "radial_angular"):
        raise ValueError("descriptor_type must be radial or radial_angular")
    local_k = values["local_coverage_top_k"]
    if local_k is not None and (
        local_k < 1 or reference is None or values["descriptor_type"] != "radial_angular"
        or values["descriptor_bins"] < 2
    ):
        raise ValueError("Local coverage requires positive local_coverage_top_k, training_reference, "
                         "radial_angular and at least two descriptor bins")
    from canvas.potentials.precision import resolve_dtype

    default = "float64" if values["committee_type"] == "mace" else "auto"
    values["dtype"] = resolve_dtype(values["dtype"], default)
    if committee_path is not None:
        committee = read_accepted_committee(committee_path)
        committee_head = committee["dataset_type"]
        if "dataset_type" in params and params["dataset_type"] != committee_head and not (
            params["dataset_type"].lower() == committee_head.lower() == "default"
        ):
            raise ValueError("dataset_type must match the accepted committee")
        values["dataset_type"] = committee_head
    return values
