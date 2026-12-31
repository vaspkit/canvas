"""Shared opt-in controls for trajectory and optimization monitoring."""

from math import isfinite
from pathlib import Path

from .schema import ParamSpec


# These tasks share the controller-level evaluation guard. MD, Relax and
# NEB have their own integrator-step and optimizer-step archive semantics.
SCREENED_SCANS = frozenset({
    "eos", "soec", "toec", "tensile", "gsfe", "phonon", "qha", "anharmonic",
    "sscha", "crystor", "mc", "akmc", "dimer", "unfolding",
})


def risk_specs(section):
    """Return per-task specifications without installing global model hooks."""
    thermal = (
        ("risk_temperature_max_k", 0.0, float, "Upper instantaneous MD temperature (K)."),
        ("risk_pressure_abs_gpa", 0.0, float, "Absolute 3D hydrostatic pressure (GPa)."),
    ) if section.lower() == "md" else ()
    return [
        ParamSpec(
            name,
            default,
            kind,
            section=section,
            description=description,
            is_path=default is None,
        )
        for name, default, kind, description in (
            *thermal,
            ("risk_action", "off", str, "off, warn or pause on a risk trigger."),
            ("risk_reference", None, str, "Reference local environments in ExtXYZ."),
            ("risk_committee", None, str, "Accepted MACE committee manifest."),
            ("risk_cutoff_a", 4.0, float, "Environment radius in Å."),
            ("risk_distance", 0.2, float, "Dimensionless environment threshold."),
            ("risk_force_ev_a", 0.2, float, "Committee force spread in eV/Å."),
            ("risk_energy_ev_atom", 0.0, float, "Energy spread in eV/atom. Zero disables."),
            ("risk_stress_ev_a3", 0.0, float, "RMS component spread in eV/Å³. Zero disables."),
            ("risk_calibration", None, str, "Committee-bound group calibration JSON."),
            ("risk_site_labels", None, str, "Independent force labels in ExtXYZ."),
            ("risk_site_groups", None, str, "JSON list of calibration source IDs."),
            ("risk_features", "local", str, "Site descriptor: local or mace."),
            ("risk_coverage", 0.95, float, "Independent source coverage fraction."),
            ("risk_mahalanobis", 0.0, float, "Site distance threshold, zero disables."),
            ("risk_min_distance_a", 0.0, float, "Minimum separation in angstrom."),
            ("risk_interval", 1, int, "Check every N steps including step zero."),
        )
    ]


def resolve_risk(params):
    """Keep the default checkpoint and solver parameters free of new controls."""
    action = params["risk_action"]
    if action not in ("off", "warn", "pause"):
        raise ValueError("risk_action must be off, warn or pause")
    files = [params[k] for k in ("risk_reference", "risk_committee") if params[k]]
    for key in ("risk_energy_ev_atom", "risk_stress_ev_a3", "risk_calibration"):
        if not params.get(key):
            params.pop(key, None)
        elif not params["risk_committee"] or action == "off":
            raise ValueError(f"{key} requires an enabled risk_committee")
        elif key == "risk_calibration":
            if not Path(params[key]).is_file():
                raise FileNotFoundError(params[key])
        elif not isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"Expected a nonnegative finite {key}")
    thermal = False
    for name in ("risk_temperature_max_k", "risk_pressure_abs_gpa"):
        value = params.get(name, 0)
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"Expected finite nonnegative {name}")
        if value:
            thermal = True
        else:
            params.pop(name, None)
    labels = params.get("risk_site_labels")
    groups = params.get("risk_site_groups")
    radius = params.get("risk_min_distance_a", 0)
    distance = params.get("risk_mahalanobis", 0)
    coverage = params.get("risk_coverage", 0.95)
    features = params.get("risk_features", "local")
    if not all(isfinite(v) and v >= 0 for v in (radius, distance)):
        raise ValueError("Site risk thresholds must be finite and nonnegative")
    if bool(labels) != bool(groups) or not 0 < coverage < 1:
        raise ValueError("Pair risk_site_labels with risk_site_groups, 0 < coverage < 1")
    if not labels and coverage != 0.95:
        raise ValueError("risk_coverage requires site calibration labels")
    if features not in ("local", "mace") or (
        features == "mace" and not (labels or distance)
    ):
        raise ValueError("Use local or mace for active site risk features")
    if (labels or distance) and not params.get("risk_reference"):
        raise ValueError("Provide risk_reference for site diagnostics")
    if labels:
        files.extend([labels, groups])
    if not labels and not distance and not radius:
        for key in ("risk_site_labels", "risk_site_groups", "risk_features",
                    "risk_coverage", "risk_mahalanobis", "risk_min_distance_a"):
            params.pop(key, None)
    if action == "off":
        if files or radius or thermal:
            raise ValueError("Choose risk_action=warn or pause for monitoring")
        for spec in risk_specs(""):
            params.pop(spec.name, None)
        return
    if not files and not radius and not thermal:
        raise ValueError("Provide risk_reference or risk_committee")
    for file in files:
        if not Path(file).is_file():
            raise FileNotFoundError(file)
    for k in ("risk_cutoff_a", "risk_distance", "risk_force_ev_a", "risk_interval"):
        if not params[k] or params[k] <= 0 or not isfinite(params[k]):
            raise ValueError(f"Expected positive finite {k}")
    if params["risk_distance"] > 1:
        raise ValueError("risk_distance must not exceed one")
