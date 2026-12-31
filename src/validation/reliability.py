"""Scoped screening decisions for one structure, model and target."""

from canvas.io.json_files import digest_file

_FORCE = ("energy", "forces")
TARGETS = {
    "energy": ("energy",),
    "forces": _FORCE,
    "stress": ("energy", "stress"),
    "md": _FORCE,
    "neb": _FORCE,
    "phonon": _FORCE,
    "soec": (*_FORCE, "stress"),
    "piezoelectric": (*_FORCE, "polarization", "born_charges"),
    "dielectric": ("energy", "dielectric_clamped"),
}
_LABELS = {
    "energy": "energy_eV_atom",
    "forces": "force_eV_A",
    "stress": "stress_eV_A3",
}


def preflight(target, info, model):
    """Check declarations before any probe. Do not infer electric capabilities."""
    available = (info or {}).get("properties")
    if available is None:
        available = getattr(model, "implemented_properties", None)
    if available is None:
        raise ValueError(f"Undeclared capabilities for {target}")
    missing = sorted(set(TARGETS[target]) - set(available))
    if missing:
        raise ValueError(f"{target} requires missing model properties: {missing}")


def assess(report, params, info, cell):
    """Separate physical residuals, label errors and extrapolation warnings.

    All gates use absolute component errors, including at zero. A passing
    derivative check does not bound the error of a downstream observable.
    """
    from canvas.active_learning.labeling import _geometry_key

    target = params["reliability_target"]
    required = TARGETS[target]
    limits = dict(
        energy_eV_atom=params["energy_tolerance"],
        force_eV_A=params["force_tol"],
        stress_eV_A3=params["stress_tolerance"],
    )
    consistency = report["consistency"]
    checks = {}
    missing = []

    def test(name, value, quantity):
        if value is None:
            missing.append(name)
            return
        limit = limits[quantity]
        checks[name] = dict(
            value=value, quantity=quantity, limit=limit, passed=bool(value <= limit)
        )

    for prop, name in (
        ("forces", "force_max_error_eV_A"),
        ("stress", "stress_max_error_eV_A3"),
    ):
        if prop in required or name in consistency:
            test(name, consistency.get(name), _LABELS[prop])
    for transform in ("translation", "rotation", "permutation"):
        residuals = consistency.get(transform, {})
        for quantity in required:
            if quantity in _LABELS:
                field = _LABELS[quantity]
                test(f"{transform}.{field}", residuals.get(field), field)
    if target == "md" and "nve" not in report:
        missing.append("nve")
    for i, row in enumerate(report.get("nve", [])):
        test(f"nve.{i}", row["max_abs_eV_atom"], "energy_eV_atom")

    labels = report.get("accuracy", {}).get("all", {})
    for prop in required:
        if prop not in _LABELS:
            missing.append(f"response.{prop}")
        elif params["reference_file"]:
            field = _LABELS[prop]
            test(f"reference.{field}", labels.get(field, {}).get("max_abs"), field)

    failed = [name for name, check in checks.items() if not check["passed"]]
    alert = report.get("domain", {}).get("query", {}).get("alert")
    if failed:
        status = "failed"
    elif alert:
        status = "out_of_domain"
    elif missing:
        status = "insufficient_evidence"
    elif labels:
        status = "passed_on_supplied_labels"
    else:
        status = "consistency_only"
    return dict(
        target=target,
        required=list(required),
        status=status,
        model=info,
        geometry_sha256=_geometry_key(cell),
        pbc=list(map(bool, cell.pbc)),
        elements=sorted(set(cell.elements)),
        checks=checks,
        failed=failed,
        missing=missing,
        environment_alert=alert,
        reference_sha256=(
            digest_file(params["reference_file"]) if params["reference_file"] else None
        ),
        probes={
            k: params[k]
            for k in (
                "displacement",
                "strain_step",
                "check_forces",
                "check_stress",
                "check_symmetry",
                "check_nve",
            )
        },
        scope="Screening on supplied data only. Downstream accuracy is untested.",
    )
