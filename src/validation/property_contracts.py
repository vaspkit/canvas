"""Shared live property contracts and disjoint matched-archive acceptance."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .extended import _FIELDS, _bulk, _rates, _static, _velocities
from .extended_archive import _UNITS, activation, archived
from .propagation import _check_cell, _spread

EXTENDED = frozenset(_FIELDS)
LIVE = EXTENDED | {"eos", "elastic", "defect", "barrier", "phonon"}
_COMPONENTS = {
    "eos": ("volume", "bulk_modulus", "b_prime"),
    "qha": ("v0_t", "b_t", "b_s", "alpha_v", "alpha_l", "cv", "cp"),
    "tensile": ("sampled_peak", "critical_strain"),
    "gsfe": ("minimum", "maximum"),
    "phase": ("ordering",),
}


def catalog():
    """Expose input roles explicitly. Archived data cannot drive a live fit."""
    from canvas.active_learning.target_stencils import _FIELDS as targets

    return {
        key: dict(
            live_probe=key in LIVE,
            acquisition=key in LIVE,
            independent_gate=key in LIVE,
            propagation=key in LIVE or key == "thermal",
            archive_units=_UNITS.get(key, ()),
            components=_COMPONENTS.get(key, ()),
            target=(
                ("migration" if key == "barrier" else key)
                if key in targets or key == "barrier"
                else None
            ),
            fit=key
            in {
                "barrier",
                "eos",
                "elastic",
                "defect",
                "phonon",
                "surface",
                "gsfe",
                "phase",
                "tensile",
            },
        )
        for key in sorted(LIVE | _UNITS.keys() | {"thermal"})
    }


def check_inline(kind, frames, options, component):
    """Use inline geometries only so preflight can check all held-out sites."""
    if options.keys() - (_FIELDS[kind] - {"path"}):
        raise ValueError(f"Unexpected {kind} probe settings")
    if component is not None and component not in _COMPONENTS.get(kind, ()):
        raise ValueError(f"Unknown {kind} component")
    if kind == "qha" and component is None:
        raise ValueError("Select a single dimensional QHA series")
    count = len(frames)
    if kind == "hopping_rate":
        if count < 3:
            raise ValueError("A path needs an interior image")
        for image in frames[1:]:
            _check_cell(frames[0], image)
    elif kind in ("phase", "surface"):
        if count < 2:
            raise ValueError("Include at least one comparison structure")
    elif count != 1:
        raise ValueError(f"Supply one host for {kind}")


def inline(kind, frames, ensemble, options, component):
    """Return member-first arrays without reducing across models prematurely."""
    cell = frames[0]
    ids = ensemble.member_identities
    args = cell, ensemble.members, ids
    if kind in ("qha", "toec", "group_velocity"):
        with TemporaryDirectory() as scratch:
            if kind == "group_velocity":
                return _velocities(*args, options, Path(scratch))
            row = _bulk(*args, kind, options, Path(scratch))
            return row["curves"][component] if kind == "qha" else row
    if kind == "hopping_rate":
        return _rates(*args, options, images=frames)
    row = _static(*args, kind, options, states=frames[1:] or None)
    if component is None:
        return row
    if component == "sampled_peak":
        return row[component]
    values = row["values"]
    if component == "critical_strain":
        # First maximum of each sampled curve, without extrapolation.
        peak = np.argmax(values, axis=1)
        return _spread(np.asarray(options["strains"])[peak], ids, "1", {})
    if component == "ordering":
        # -1, 0, +1 relative to the input phase energy per atom.
        return _spread(np.sign(values), ids, "1", {})
    fn = np.min if component == "minimum" else np.max
    return _spread(fn(values, axis=1), ids, row["unit"], {})


def assess_archive(settings):
    """Gate member-wise errors against disjoint references on identical axes."""
    fit = settings.get("fit_activation", False)
    if type(fit) is not bool:
        raise ValueError("fit_activation must be boolean")
    if settings.keys() - {
        "members_file",
        "criteria",
        "baseline_file",
        "fit_activation",
    }:
        raise ValueError("Unexpected archive settings")
    result = archived(settings["members_file"])
    if fit:
        activation(result)
    if "criteria" not in settings and "baseline_file" not in settings:
        return result
    rules = settings.get("criteria")
    if not isinstance(rules, dict) or not rules:
        raise ValueError("Supply at least one archive criterion")
    old = archived(settings["baseline_file"]) if "baseline_file" in settings else None
    sources = set(result["sources"])
    if old:
        if fit:
            activation(old)
        sources.update(old["sources"])
        result["baseline_sha256"] = old["source_sha256"]
    decisions = {}
    for key, rule in rules.items():
        required = {"source", "unit", "axes", "expected", "limit"}
        if (
            not isinstance(rule, dict)
            or not required <= rule.keys()
            or rule.keys() - required - {"max_increase", "max_sampling_se"}
            or key not in result["properties"]
        ):
            raise ValueError(f"Invalid archive criterion for {key}")
        source = rule["source"]
        if not isinstance(source, str) or not source.strip() or source in sources:
            raise ValueError("Use an independent reference source")
        for field in ("limit", "max_increase", "max_sampling_se"):
            x = rule.get(field, 0)
            if type(x) not in (int, float) or not 0 <= x < np.inf:
                raise ValueError(f"Invalid {field}")
        expected = np.asarray(rule["expected"])

        def errors(report):
            row = report["properties"].get(key)
            if (
                not row
                or row["unit"] != rule["unit"]
                or row["axes"] != rule["axes"]
                or expected.dtype.kind not in "iuf"
                or not np.isfinite(expected).all()
                or expected.shape != row["values"].shape[1:]
            ):
                raise ValueError(f"Unmatched reference for {key}")
            return np.abs(row["values"] - expected)

        err = errors(result)
        reasons = []
        row = decisions[key] = dict(
            criterion=rule,
            max_error=err.max(),
            worst_index=np.unravel_index(err.argmax(), err.shape),
        )
        if err.max() > rule["limit"]:
            reasons.append("absolute_error")
        if old:
            # Compare worst-member envelopes per component, not shuffled seeds.
            row["max_increase"] = (err.max(0) - errors(old).max(0)).max()
            if row["max_increase"] > rule.get("max_increase", 0):
                reasons.append("regression")
        elif "max_increase" in rule:
            raise ValueError("Regression checks require baseline_file")
        if "max_sampling_se" in rule:
            se = result["properties"][key].get("member_sampling_se")
            if se is None or se.max() > rule["max_sampling_se"]:
                reasons.append("insufficient_sampling")
        row.update(reasons=reasons, accepted=not reasons)
    result.update(
        decisions=decisions, accepted=all(x["accepted"] for x in decisions.values())
    )
    return result
