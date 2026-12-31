"""Compare matched archived predictions on a declared reference set."""

import math
import re

import numpy as np

from .ranking import metrics

QUANTITIES = ("energy_eV_atom", "force_eV_A", "stress_eV_A3")


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _vector(values, name):
    if not isinstance(values, list) or any(
        type(value) not in (float, int) or not math.isfinite(value)
        for value in values
    ):
        raise ValueError(f"{name} needs a flat list of finite components.")
    return np.asarray(values, dtype=float)


def compare_model_evidence(reference, candidates, *, limits=None):
    """Rank archived model predictions by quantity on complete common labels.

    Predictions are supplied in reference component order. The reference hash
    identifies the ordered dataset. It does not authenticate a caller's labels.
    """
    if not isinstance(reference, dict) or not isinstance(candidates, list):
        raise ValueError("Provide a reference object and a list of candidate objects.")
    limits = {} if limits is None else limits
    if not isinstance(limits, dict) or set(limits) - set(QUANTITIES) or any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in limits.values()
    ):
        raise ValueError("Provide finite nonnegative RMSE limits in canonical units.")
    identity = reference.get("sha256")
    if not _sha256(identity):
        raise ValueError("Provide the SHA-256 of the ordered reference dataset.")
    labels = reference.get("labels", {})
    if not isinstance(labels, dict) or not labels or set(labels) - set(QUANTITIES):
        raise ValueError("Provide energy, force or symmetric stress reference labels.")
    truth = {key: _vector(data, key) for key, data in labels.items()}
    if any(not target.size for target in truth.values()):
        raise ValueError("Each supplied label vector must contain at least one value.")
    frame_count = reference.get("frames")
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("Provide the number of reference frames.")
    if ("energy_eV_atom" in truth and len(truth["energy_eV_atom"]) > frame_count
        or "force_eV_A" in truth and len(truth["force_eV_A"]) % 3
        or "stress_eV_A3" in truth and (
            len(truth["stress_eV_A3"]) % 6
            or len(truth["stress_eV_A3"]) // 6 > frame_count
        )
    ):
        raise ValueError("Check energy, force and symmetric stress component counts.")
    if not 1 <= len(candidates) <= 64:
        raise ValueError("Supply between 1 and 64 model records.")

    reports = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be an object.")
        name = candidate.get("id")
        if not isinstance(name, str) or not name.strip() or name in reports:
            raise ValueError("Supply unique nonempty model IDs.")
        if candidate.get("reference_sha256") != identity:
            raise ValueError(f"{name} has a different ordered reference fingerprint.")
        metadata = candidate.get("model", {})
        if not isinstance(metadata, dict) or not _sha256(metadata.get("sha256")):
            raise ValueError(f"{name} needs a model fingerprint.")
        predictions = candidate.get("predictions", {})
        if not isinstance(predictions, dict) or set(predictions) - set(QUANTITIES):
            raise ValueError(f"{name} has unsupported prediction quantities.")
        missing = candidate.get("missing", {})
        if (not isinstance(missing, dict) or set(missing) - set(QUANTITIES)
                or set(missing) & set(predictions)):
            raise ValueError(f"{name} has inconsistent missing quantities.")
        row = reports[name] = {"model": metadata, "quantities": {},
                               "timing_seconds": candidate.get("timing_seconds", {})}
        for key in QUANTITIES:
            target = truth.get(key)
            if target is None:
                row["quantities"][key] = {"status": "missing_reference"}
                continue
            if key not in predictions:
                row["quantities"][key] = {
                    "status": "missing_prediction", "reason": missing.get(key),
                    "count": 0, "reference_count": len(target), "coverage": 0.0,
                }
                continue
            if key == "energy_eV_atom" and (
                not reference.get("energy_basis")
                or candidate.get("energy_basis") != reference["energy_basis"]
            ):
                row["quantities"][key] = {
                    "status": "energy_basis_unverified", "count": 0,
                    "reference_count": len(target), "coverage": 0.0,
                }
                continue
            prediction = _vector(predictions[key], f"{name}.{key}")
            if prediction.shape != target.shape:
                raise ValueError(f"{name}.{key} does not cover the ordered reference.")
            scores = metrics(prediction, target)
            # MAPE is not meaningful for forces or stresses near zero.
            errors = {k: scores[k] for k in ("mae", "rmse", "max_abs")}
            if not all(math.isfinite(x) for x in errors.values()):
                raise ValueError(f"{name}.{key} errors exceed numeric range.")
            row["quantities"][key] = {
                "status": "scored", "count": len(target), "coverage": 1.0,
                "reference_count": len(target), **errors,
                "within_limit": errors["rmse"] <= limits[key] if key in limits else None,
            }
    by_quantity = {
        key: sorted(
            (name for name, row in reports.items()
             if row["quantities"][key]["status"] == "scored"),
            key=lambda name: (reports[name]["quantities"][key]["rmse"], name),
        )
        for key in QUANTITIES
    }
    eligible = [
        name for name, row in reports.items()
        if limits and all(row["quantities"][key].get("within_limit") is True
                          for key in limits)
    ]
    return {
        "reference_sha256": identity, "frames": frame_count,
        "energy_basis": reference.get("energy_basis"), "limits": limits,
        "models": reports, "ranking_by_quantity": by_quantity,
        "meeting_all_supplied_limits": eligible,
        "scope": "Provided reference frames and components only. Model selection requires confirmation.",
    }
