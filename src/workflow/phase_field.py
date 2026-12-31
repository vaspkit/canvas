"""Validate provenance before exporting measured phase-field parameters."""

from pathlib import Path

import numpy as np

from canvas.io.json_files import atomic_write

CONDITIONS = ("reference_phase", "axes", "temperature_k", "boundary",
              "voigt_order", "shear")


def phase_field_parameters(records, required, *, kinetics=()):
    """Combine compatible coefficients without fitting, rotating or imputing.

    Required maps property names to unit strings. Unknown kinetic parameters
    leave a static model. A kinetic record needs a traceable time calibration.
    """
    if not records or not required or set(kinetics) - set(required):
        raise ValueError("Declare required properties and optional kinetic keys")
    first = records[0]
    if any(first.get(k) is None for k in CONDITIONS):
        raise ValueError("Incomplete phase-field reference state")
    axes = np.asarray(first["axes"], float)
    if (axes.shape != (3, 3) or not np.allclose(
            axes @ axes.T, np.eye(3), rtol=0, atol=1e-10)
            or np.linalg.det(axes) <= 0):
        raise ValueError("A right-handed orthonormal frame is required")
    order = first["voigt_order"]
    if (not isinstance(order, (list, tuple)) or len(order) != 6
            or set(order) != {"xx", "yy", "zz", "yz", "xz", "xy"}):
        raise ValueError("Provide six unique Cartesian Voigt components")
    if not np.isfinite(first["temperature_k"]) or first["temperature_k"] < 0:
        raise ValueError("Temperature must be finite and nonnegative")
    if not all(first[k] for k in ("reference_phase", "shear", "boundary")):
        raise ValueError("Missing physical boundary or reference convention")
    parameters = {}
    missing = dict.fromkeys(required, "missing")
    for item in records:
        key = item["property"]
        if key not in required or missing.get(key) != "missing":
            raise ValueError(f"Duplicate or unknown coefficient {key}")
        for condition in CONDITIONS:
            if not np.array_equal(item.get(condition), first[condition]):
                raise ValueError(f"Incompatible {condition} for {key}")
        if (item.get("unit") != required[key] or not item.get("source")
                or item.get("uncertainty") is None or not item.get("fit_range")):
            raise ValueError(f"Missing metadata or incompatible unit for {key}")
        limits = np.asarray(item["fit_range"], float)
        if (limits.ndim < 1 or limits.shape[-1] != 2
                or not np.isfinite(limits).all()
                or (limits[..., 0] > limits[..., 1]).any()):
            raise ValueError(f"Invalid fit interval for {key}")
        values = np.asarray(item["values"], float)
        err = np.asarray(item["uncertainty"], float)
        if (not values.size or not np.isfinite(values).all()
                or not np.isfinite(err).all() or np.any(err < 0)
                or err.shape not in [(), values.shape]):
            raise ValueError("Invalid coefficient array or uncertainty")
        if key in kinetics and not item.get("time_calibration"):
            missing[key] = "missing_time_calibration"
            continue
        parameters[key] = {**item, "values": values.tolist(),
                           "uncertainty": err.tolist()}
        del missing[key]
    dynamic = bool(kinetics) and not missing
    if not dynamic:
        for key in kinetics:
            if key in parameters:
                del parameters[key]
                missing[key] = "incomplete_dynamic_model"
    result = dict(mode="dynamic" if dynamic else "static", missing=missing,
                  parameters=parameters)
    return result


def export_phase_field(path, records, required, *, kinetics=()):
    """Atomically export the same coefficients as the inline analysis."""
    result = phase_field_parameters(records, required, kinetics=kinetics)
    atomic_write(Path(path), result)
    return result
