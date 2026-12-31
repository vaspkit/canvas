"""Compare archived response tensors, paths and thermal sequences."""

import numpy as np

_CONDITIONS = {
    "electric": ("component_order", "shear", "reference_phase"),
    "migration": ("source_site", "target_site", "image", "charge"),
    "phase_sequence": ("temperatures_k", "pressure_gpa", "order_parameter"),
}


def compare_physical_records(actual, reference, *, atol, rtol):
    """Compare samples in the same frame. No inferred unit or basis conversion.

    The numerical bound at i is atol + rtol * abs(reference[i]).
    Source hashes identify replay, not algorithmic independence.
    """
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("Tolerances must be finite and nonnegative")
    kind = actual.get("kind")
    if kind not in _CONDITIONS:
        raise ValueError("Unknown property family")
    keys = ("kind", "observable", "geometry", "unit", "dimension", "basis",
            "boundary", *_CONDITIONS[kind])
    mismatch = [k for k in keys if actual.get(k) is None or reference.get(k) is None
                or not np.array_equal(actual[k], reference[k])]
    if mismatch:
        return {"status": "incomparable", "mismatch": mismatch}
    a, b = [np.asarray(item["values"], float) for item in (actual, reference)]
    if (a.shape != b.shape or not a.size or not np.isfinite(a).all()
            or not np.isfinite(b).all()):
        raise ValueError("Provide matching nonempty finite arrays")
    if kind == "phase_sequence" and (
        not a.ndim or len(actual["temperatures_k"]) != len(a)
    ):
        raise ValueError("Temperature axis and phase sequence disagree")
    if kind == "electric" and (
        not a.ndim or len(actual["component_order"]) != a.shape[-1]
    ):
        raise ValueError("Component labels must match tensor columns")
    labels = [item.get("source_sha256") for item in (actual, reference)]
    role = ("unknown" if not all(labels) else "replay" if labels[0] == labels[1]
            else reference.get("reference_type", "distinct_source"))
    delta = np.abs(a - b)
    use = abs(b) > atol
    return dict(status="within_tolerance" if np.all(
        delta <= atol + rtol * abs(b)) else "outside_tolerance",
        unit=actual["unit"], atol=atol, rtol=rtol, evidence=role,
        maximum_absolute=float(delta.max()),
        maximum_relative=float(np.max(delta[use] / abs(b[use]))) if use.any() else None,
        worst_index=[int(i) for i in np.unravel_index(delta.argmax(), delta.shape)])
