"""Route optional domain evidence without running a task or reading its files."""

from importlib import import_module

import numpy as np

DOMAINS = {
    "eos": "eos",
    "soec": "soec",
    "toec": "soec",
    "neb": "neb",
    "dimer": "neb",
    "gsfe": "gsfe",
    "crystor": "crystor",
    "unfolding": "unfolding",
    "mc": "mc",
    "train": "train",
    "active_learning.campaign": "train",
}


def evaluate(task, fields, params):
    """Keep malformed supplementary observations visible in historical records."""
    if task not in DOMAINS:
        return {}
    try:
        module = import_module(f"canvas.{DOMAINS[task]}.quality")
    except ImportError as exc:
        return {"domain_evidence": missing(str(exc))}
    try:
        return module.evaluate(task, fields, params or {})
    except (
        AttributeError,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        OverflowError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as exc:
        return {"domain_evidence": dict(status="FAIL", reason=str(exc))}


def missing(reason):
    """Record a required observation absent from the input."""
    return dict(status="NOT_CHECKED", reason=reason)


def finite(values):
    """Return finite, nonempty double precision observations."""
    array = np.asarray(values, float)
    if not array.size or not np.isfinite(array).all():
        raise ValueError("Empty or nonfinite observations.")
    return array


def criterion(valid, **details):
    """Record the result of a specified numerical or logical test."""
    return dict(status="PASS" if valid else "FAIL", **details)


def sensitivity(value, limit=None, **details):
    """Never infer convergence from a difference with no approved limit."""
    value = float(finite(value))
    if limit is None:
        return dict(
            status="NOT_CHECKED",
            reason="No comparison limit supplied.",
            value=value,
            **details,
        )
    limit = float(finite(limit))
    if limit < 0:
        raise ValueError("Negative comparison limit.")
    return criterion(abs(value) <= limit, value=value, limit=limit, **details)
