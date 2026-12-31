"""Small declarative scalar predicates; no evaluation of Python expressions."""

import operator
import re

import numpy as np

OPERATORS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}
FIELD = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)*$")


def validate_condition(condition):
    """Validate shape and literal types before importing a calculation engine."""
    if not isinstance(condition, dict) or set(condition) - {
        "ref",
        "field",
        "op",
        "value",
    }:
        raise ValueError("when requires ref, op, value and optional field")
    if not {"ref", "op", "value"} <= set(condition) or condition["op"] not in OPERATORS:
        raise ValueError("Unknown or incomplete when predicate")
    value = condition["value"]
    if type(value) not in (bool, int, float, str):
        raise ValueError("Predicate comparison value must be a scalar")
    if type(value) is float and not np.isfinite(value):
        raise ValueError("Predicate comparison value must be finite")
    if type(value) in (bool, str) and condition["op"] not in ("eq", "ne"):
        raise ValueError("Boolean and string predicates support eq/ne only")
    if "field" in condition and not FIELD.fullmatch(condition["field"]):
        raise ValueError("Predicate field must be a dotted dictionary key path")


def evaluate_condition(condition, value):
    """Compare finite scalars with strict type families and return evidence."""
    validate_condition(condition)
    for field in condition.get("field", "").split("."):
        if not field:
            continue
        if not isinstance(value, dict) or field not in value:
            if condition.get("field", "").startswith("scientific_quality."):
                return False, "NOT_CHECKED"
            raise ValueError(f"Condition field is missing: {field}")
        value = value[field]
    if isinstance(value, np.generic):
        value = value.item()
    target = condition["value"]

    def family(item):
        return "number" if type(item) in (int, float) else type(item).__name__

    if type(value) not in (bool, int, float, str) or family(value) != family(target):
        raise TypeError("Predicate operands have incompatible scalar types")
    if type(value) is float and not np.isfinite(value):
        raise ValueError("Cannot branch on a nonfinite scientific value")
    return bool(OPERATORS[condition["op"]](value, target)), value
