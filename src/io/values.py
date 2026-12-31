"""Shared scalar and atom-selection parsing with legacy aliases."""

from typing import Any, Optional

import numpy as np


def parse_bool(value: Any, name: str) -> bool:
    """Prevent the common Python bool('False') == True configuration error."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "yes", "on", "1", "t", ".true."):
            return True
        if normalized in ("false", "no", "off", "0", "f", ".false."):
            return False
    raise ValueError(f"Invalid boolean value for '{name}': {value!r}")


def normalize_selector_value(val: Any) -> Optional[str]:
    """
    Normalizes user-supplied AtomSelector arguments (str, list, tuple, or ndarray)
    into a bracket-free string compatible with AtomSelector.resolve_groups()
    and AtomSelector.parse_range().
    """
    if val is None:
        return None
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned or cleaned.lower() in ("none", "null"):
            return None
        return cleaned
    if isinstance(val, (list, tuple, np.ndarray)):
        if len(val) == 0:
            return None
        if isinstance(val[0], (list, tuple, np.ndarray)):
            channels = [
                ", ".join(str(item).strip() for item in sub if str(item).strip())
                for sub in val
            ]
            return " ; ".join(ch for ch in channels if ch) or None
        return ", ".join(str(x).strip() for x in val if str(x).strip()) or None
    return str(val).strip()
