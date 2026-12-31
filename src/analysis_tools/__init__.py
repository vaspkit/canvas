"""Pure, explicitly registered analyses shared by all CANVAS request clients."""

from dataclasses import asdict, is_dataclass
from inspect import signature
import math

import numpy as np


def tools():
    """Resolve only shipped functions. Requests never specify import paths."""
    from canvas.active_learning.result import compare_selections
    from canvas.active_learning.training import review_updates
    from canvas.convergence.joint import assess_joint_scan
    from canvas.crystor.budget import compare_design
    from canvas.potentials.dft.provenance import compare_settings
    from canvas.md.heat_spectrum import heat_spectrum, modal_heat
    from canvas.validation.model_statistics import holdout_risk, property_spread
    from canvas.validation.records import compare_physical_records
    from canvas.workflow.phase_field import phase_field_parameters
    from .campaign import TOOLS as campaign
    from .coupled import TOOLS as coupled
    from .dynamics import TOOLS as dynamics
    from .fit import TOOLS as fit
    from .geometry import TOOLS as geometry
    from .kinetics import TOOLS as kinetics
    from .materials import TOOLS as materials
    from .response import TOOLS as response
    from .review import TOOLS as review
    from .walls import TOOLS as walls

    table = {
        "heat_spectrum": heat_spectrum,
        "modal_heat": modal_heat,
        "holdout_risk": holdout_risk,
        "property_spread": property_spread,
        "compare_design": compare_design,
        "compare_settings": compare_settings,
        "compare_selections": compare_selections,
        "review_updates": review_updates,
        "compare_physical_records": compare_physical_records,
        "assess_joint_scan": assess_joint_scan,
        "phase_field_parameters": phase_field_parameters,
    }
    for group in (kinetics, materials, response, review, fit, geometry, walls,
                  coupled, dynamics, campaign):
        if table.keys() & group.keys():
            raise ValueError("Duplicate registered analysis name")
        table.update(group)
    return table


def template():
    """A nonzero, identical forward barrier for comparing two records."""
    row = dict(geometry="demo", unit="eV", basis="abc", dimension=3,
               boundary="zero stress", kind="migration", values=[0.5],
               observable="barrier", source_site=1, target_site=2,
               image=[1, 0, 0], charge=1)
    return dict(analysis_version=1, tool="compare_physical_records",
                payload=dict(actual=row, reference=row.copy(), atol=1e-8, rtol=0))


def _encode(value):
    """Encode complex fields without dropping phase or flattening axes."""
    if is_dataclass(value):
        return _encode(asdict(value))
    if isinstance(value, dict):
        return {str(key): _encode(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]
    if np.iscomplexobj(value):
        return {"real": _encode(value.real), "imag": _encode(value.imag)}
    if isinstance(value, (np.ndarray, np.generic)):
        return _encode(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite result cannot be written as JSON")
    return value


def analyze(tool, payload, *, check=False):
    """Bind an in-memory payload before invoking the selected numerical API."""
    if not isinstance(tool, str) or not isinstance(payload, dict):
        raise ValueError("Supply a registered tool name and a payload object")
    func = tools().get(tool)
    if func is None:
        raise ValueError(f"Unregistered analysis {tool!r}")
    try:
        bound = signature(func).bind(**payload)
    except TypeError as exc:
        raise ValueError(f"Invalid parameters for {tool}: {exc}") from exc
    if check:
        import json

        # Only drop an explicit value if its JSON type and value match
        # the actual callable default. A required null is still significant.
        compact = dict(payload)
        for key, param in bound.signature.parameters.items():
            if key in payload and param.default is not param.empty:
                if json.dumps(payload[key], sort_keys=True) == json.dumps(
                    param.default, sort_keys=True
                ):
                    compact.pop(key)
        bound.apply_defaults()
        return {
            "tool": tool,
            "parameters": list(bound.arguments),
            "settings": {
                "effective": _encode(bound.arguments),
                "minimal_request": dict(
                    analysis_version=1, tool=tool, payload=compact,
                ),
            },
        }
    return {"tool": tool, "result": _encode(func(**payload))}
