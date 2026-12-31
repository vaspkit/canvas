"""Inputs shared by electric response and frozen-mode analysis."""

from math import isfinite

import numpy as np

from canvas.io.schema import ParamSpec

TASK_NAME = "polarization"
TASK_ALIASES = ()
TASK_DESCRIPTION = "Polarization, Born charges, dielectric and Gamma LO-TO response"


def response_specs(section):
    """Keep the fixed-cell conventions identical across both tasks."""
    return [
        ParamSpec(
            "polar_reference",
            "reference.vasp",
            type=str,
            section=section,
            is_path=True,
            description="Same lattice, origin and atom order.",
        ),
        ParamSpec(
            "born_file",
            None,
            type=str,
            section=section,
            is_path=True,
            description="Full BORN file for mechanical potentials only.",
        ),
        ParamSpec(
            "polar_displacement",
            0.001,
            type=float,
            section=section,
            description="Central displacement in angstrom for Gamma IFCs and BECs.",
        ),
    ]


POLARIZATION_SPECS = [
    *response_specs("POLARIZATION"),
    ParamSpec(
        "response_mode",
        "basic",
        type=str,
        section="POLARIZATION",
        choices=["basic", "verify", "lattice", "full"],
        description="Basic polarization, derivative verification, lattice "
        "response or both. Verification needs MACE-Field.",
    ),
    ParamSpec(
        "field_step",
        0.0001,
        type=float,
        section="POLARIZATION",
        description="Central field difference in V/angstrom for verification.",
    ),
    ParamSpec(
        "lo_direction",
        [0.0, 0.0, 1.0],
        type=list,
        section="POLARIZATION",
        description="Nonzero approach to Gamma in reciprocal fractions.",
    ),
    ParamSpec(
        "export_born",
        False,
        type=bool,
        section="POLARIZATION",
        description="Write <output_prefix>_BORN in full phonon format.",
    ),
]


def positive(value, key):
    """Require a positive, finite physical step."""
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be finite and positive")


def resolve_polarization_params(params=None):
    """Validate independent controls before loading any model."""
    p = dict(params or {})
    p.setdefault("polar_reference", "reference.vasp")
    if not p["polar_reference"]:
        raise ValueError("polar_reference is required for a polarization change")
    if p.get("potential_type") == "mace_field" and p.get("born_file"):
        raise ValueError("Omit born_file for a direct MACE-Field calculation")
    mode = p.setdefault("response_mode", "basic")
    if mode not in ("basic", "verify", "lattice", "full"):
        raise ValueError("Unknown response_mode")
    if mode in ("verify", "full") and p.get("born_file"):
        raise ValueError("Finite-field checks require mace_field without born_file")
    positive(p.setdefault("polar_displacement", 0.001), "polar_displacement")
    positive(p.setdefault("field_step", 0.0001), "field_step")
    direction = p.setdefault("lo_direction", [0.0, 0.0, 1.0])
    if isinstance(direction, (list, tuple)) and any(
        isinstance(x, bool) for x in direction
    ):
        raise ValueError("lo_direction cannot contain booleans")
    v = np.asarray(direction)
    if (
        v.shape != (3,)
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
        or np.linalg.norm(v) < 1e-10
    ):
        raise ValueError("lo_direction must be a nonzero reciprocal vector")
    return p


def generate_template(output_filename="task.in"):
    """Emit the canonical input deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
