"""Shared parameters for fixed-cell saddle searches."""

import math

from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import ParamSpec

TASK_NAME = "dimer"
TASK_DESCRIPTION = "Minimum-mode saddle search with a rotating force pair"
TASK_ALIASES = ()
DIMER_SPECS = [
    derivative_spec(TASK_NAME),
] + [
    ParamSpec(key, value, type(value), section="DIMER",
              is_path=key in ("checkpoint_file", "output_prefix"),
              description=help_text)
    for key, value, help_text in [
        ("dimer_separation", .001, "Half-distance of replicas in Å."),
        ("direction", [], "Initial Cartesian direction, flattened 3N components."),
        ("select_atoms", "all", "Mobile centers, one-based indices or species."),
        ("radius", 0., "Additional mobile shell in Å."),
        ("random_seed", 42, "Seed for random starts."),
        ("starts", 1, "Independent search count."),
        ("force_tol", .001, "Maximum force in eV/Å."),
        ("rotation_tol", .0001, "Torque residual in eV/Å²."),
        ("max_iters", 500, "Maximum translation iterations."),
        ("max_step", .05, "Maximum translation in Å."),
        ("downhill_check", False, "Relax both sides after convergence."),
        ("downhill_step", .05, "Displacement along unstable direction in Å."),
        ("auto_plot", False, "Save a separate diagnostics figure."),
        ("output_prefix", "canvas", "Prefix for report and stationary structures."),
        ("checkpoint_file", "checkpoint.json", "Restart path."),
        ("resume_calc", False, "Restore a matching search."),
    ]
]


def resolve_dimer_params(params=None):
    """Validate shared controls before any force calls."""
    params = params or {}
    p = {s.name: s.cast(params.get(s.name, s.default)) for s in DIMER_SPECS}
    for key in ("dimer_separation", "force_tol", "rotation_tol", "max_step",
                "max_iters", "starts", "downhill_step", "random_seed", "radius"):
        if not math.isfinite(p[key]) or p[key] < 0 or (
                not p[key] and key not in ("random_seed", "radius")):
            raise ValueError(f"Invalid {key}")
    p["derivative_method"] = requested_method(p)
    return p
