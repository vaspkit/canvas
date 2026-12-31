"""Trajectory Markov state model."""
from canvas.io.schema import ParamSpec

TASK_NAME = "markov"
TASK_DESCRIPTION = "Trajectory Markov state model"
TASK_ALIASES = ()
MARKOV_SPECS = [
    ParamSpec(key, default, kind, section="MARKOV", description=help_text,
              is_path=key == "output_prefix")
    for key, default, kind, help_text in [
        ("msm_paths", [], list, "Independent paths of zero-based state indices."),
        ("msm_holdout", [], list, "Held-out state paths for lag validation."),
        ("msm_lags", [], list, "Increasing lag times in saved frames."),
        ("msm_dt_ps", None, float, "Physical interval between frames in ps."),
        ("msm_min_origins", None, int, "Minimum origins per state for a lag estimate."),
        ("output_prefix", "canvas", str, "Output stem for the JSON report."),
    ]
]


def resolve_markov_params(params=None):
    """Validate input tables without running a simulation."""
    from .engine import validate

    p = {s.name: (params or {}).get(s.name, s.default) for s in MARKOV_SPECS}
    validate(p)
    return p
