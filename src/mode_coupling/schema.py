"""Inputs for mode_coupling."""

from pathlib import Path

from canvas.io.schema import ParamSpec

TASK_NAME = "mode_coupling"
TASK_DESCRIPTION = "Frozen two-mode energy surfaces in a common cell"
TASK_ALIASES = ()
MODE_COUPLING_SPECS = [
    ParamSpec("modes_file", None, str, section="MODE_COUPLING",
              is_path=True,
              description="Required JSON of two real mass-weighted modes."),
    ParamSpec("mode_amplitudes", [-0.4, -0.2, 0.0, 0.2, 0.4], list, section="MODE_COUPLING",
              description="Signed grid in sqrt(amu) angstrom."),
    ParamSpec("distorted_structure", None, str, section="MODE_COUPLING",
              is_path=True,
              description="Optional mapped distorted structure."),
]


def resolve_mode_coupling_params(params=None):
    """Resolve and validate task controls without starting computation."""
    p = dict(params or {})
    for spec in MODE_COUPLING_SPECS:
        p.setdefault(spec.name, spec.default)
    import numpy as np

    if not p["modes_file"] or not isinstance(p["modes_file"], (str, Path)):
        raise ValueError("Supply modes_file.")
    x = np.asarray(p["mode_amplitudes"], float)
    if (x.ndim != 1 or len(x) < 5 or not np.isfinite(x).all() or 0 not in x
            or np.any(np.diff(x) <= 0) or not np.allclose(x, -x[::-1], atol=1e-12, rtol=0)):
        raise ValueError("Use an increasing symmetric grid with zero and two positive amplitudes.")
    return p


def generate_template(output_filename="task.in"):
    """Emit an annotated INI deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
