"""Inputs for acoustics."""

from pathlib import Path

from canvas.io.schema import ParamSpec

TASK_NAME = "acoustics"
TASK_DESCRIPTION = "Bulk and half-space acoustic waves"
TASK_ALIASES = ()
ACOUSTICS_SPECS = [
    ParamSpec("acoustic_file", None, str, section="ACOUSTICS",
              is_path=True,
              description="Bulk and half-space acoustic waves JSON input file."),
]


def resolve_acoustics_params(params=None):
    """Resolve and validate task controls without starting computation."""
    p = dict(params or {})
    for spec in ACOUSTICS_SPECS:
        p.setdefault(spec.name, spec.default)
    if not p["acoustic_file"] or not isinstance(p["acoustic_file"], (str, Path)):
        raise ValueError("Supply acoustic_file.")
    return p


def generate_template(output_filename="task.in"):
    """Emit an annotated INI deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
