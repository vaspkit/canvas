"""Inputs for vibronic."""

from pathlib import Path

from canvas.io.schema import ParamSpec

TASK_NAME = "vibronic"
TASK_DESCRIPTION = "Displaced harmonic emission"
TASK_ALIASES = ()
VIBRONIC_SPECS = [
    ParamSpec("vibronic_file", None, str, section="VIBRONIC",
              is_path=True,
              description="Displaced harmonic emission JSON input file."),
]


def resolve_vibronic_params(params=None):
    """Resolve and validate task controls without starting computation."""
    p = dict(params or {})
    for spec in VIBRONIC_SPECS:
        p.setdefault(spec.name, spec.default)
    if not p["vibronic_file"] or not isinstance(p["vibronic_file"], (str, Path)):
        raise ValueError("Supply vibronic_file.")
    return p


def generate_template(output_filename="task.in"):
    """Emit an annotated INI deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
