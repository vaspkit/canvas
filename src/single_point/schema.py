"""Single-point calculations use the shared system and potential schema."""

from canvas.io.schema import ParamSpec

TASK_NAME = 'single_point'
TASK_ALIASES = ('sp', 'energy', 'forces')
TASK_DESCRIPTION = 'Single-point potential energy, forces and Cartesian stress'
SINGLE_POINT_SPECS = [
    ParamSpec("all_frames", False, bool, section="SINGLE_POINT",
              description="Evaluate independent ExtXYZ frames with restart records."),
]


def resolve_single_point_params(params=None):
    """Keep ordinary one-frame requests unchanged."""
    result = dict(params or {})
    if type(result.get("all_frames", False)) is not bool:
        raise ValueError("all_frames must be boolean")
    return result


def generate_template(output_filename='task.in'):
    """Write a shared calculation parameter template."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
