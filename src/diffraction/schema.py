"""Inputs for diffraction."""

from pathlib import Path

from canvas.io.schema import ParamSpec

TASK_NAME = "diffraction"
TASK_DESCRIPTION = "Powder X-ray peak positions and kinematic intensities"
TASK_ALIASES = ()
DIFFRACTION_SPECS = [
    ParamSpec("wavelength_a", None, float, section="DIFFRACTION",
              description="Incident X-ray wavelength in angstrom (required)."),
    ParamSpec("two_theta_max", 90.0, float, section="DIFFRACTION",
              description="Upper scattering angle in degrees below 180."),
    ParamSpec("merge_tolerance_deg", 1e-05, float, section="DIFFRACTION",
              description="Maximum peak separation in degrees for grouping."),
    ParamSpec("scattering_file", None, str, section="DIFFRACTION",
              is_path=True,
              description="Optional JSON of real form factors versus sin(theta)/lambda."),
]


def resolve_diffraction_params(params=None):
    """Resolve and validate task controls without starting computation."""
    p = dict(params or {})
    for spec in DIFFRACTION_SPECS:
        p.setdefault(spec.name, spec.default)
    from math import isfinite

    for key in ("wavelength_a", "two_theta_max", "merge_tolerance_deg"):
        value = p[key]
        if type(value) not in (float, int) or not isfinite(value) or value <= 0:
            raise ValueError(f"Supply a positive finite {key}.")
    if p["two_theta_max"] >= 180 or p["merge_tolerance_deg"] >= p["two_theta_max"]:
        raise ValueError("Use merge_tolerance_deg < two_theta_max < 180 degrees.")
    if p["scattering_file"] is not None and not isinstance(p["scattering_file"], (str, Path)):
        raise ValueError("scattering_file must be a JSON path.")
    return p


def generate_template(output_filename="task.in"):
    """Emit an annotated INI deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
