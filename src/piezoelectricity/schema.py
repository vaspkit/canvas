"""Parameters shared by all zero-field piezoelectricity interfaces."""

from math import isfinite

from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import ParamSpec
from canvas.polarization.schema import positive

TASK_NAME = "piezoelectricity"
TASK_ALIASES = ()
TASK_DESCRIPTION = "Proper piezoelectric, elastic and electromechanical tensors"
_SETTINGS = [
    ("auto_relax", True, "Relax ions and periodic lattice at zero field."),
    ("strain_amplitude", 0.005, "Maximum absolute engineering strain."),
    ("strain_points", 5, "3 for one central pair or 5 for two nested pairs."),
    ("calculate_clamped", True, "Sample fixed fractional coordinates."),
    ("calculate_relaxed", True, "Minimize ionic energy at fixed strain."),
    ("calculate_elastic", True, "Differentiate stress and solve for compliance and d."),
    ("calculate_born", True, "Reconstruct internal response from Born charges."),
    ("symmetry_reduce", False, "Sample independent strain orbits of the point group."),
    ("symmetry_prec", 1e-5, "Position tolerance in angstrom for symmetry operations."),
    (
        "proper_piezo",
        True,
        "Select proper e for display. Derived tensors always use proper e.",
    ),
    ("force_tol", 1e-5, "Maximum ionic force (eV/angstrom)."),
    ("stress_tol", 1e-3, "Reference and converse residual stress (GPa or N/m)."),
    ("relax_steps", 250, "Maximum iterations for each independent relaxation."),
    ("verify_response", True, "Check half-step drift and internal-charge consistency."),
    ("calculate_converse", False, "Relax at opposite reduced fields at zero stress."),
    ("field_step", 0.0005, "Magnitude of the reference electric field (V/angstrom)."),
    ("calculate_dielectric", False, "Compute bulk harmonic permittivity, g, h and k."),
    ("polar_displacement", 0.005, "Gamma force difference amplitude (angstrom)."),
    ("angular_step", 5, "Direction grid spacing in degrees, an integer divisor of 90."),
    (
        "measurement_axis",
        None,
        "Fixed Cartesian electrical axis. Omit for longitudinal d.",
    ),
    ("load_axis", None, "Additional uniaxial stress direction in Cartesian axes."),
]
PIEZOELECTRICITY_SPECS = [
    derivative_spec(TASK_NAME),
] + [
    ParamSpec(
        name,
        default,
        type=list if default is None else type(default),
        section=TASK_NAME.upper(),
        description=description,
    )
    for name, default, description in _SETTINGS
]


def resolve_piezoelectricity_params(params=None):
    """Validate both programmatic and parsed input before starting a sweep."""
    p = dict(params or {})
    for key, default, _ in _SETTINGS:
        val = p.setdefault(key, default)
        if isinstance(default, float):
            positive(val, key)
        elif default is None:
            if val is not None and (
                not isinstance(val, (list, tuple))
                or len(val) != 3
                or not all(type(x) in (float, int) and isfinite(x) for x in val)
                or not any(val)
            ):
                raise ValueError(f"{key} requires a nonzero finite Cartesian vector")
        elif type(val) is not type(default) or (type(val) is int and val < 1):
            raise ValueError(f"Invalid {key}: {val}")
    if p["strain_points"] not in (3, 5) or p["strain_amplitude"] >= 1:
        raise ValueError("Use 3 or 5 strain_points and 0 < strain_amplitude < 1")
    if 90 % p["angular_step"]:
        raise ValueError("angular_step must divide 90 degrees")
    if not (p["calculate_clamped"] or p["calculate_relaxed"]):
        raise ValueError("Select clamped or relaxed response")
    for key in ("calculate_dielectric", "calculate_converse"):
        if p[key] and not (p["calculate_relaxed"] and p["calculate_elastic"]):
            raise ValueError(f"{key} needs relaxed-ion elastic response")
    if p.get("potential_type") not in (None, "mace_field"):
        raise ValueError("piezoelectricity requires mace_field")
    if any(p.get("electric_field") or []):
        raise ValueError("Piezoelectric reference must be at zero field")
    p["derivative_method"] = requested_method(p)
    return p


def generate_template(output_filename="task.in"):
    """Write a canonical, annotated task deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)


def plot_names(p):
    """Declare all plots that could be published, even before stability checks."""
    names = ["polarization", "stress"]
    modes = [s for s in ("clamped", "relaxed") if p.get("calculate_" + s, True)]
    if len(modes) == 2:
        modes.append("ion")
    names.extend(
        f"e_{mode}_{kind}" for mode in modes for kind in ("proper", "improper")
    )
    if p.get("calculate_born", True) and "relaxed" in modes:
        names.append("e_born")
    if p.get("calculate_elastic", True):
        names.extend(("stiffness", "compliance", "d_pc_n", "direction"))
        if p.get("pbc_dimension", 3) == 3:
            names.append("sections")
    if p.get("calculate_dielectric"):
        names.extend(("g_v_m_n", "h_v_m", "k"))
    if p.get("calculate_converse"):
        names.append("converse_pm_v")
    return names
