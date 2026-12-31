"""Settings for polar distortions, field relaxation and switching."""

from math import isfinite

from canvas.io.schema import ParamSpec
from canvas.polarization.schema import (
    positive,
    resolve_polarization_params,
    response_specs,
)

TASK_NAME = "ferroelectricity"
TASK_ALIASES = ()
TASK_DESCRIPTION = (
    "Polar paths, domain walls, field loops, transitions and electrocaloric response"
)


def _polar_option(key, default, kind, help_text, **kw):
    return ParamSpec(
        key, default, type=kind, description=help_text, section="FERROELECTRICITY", **kw
    )


POLAR_SPECS = [
    _polar_option(
        "polar_trajectory",
        None,
        str,
        "ExtXYZ trajectory for offline P-T or local analysis. Time in fs.",
        is_path=True,
    ),
    _polar_option(
        "polar_reinfer",
        False,
        bool,
        "Recompute offline dipoles with MACE-Field instead of reading dipole_e_a.",
    ),
    _polar_option(
        "polar_supercell",
        [1, 1, 1],
        list,
        "Three positive repeats of the initial MD or five-site local reference cell.",
    ),
    _polar_option(
        "polar_temperatures",
        None,
        list,
        "Ordered target temperatures in K for separate MD starts. Required online.",
    ),
    _polar_option(
        "polar_seeds",
        [42],
        list,
        "Distinct nonnegative base seeds for independent MD replicas.",
    ),
    _polar_option(
        "polar_ensemble",
        "nvt_bussi",
        str,
        "Fixed cell NVT or constant pressure MTK.",
        choices=["nvt_bussi", "npt_mtk"],
    ),
    _polar_option(
        "polar_pressure",
        0.0,
        float,
        "Compression-positive hydrostatic target in GPa for npt_mtk.",
    ),
    _polar_option(
        "polar_cell_mode",
        "isotropic",
        str,
        "MTK lattice degrees of freedom.",
        choices=["isotropic", "anisotropic", "flexible"],
    ),
    _polar_option("polar_timestep", 1.0, float, "Integration timestep in fs."),
    _polar_option(
        "polar_steps",
        100,
        int,
        "Total number of steps per run, including equilibration.",
    ),
    _polar_option(
        "polar_interval", 1, int, "Sample every N accepted steps including step zero."
    ),
    _polar_option(
        "polar_equil", 0, int, "Discard records with step below this value in each run."
    ),
    _polar_option(
        "polar_block", 4, int, "Number of equally spaced production samples per block."
    ),
    _polar_option(
        "reversible_branch",
        False,
        bool,
        "Confirm a reversible single phase for local linear pyroelectric fits.",
    ),
    _polar_option(
        "polar_axis",
        [0.0, 0.0, 1.0],
        list,
        "Laboratory and initial co-rotating Cartesian projection axis.",
    ),
    _polar_option(
        "b_site", "Ti", str, "B-site element in an ideal five-atom ABO3 reference."
    ),
    _polar_option(
        "local_model_born",
        False,
        bool,
        "Evaluate reference Born charges and nonlinear residual with MACE-Field.",
    ),
    _polar_option(
        "domain_axes",
        None,
        list,
        "Flat Cartesian triples in the reference frame. Default is both signs of polar_axis.",
    ),
    _polar_option(
        "domain_angle",
        30.0,
        float,
        "Maximum angular deviation from a domain axis in degrees.",
    ),
    _polar_option(
        "domain_threshold",
        0.01,
        float,
        "Minimum resolved amplitude in C/m2 with charges or angstrom without.",
    ),
    _polar_option(
        "wall_axis",
        0,
        int,
        "Profile normal to planes of constant fractional axis 0, 1 or 2.",
    ),
]

GRID_SPECS = [
    _polar_option(
        "polar_grid_file",
        None,
        str,
        "Replay a matching CANVAS field grid without a model.",
        is_path=True,
    ),
    _polar_option(
        "phase_threshold",
        0.05,
        float,
        "Minimum polar order parameter in C/m2 for candidate classification.",
    ),
    _polar_option(
        "equilibrium_confirmed",
        False,
        bool,
        "Only enable for independently equilibrated sampling at all points.",
    ),
    _polar_option(
        "ec_start_k",
        None,
        float,
        "Sampled starting temperature for adiabatic integration. Default is the middle temperature.",
    ),
    _polar_option(
        "ec_ramp_steps",
        None,
        list,
        "Optional fixed-cell NVE linear ramp lengths in steps. Each includes a matched constant-field control.",
    ),
    _polar_option(
        "ec_hold_steps", 20, int, "NVE hold steps before and after each ramp."
    ),
    _polar_option(
        "ec_bootstrap",
        100,
        int,
        "Block bootstrap draws for conditional uncertainty. Zero disables.",
    ),
]

WALL_SPECS = [
    _polar_option(
        "wall_angle",
        180,
        int,
        "Nominal twin angle in degrees. Neutral 180 or 90.",
        choices=[180, 90],
    ),
    _polar_option(
        "wall_periods",
        [4],
        list,
        "Parent layers per domain. One or more distinct integers >= 3, one size for migration.",
    ),
    _polar_option(
        "wall_repeat",
        [1, 1],
        list,
        "Two positive in-plane repeats along the transverse and polar-plane translations.",
    ),
    _polar_option(
        "wall_center",
        "between",
        str,
        "Place the initial wall between B layers or through a B layer.",
        choices=["between", "site"],
    ),
    _polar_option(
        "wall_relax",
        True,
        bool,
        "Relax wall coordinates at fixed cell. False builds only after bulk relaxation.",
    ),
    _polar_option(
        "wall_pin",
        False,
        bool,
        "Fix core planes as selected by wall_anchor. Only a 90 degree pair "
        "can migrate without pins.",
    ),
    _polar_option(
        "wall_anchor",
        "both",
        str,
        "With wall_pin, fix both domain cores or only the stationary core "
        "of a 90 degree pair to allow relative tangential slip.",
        choices=["both", "stationary"],
    ),
    _polar_option(
        "wall_motion",
        "single",
        str,
        "Advance one wall or both by one layer. A 90 degree twin requires pair.",
        choices=["single", "pair"],
    ),
    _polar_option(
        "wall_stability",
        "auto",
        str,
        "Fixed-cell Gamma phonons. Auto screens both relaxed parents and "
        "both endpoints before migration. Gamma also screens the parents "
        "in domain_wall. Skip disables screening.",
        choices=["auto", "gamma", "skip"],
    ),
    _polar_option(
        "wall_start",
        None,
        str,
        "Relaxed starting wall in generated atom order. Requires wall_final.",
        is_path=True,
    ),
    _polar_option(
        "wall_final",
        None,
        str,
        "Relaxed target with the same cell, mask and site order as wall_start.",
        is_path=True,
    ),
    _polar_option(
        "wall_curvature",
        False,
        bool,
        "Compute mobile endpoint and climbing-image Gamma Hessians. Expensive.",
    ),
]


def resolve_wall(p):
    """Require a three-dimensional zero-field coherent twin calculation."""
    for spec in WALL_SPECS + POLAR_SPECS:
        p.setdefault(spec.name, spec.default)
    if p.get("potential_type") not in (None, "mace_field") or p.get("born_file"):
        raise ValueError("Use mace_field without a separate BORN file for walls")
    if (p.get("electric_field") is not None and any(p["electric_field"])) or any(
        p.get(k) is not None
        for k in (
            "field_values",
            "field_max",
            "switch_start",
            "polar_grid_file",
            "polar_trajectory",
            "slide_surface",
        )
    ):
        raise ValueError("Use zero field and a polar five-atom structure for walls")
    if (
        p.get("pbc_dimension", 3) != 3
        or p.get("field_relax", "positions") != "positions"
    ):
        raise ValueError("Walls require fixed 3D lattice vectors")
    if not p.setdefault("polar_reference", "reference.vasp"):
        raise ValueError("Provide a nonpolar polar_reference")
    if type(p["wall_axis"]) is not int or p["wall_axis"] not in (0, 1):
        raise ValueError(
            "wall_axis must be 0 or 1. A c-normal reversal wall is charged"
        )
    if p["wall_angle"] not in (90, 180) or p["wall_center"] not in ("site", "between"):
        raise ValueError(
            "Use a 90 or 180 degree wall centered on a site or between sites"
        )
    for key in ("wall_relax", "wall_pin", "wall_curvature"):
        if type(p[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key, minimum in (("wall_periods", 3), ("wall_repeat", 1)):
        row = p[key]
        if (
            not isinstance(row, (list, tuple))
            or not row
            or any(type(x) is not int or x < minimum for x in row)
        ):
            raise ValueError(f"{key} needs integers >= {minimum}")
    if len(p["wall_repeat"]) != 2 or len(set(p["wall_periods"])) != len(
        p["wall_periods"]
    ):
        raise ValueError("Supply two wall_repeat factors and distinct wall_periods")
    for key, default in (("switch_steps", 250), ("switch_images", 5)):
        if type(p.setdefault(key, default)) is not int or p[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key, default in (
        ("switch_force_tol", 0.001),
        ("polar_displacement", 0.001),
        ("domain_threshold", 0.01),
    ):
        positive(p.setdefault(key, default), key)
    if p["wall_motion"] not in ("single", "pair"):
        raise ValueError("wall_motion must be single or pair")
    if p["wall_anchor"] not in ("both", "stationary"):
        raise ValueError("wall_anchor must be both or stationary")
    if p["wall_anchor"] == "stationary":
        if not p["wall_pin"] or p["wall_angle"] != 90 or p["wall_motion"] != "pair":
            raise ValueError(
                "wall_anchor=stationary needs wall_pin=true, wall_angle=90 "
                "and wall_motion=pair"
            )
        if p["wall_center"] == "site" and 3 in p["wall_periods"]:
            raise ValueError(
                "wall_anchor=stationary would pin the migrated site wall. "
                "Use at least four layers per domain or wall_center=between"
            )
    if p["wall_stability"] not in ("auto", "gamma", "skip"):
        raise ValueError("wall_stability must be auto, gamma or skip")
    if p["fe_mode"] == "wall_migration":
        if len(p["wall_periods"]) != 1 or not p["wall_relax"]:
            raise ValueError("Migration needs one wall_periods value and wall_relax=true")
        if not p["wall_pin"] and p["wall_angle"] != 90:
            raise ValueError("Reversal wall migration requires wall_pin=true")
        if not p["wall_pin"] and p["wall_curvature"]:
            raise ValueError("The fixed-plane wall_curvature test needs wall_pin=true")
        if p["wall_angle"] == 90 and p["wall_motion"] != "pair":
            raise ValueError("A fixed-cell 90 degree twin requires wall_motion=pair")
    elif p["wall_curvature"]:
        raise ValueError("wall_curvature requires wall_migration")
    return p


FERROELECTRICITY_SPECS = [
    *WALL_SPECS,
    *GRID_SPECS,
    *POLAR_SPECS,
    ParamSpec(
        "fe_mode",
        "scan",
        type=str,
        section="FERROELECTRICITY",
        choices=[
            "scan",
            "soft_mode",
            "landau",
            "switching",
            "field_scan",
            "sliding",
            "hysteresis",
            "temperature_scan",
            "local_polarization",
            "phase_transition",
            "electrocaloric",
            "domain_wall",
            "wall_migration",
        ],
        description="Select a polar path, domain wall, migration, thermal or local analysis.",
    ),
    ParamSpec(
        "field_values",
        None,
        type=list,
        section="FERROELECTRICITY",
        description="Ordered signed fields (V/angstrom). Omit to use electric_field once.",
    ),
    ParamSpec(
        "field_direction",
        [0.0, 0.0, 1.0],
        type=list,
        section="FERROELECTRICITY",
        description="Cartesian direction normalized before multiplying field_values.",
    ),
    ParamSpec(
        "field_relax",
        "positions",
        type=str,
        section="FERROELECTRICITY",
        choices=["positions", "both"],
        description="For field_scan, relax ions or ions and periodic lattice axes.",
    ),
    ParamSpec(
        "field_cell_tol",
        None,
        type=float,
        section="FERROELECTRICITY",
        description="Cell tolerance in GPa (3D, 0.01), N/m (2D, 0.01) or nN (1D, 0.001).",
    ),
    ParamSpec(
        "field_max",
        None,
        type=float,
        section="FERROELECTRICITY",
        description="Positive peak field (V/Å) for symmetric loops without field_values.",
    ),
    ParamSpec(
        "half_steps",
        10,
        type=int,
        section="FERROELECTRICITY",
        description="Even number of intervals per generated half-cycle.",
    ),
    ParamSpec(
        "field_cycles",
        1,
        type=int,
        section="FERROELECTRICITY",
        description="Number of measured cycles in a generated P-E protocol.",
    ),
    ParamSpec(
        "warmup_cycles",
        0,
        type=int,
        section="FERROELECTRICITY",
        description="Generated conditioning cycles excluded from measurement.",
    ),
    ParamSpec(
        "field_refinements",
        2,
        type=int,
        section="FERROELECTRICITY",
        description="Maximum bisections per original interval near reversal.",
    ),
    ParamSpec(
        "jump_threshold",
        0.25,
        type=float,
        section="FERROELECTRICITY",
        description="Jump as fraction of observed peak absolute polarization.",
    ),
    ParamSpec(
        "closure_tol",
        0.01,
        type=float,
        section="FERROELECTRICITY",
        description="Maximum fractional closure mismatch in P, lattice and sites.",
    ),
    ParamSpec(
        "plateau_tol",
        0.02,
        type=float,
        section="FERROELECTRICITY",
        description="Allowed relative end-window drift for a plateau candidate.",
    ),
    ParamSpec(
        "slide_surface",
        None,
        type=str,
        section="FERROELECTRICITY",
        is_path=True,
        description="Rigid zero-field GSFE polarization JSON for sliding CI-NEB.",
    ),
    ParamSpec(
        "soft_index",
        0,
        type=int,
        section="FERROELECTRICITY",
        description="One-based sorted Gamma mode. Zero selects the lowest "
        "unstable polar branch of polar_reference.",
    ),
    ParamSpec(
        "soft_amplitude",
        0.08,
        type=float,
        section="FERROELECTRICITY",
        description="Maximum atomic displacement in angstrom at unit amplitude.",
    ),
    ParamSpec(
        "switch_images",
        5,
        type=int,
        section="FERROELECTRICITY",
        description="Number of interior images on the fixed-cell CI-NEB path.",
    ),
    ParamSpec(
        "switch_force_tol",
        0.001,
        type=float,
        section="FERROELECTRICITY",
        description="Ion, endpoint and band force tolerance in eV/angstrom.",
    ),
    ParamSpec(
        "switch_steps",
        250,
        type=int,
        section="FERROELECTRICITY",
        description="Iteration limit per relaxation or band.",
    ),
    ParamSpec(
        "switch_start",
        None,
        type=str,
        section="FERROELECTRICITY",
        is_path=True,
        description="Optional initial endpoint. Default reverses the input "
        "distortion about polar_reference.",
    ),
    *response_specs("FERROELECTRICITY"),
    ParamSpec(
        "path_points",
        31,
        type=int,
        section="FERROELECTRICITY",
        description="Odd number of samples including zero, at least three.",
    ),
    ParamSpec(
        "path_extent",
        1.5,
        type=float,
        section="FERROELECTRICITY",
        description="Scan from -extent to +extent. Input is at +1.",
    ),
]


def resolve_ferroelectricity_params(params=None):
    """Require an explicit center sample and a finite positive extent."""
    p = dict(params or {})
    endpoints = (p.get("wall_start"), p.get("wall_final"))
    if any(value is not None for value in endpoints):
        if p.get("fe_mode") != "wall_migration" or not all(endpoints):
            raise ValueError(
                "Supply wall_start and wall_final together for wall_migration"
            )
    if p.get("fe_mode") in ("domain_wall", "wall_migration"):
        return resolve_wall(p)
    if p.get("fe_mode") in ("phase_transition", "electrocaloric"):
        from .field_grid import resolve_grid

        return resolve_grid(p, POLAR_SPECS + GRID_SPECS)
    if p.get("polar_grid_file"):
        raise ValueError("polar_grid_file requires phase_transition or electrocaloric")
    if p.get("fe_mode") in ("temperature_scan", "local_polarization"):
        from .sampling import resolve_sampling

        return resolve_sampling(p, POLAR_SPECS)
    if p.get("fe_mode") == "hysteresis":
        from .hysteresis import protocol

        protocol(p)
    elif p.get("field_max") is not None:
        raise ValueError("field_max requires fe_mode=hysteresis")
    if p.get("fe_mode") in ("field_scan", "sliding", "hysteresis"):
        if p.get("potential_type") not in (None, "mace_field") or p.get("born_file"):
            raise ValueError(
                "Field and sliding modes require mace_field without born_file"
            )
        p.pop("polar_reference", None)
        positive(p.setdefault("polar_displacement", 0.001), "polar_displacement")
        if p.setdefault("field_relax", "positions") not in ("positions", "both"):
            raise ValueError("Use field_relax=positions or both")
        if p.get("field_cell_tol") is not None:
            positive(p["field_cell_tol"], "field_cell_tol")
            if p["field_relax"] != "both":
                raise ValueError("field_cell_tol requires field_relax=both")
        if p["fe_mode"] == "sliding":
            if not p.get("slide_surface") or p["field_relax"] != "positions":
                raise ValueError("Sliding requires slide_surface and a fixed cell")
        elif p.get("slide_surface"):
            raise ValueError("slide_surface requires fe_mode=sliding")
        fields = p.get("field_values")
        if fields is not None:
            if (
                not isinstance(fields, (list, tuple))
                or not fields
                or any(type(v) not in (int, float) or not isfinite(v) for v in fields)
            ):
                raise ValueError("field_values needs a nonempty list of finite fields")
            if any(p.get("electric_field") or ()):
                raise ValueError("Use field_values or electric_field, not both")
        direction = p.setdefault("field_direction", [0.0, 0.0, 1.0])
        if (
            not isinstance(direction, (list, tuple))
            or len(direction) != 3
            or any(type(v) not in (int, float) or not isfinite(v) for v in direction)
            or not any(direction)
        ):
            raise ValueError("field_direction must be a nonzero Cartesian vector")
    else:
        p = resolve_polarization_params(p)
    n = p.setdefault("path_points", 31)
    extent = p.setdefault("path_extent", 1.5)
    if type(n) is not int or n < 3 or n % 2 == 0:
        raise ValueError("path_points must be an odd integer >= 3")
    if type(extent) not in (int, float) or not isfinite(extent) or extent <= 0:
        raise ValueError("path_extent must be finite and positive")
    mode = p.setdefault("fe_mode", "scan")
    if mode not in (
        "scan",
        "landau",
        "soft_mode",
        "switching",
        "field_scan",
        "sliding",
        "hysteresis",
    ):
        raise ValueError("Unknown fe_mode")
    positive(p.setdefault("soft_amplitude", 0.08), "soft_amplitude")
    positive(p.setdefault("switch_force_tol", 0.001), "switch_force_tol")
    for key, default, minimum in (
        ("soft_index", 0, 0),
        ("switch_images", 5, 1),
        ("switch_steps", 250, 1),
    ):
        value = p.setdefault(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if mode == "landau" and n < 9:
        raise ValueError("Use at least 9 samples for a sixth-order fit")
    if p.get("switch_start") and mode != "switching":
        raise ValueError("switch_start requires fe_mode=switching")
    if (
        mode in ("landau", "soft_mode")
        and not p.get("born_file")
        and (p.get("potential_type") not in (None, "mace_field"))
    ):
        raise ValueError(f"{mode} requires mace_field or born_file")

    return p


def generate_template(output_filename="task.in"):
    """Emit the canonical input deck."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
