"""Input for explicit periodic single-hop catalogues."""

from canvas.io.schema import ParamSpec

TASK_NAME = "diffusion"
TASK_DESCRIPTION = "Enumerate periodic hops or simulate reversible kinetic networks"
TASK_ALIASES = ()
DIFFUSION_SPECS = [
    ParamSpec(k, v, type(v), section="DIFFUSION",
              is_path=k in ("checkpoint_file", "output_prefix"),
              description=text)
    for k, v, text in [
        ("reduce_paths", False, "Report symmetry orbits without dropping edges."),
        ("symmetry_prec", 1e-5, "Cartesian mapping tolerance in Å."),
        ("site_type", "lattice", "lattice, interstitial, tetrahedral, octahedral or explicit"),
        ("select_atoms", "all", "One-based host site expression."),
        ("sites", [], "Fractional coordinates for explicit sites."),
        ("search_radius", 3., "Hop cutoff in Å."),
        ("hops", [], "Rows [from,to,a,b,c,forward_eV,reverse_eV,prefactor_Hz]."),
        ("occupied", [1], "Distinct one-based starting sites."),
        ("temperature_k", 300., "Positive temperature in K."),
        ("lags_s", [], "Increasing lag times for a transport fit in seconds."),
        ("charge_e", 0., "Single-species charge in e, zero disables conductivity."),
        ("effective_thickness_angstrom", 0.,
         "Positive layer thickness for S/m in 2D. Zero returns sheet S only."),
        ("master_equation", False, "Solve single-tracer periodic diffusivity for explicit hops."),
        ("kmc_steps", 0, "Event count, zero for catalogue only."),
        ("random_seed", 42, "Nonnegative PCG64 seed."),
        ("checkpoint_file", "checkpoint.json", "KMC restart file."),
        ("resume_calc", False, "Restore events and PCG64 state."),
        ("auto_plot", False, "Save a separate diagnostics figure."),
        ("output_prefix", "canvas", "Output path prefix."),
    ]
]


def resolve_diffusion_params(params=None):
    """Resolve the same geometric and kinetic settings on every input route."""
    from math import isfinite

    params = params or {}
    p = {s.name: s.cast(params.get(s.name, s.default)) for s in DIFFUSION_SPECS}
    if p["site_type"] not in ("lattice", "interstitial", "explicit",
                              "tetrahedral", "octahedral"):
        raise ValueError("Unknown site_type")
    for key in ("temperature_k", "search_radius", "symmetry_prec"):
        if not isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"Invalid {key}")
    thickness = p["effective_thickness_angstrom"]
    if not isfinite(thickness) or thickness < 0 or (thickness and not p["charge_e"]):
        raise ValueError("Use nonnegative effective thickness with a charged walk")
    if not isfinite(p["charge_e"]):
        raise ValueError("Expected finite charge_e")
    if p["master_equation"] and (not p["hops"] or len(p["occupied"]) != 1):
        raise ValueError("master_equation requires explicit hops and one tracer.")
    if p["random_seed"] < 0:
        raise ValueError("Invalid random_seed")
    if p["kmc_steps"] < 0 or p["kmc_steps"] and not p["hops"]:
        raise ValueError("Nonnegative kmc_steps and explicit rates required")
    if p["lags_s"] and not p["kmc_steps"]:
        raise ValueError("Transport requires an event trajectory")
    if p["charge_e"] and not p["lags_s"]:
        raise ValueError("Conductivity requires lags_s")
    return p
