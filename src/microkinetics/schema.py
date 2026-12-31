"""Reversible mass-action reactions on a single site class."""
from canvas.io.schema import ParamSpec

TASK_NAME = "microkinetics"
TASK_DESCRIPTION = "Reversible mass-action reactions on a single site class"
TASK_ALIASES = ()
MICROKINETICS_SPECS = [
    ParamSpec(key, default, kind, section="MICROKINETICS", description=help_text,
              is_path=key == "output_prefix")
    for key, default, kind, help_text in [
        ("mk_species", [], list, "Surface species, including vacant sites."),
        ("mk_stoich", [], list, "Integer net occupancies, reactions by species."),
        ("mk_rates_s", [], list, "Forward and reverse rate pairs per second, including reservoir activities."),
        ("mk_initial", [], list, "Initial nonnegative site fractions summing to one."),
        ("mk_times_s", [], list, "Sampling times starting at zero in seconds."),
        ("mk_temperature_k", None, float, "Temperature of the paired rates in K."),
        ("mk_valid_k", [], list, "Valid temperature interval for these rates."),
        ("mk_source", None, str, "Source of the paired rates."),
        ("mk_standard_state", None, str, "Reservoir standard state used in these rates."),
        ("output_prefix", "canvas", str, "Output stem for the JSON report."),
    ]
]


def resolve_microkinetics_params(params=None):
    """Validate input tables without running a simulation."""
    from .engine import validate

    p = {s.name: (params or {}).get(s.name, s.default) for s in MICROKINETICS_SPECS}
    validate(p)
    return p
