"""Equilibrium hydrogen trapping."""
import numpy as np

from canvas.io.schema import ParamSpec

TASK_NAME = "hydrogen"
TASK_DESCRIPTION = "Equilibrium hydrogen trapping"
TASK_ALIASES = ()
HYDROGEN_SPECS = [
    ParamSpec(key, default, kind, section="HYDROGEN", description=help_text,
              is_path=key == "output_prefix")
    for key, default, kind, help_text in [
        ("h_site_counts", [], list, "Available sites per class, starting with bulk."),
        ("h_binding_ev", [], list, "Binding relative to bulk, positive for attraction in eV."),
        ("h_temperature_k", None, float, "Temperature in K."),
        ("h_total", None, float, "Fixed H atom count. Mutually exclusive with h_mu_ev."),
        ("h_mu_ev", None, float, "Hydrogen chemical potential relative to bulk in eV."),
        ("output_prefix", "canvas", str, "Output stem for the JSON report."),
    ]
]


def resolve_hydrogen_params(params=None):
    """Validate the supplied data before evaluation."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in HYDROGEN_SPECS}
    from canvas.segregation.occupancy import validate_sites

    counts, energy = validate_sites(p["h_site_counts"], p["h_binding_ev"], p["h_temperature_k"])
    if energy.shape[1] != 1 or energy[0, 0] != 0.:
        raise ValueError("Use one H binding per class and zero for the bulk reference")
    total, mu = p["h_total"], p["h_mu_ev"]
    if (total is None) == (mu is None):
        raise ValueError("Specify h_total or h_mu_ev exclusively")
    if total is not None and not (type(total) in (int, float) and 0 < total < counts.sum()):
        raise ValueError("Require 0 < h_total < available sites")
    if mu is not None and not (type(mu) in (int, float) and np.isfinite(mu)):
        raise ValueError("Require a finite h_mu_ev")
    return p
