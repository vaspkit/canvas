"""Equilibrium hydrogen trapping."""
import numpy as np

from canvas.io.plot_runtime import automatic_plot
from canvas.workflow.artifacts import atomic_write
from .schema import resolve_hydrogen_params


def run_hydrogen(params):
    """Compute and save results from a validated offline manifest."""
    p = resolve_hydrogen_params(params)
    from canvas.segregation.occupancy import equilibrium

    fixed = p["h_total"] is not None
    result = equilibrium(p["h_site_counts"], p["h_binding_ev"], p["h_temperature_k"],
                         totals=[p["h_total"]] if fixed else None,
                         mu_ev=None if fixed else [p["h_mu_ev"]])
    result["ensemble"] = "fixed_content" if fixed else "fixed_chemical_potential"
    result["trapped_h"] = float(sum(row[0] for row in result["amounts"][1:]))
    atomic_write(f"{p['output_prefix']}_hydrogen.json", result)
    if automatic_plot(params):
        from .plotter import plot_hydrogen

        plot_hydrogen(result, **params)
    return result
