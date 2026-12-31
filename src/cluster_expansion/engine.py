"""Binary pair cluster expansion."""
import numpy as np

from canvas.io.plot_runtime import automatic_plot
from canvas.workflow.artifacts import atomic_write
from .schema import resolve_cluster_expansion_params


def run_cluster_expansion(params):
    """Compute and save results from a validated offline manifest."""
    p = resolve_cluster_expansion_params(params)
    from canvas.geometry.alloy import correlations

    spins = np.asarray(p["ce_spins"], float)
    x = correlations(spins, p["ce_pairs"])
    y = np.asarray(p["ce_energies_ev_atom"], float)
    groups = np.asarray(p["ce_groups"])

    def fit(mask):
        coef, _, rank, _ = np.linalg.lstsq(x[mask], y[mask], rcond=None)
        if rank != x.shape[1]:
            raise ValueError("Unidentifiable cluster basis in full or held-out fit")
        return coef

    coef = fit(slice(None))
    cv = np.empty_like(y)
    outside = np.zeros(len(y), bool)
    for group in np.unique(groups):
        hold = groups == group
        cv[hold] = x[hold] @ fit(~hold)
        outside[hold] = np.any((x[hold] < x[~hold].min(0)) |
                                (x[hold] > x[~hold].max(0)), axis=1)
    result = dict(pair_orbits=p["ce_pairs"], correlations=x.tolist(),
                  coefficients_ev_atom=coef.tolist(), groups=p["ce_groups"],
                  held_out_ev_atom=cv.tolist(), outside_feature_range=outside.tolist(),
                  cv_rmse_ev_atom=float(np.sqrt(np.mean((cv-y)**2))))
    atomic_write(f"{p['output_prefix']}_cluster_expansion.json", result)
    if automatic_plot(params):
        from .plotter import plot_cluster_expansion

        plot_cluster_expansion(result, y, **params)
    return result
