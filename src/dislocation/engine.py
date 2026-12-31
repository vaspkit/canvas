"""Size checks for dislocation glide paths."""
import numpy as np

from canvas.io.plot_runtime import automatic_plot
from canvas.workflow.artifacts import atomic_write
from .schema import resolve_dislocation_params


def run_dislocation(params):
    """Compute and save results from a validated offline manifest."""
    p = resolve_dislocation_params(params)
    from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA

    x = np.asarray(p["glide_path_a"], float)
    y = np.asarray(p["glide_energies_ev"], float)
    profiles = (y - y[:, :1]) / (p["glide_lines"] * p["glide_line_length_a"])
    tol = p["glide_tolerance_ev_a"]
    error = float(abs(profiles[-1] - profiles[-2]).max()) if len(y) >= 2 else None
    result = dict(sizes_a=p["glide_sizes_a"], path_a=x.tolist(),
                  profiles_ev_a=profiles.tolist(), size_difference_ev_a=error,
                  endpoint_errors_ev_a=abs(profiles[:, -1]).tolist(),
                  barrier_ev_a=None, sampled_stress_gpa=None)
    if (error is not None and error <= tol and abs(profiles[-2:, -1]).max() <= tol
            and profiles[-1].min() >= -tol and profiles[-1, 1:-1].max() > tol):
        slope = np.gradient(profiles[-1], x, edge_order=2)
        result.update(barrier_ev_a=float(profiles[-1].max()),
                      sampled_stress_gpa=float(abs(slope).max() / p["glide_burgers_a"]
                                               * EV_PER_ANGSTROM_CUBED_TO_GPA))
    atomic_write(f"{p['output_prefix']}_dislocation.json", result)
    if automatic_plot(params):
        from .plotter import plot_dislocation

        plot_dislocation(result, **params)
    return result
