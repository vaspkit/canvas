"""Render the saved markov table using shared plot configuration."""
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_markov(result, *, output_prefix="canvas", plot_config=None, **settings):
    """Render named properties and return their actual output paths."""
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, layout="constrained")
    try:
        rows = result["lags"]
        lag = [row["lag_ps"] for row in rows]
        property_axes("origins", left)
        property_axes("relaxation", right)
        for i in range(result["state_count"]):
            left.plot(lag,[sum(row["counts"][i]) for row in rows],"o-",label=f"State {i}")
        left.set(xlabel="Lag (ps)",ylabel="Transition origins")
        for i in range(result["state_count"]-1):
            times = [row["implied_times_ps"][i] if row.get("implied_times_ps") else None for row in rows]
            if any(t is not None for t in times):
                right.plot(lag,[np.nan if t is None else t for t in times],"o-",label=f"Mode {i+1}")
        if not right.lines:
            right.text(.5,.5,"No resolved decay times",transform=right.transAxes,ha="center")
        right.set(xlabel="Lag (ps)",ylabel="Implied relaxation time (ps)")
        for axis in (left, right):
            if 1 <= len(axis.lines) <= 10:
                axis.legend()
        save_plot(fig,f"{output_prefix}_markov.pdf")
        return fig._canvas_saved_paths
    finally:
        plt.close(fig)
