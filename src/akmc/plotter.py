"""Diagnostics for committed AKMC trajectories with shared CANVAS plot replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from canvas.io.plot_config import load_plot_config
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plotter,
    plot_config_context,
    save_plot,
)


_VIEWS = (
    "energy_time", "energy_step", "barrier_distribution", "barriers",
    "rate_distribution", "waiting_times", "residence", "search_events",
    "search_rates", "physical_time", "displacement", "msd",
    "diffusion_tensor", "network",
)


def _histogram(axis, values, xlabel, ylabel):
    """Retain physical units even for a single femtosecond-scale observation."""
    low, high = min(values), max(values)
    if low == high:
        pad = abs(low) * 0.05 or 0.01
        edges = [low - pad, high + pad]
    else:
        edges = min(40, int(np.ceil(np.sqrt(len(values)))))
    axis.hist(values, bins=edges, rwidth=0.9)
    axis.set(xlabel=xlabel, ylabel=ylabel)


def _network(axis, catalog):
    """Sparse directed adjacency map. Parallel rates add, winding loops remain."""
    index = {state: i for i, state in enumerate(catalog["states"])}
    weights = {}
    for edge in catalog["channels"].values():
        key = (index[edge["target"]], index[edge["source"]])
        weights[key] = weights.get(key, 0.) + edge["rate"]
    x, y = zip(*weights)
    dots = axis.scatter(x, y, c=list(weights.values()), marker="s", s=55)
    add_colorbar(axis.figure, dots, ax=axis, label="Total rate (s⁻¹)")
    for setter in (axis.set_xticks, axis.set_yticks):
        stride = max(1, (len(index) + 9) // 10)
        setter(list(index.values())[::stride], labels=list(index)[::stride])
    axis.set(xlabel="Target state", ylabel="Source state")


@configured_plotter
class AKMCPlotter:
    """Plot physical results without invoking the search engine or a potential."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def _unavailable(self, name):
        r = self.result
        if name in ("barrier_distribution", "rate_distribution", "network"):
            if not r.catalog["channels"]:
                return "no verified channels"
        elif name in ("search_events", "search_rates"):
            if not any(s.get("history") for s in r.catalog["states"].values()):
                return "no search history"
        elif name == "diffusion_tensor":
            if not r.transport["diffusivity_m2_s"]:
                return "no identifiable diffusion window; see transport diagnostics"
        elif name == "msd":
            if not r.transport["moments_A2"]:
                return r.transport["reason"]
        elif name in ("residence", "energy_time"):
            if not r.time_s:
                return "zero observed duration"
        elif not r.steps:
            return "no committed transitions"
        return None

    def _draw(self, axis, name):
        r = self.result
        times = r.frame_times_s
        steps = np.arange(r.steps + 1)
        property_axes(name, axis)
        if name in ("energy_time", "energy_step"):
            if name == "energy_time":
                axis.step(
                    np.r_[times, r.time_s], np.r_[r.energies_ev, r.energies_ev[-1]],
                    where="post",
                )
                axis.set_xlabel("Physical time (s)")
            else:
                axis.plot(steps, r.energies_ev)
                axis.set_xlabel("KMC step")
            axis.set_ylabel("Energy (eV)")
        elif name in ("barrier_distribution", "rate_distribution"):
            key, label = (
                ("rate", "Transition rate (s⁻¹)") if name == "rate_distribution"
                else ("barrier_ev", "Activation barrier (eV)")
            )
            values = [edge[key] for edge in r.catalog["channels"].values()]
            _histogram(axis, values, label, "Directed channels")
        elif name == "barriers":
            axis.plot(steps[1:], r.barriers, "o-", ms=4, label="Forward")
            axis.plot(steps[1:], r.reverse_barriers, "s--", ms=4, label="Reverse")
            axis.set(xlabel="KMC step", ylabel="Activation barrier (eV)")
        elif name == "waiting_times":
            _histogram(axis, r.waiting_times, "Waiting time (s)", "Completed jumps")
        elif name == "residence":
            observed = [v for v in r.state_residence_s.values() if v > 0]
            _histogram(axis, observed, "Total observed residence (s)", "States")
        elif name in ("search_events", "search_rates"):
            key, label = (
                ("unique", "Distinct events") if name == "search_events"
                else ("total_rate", "Total escape rate (s⁻¹)")
            )
            for state, data in r.catalog["states"].items():
                history = data.get("history")
                if history:
                    axis.plot(
                        [row["attempt"] for row in history],
                        [row[key] for row in history],
                        marker="o", ms=3, label=state,
                    )
            axis.set(xlabel="Search attempt", ylabel=label)
        elif name == "physical_time":
            axis.plot(steps, times)
            axis.set(xlabel="KMC step", ylabel="Committed time (s)")
        elif name == "displacement":
            norms = np.linalg.norm(r.displacements, axis=-1)
            for index in np.flatnonzero(r.active.any(axis=1)):
                axis.step(
                    np.r_[times, r.time_s], np.r_[norms[:, index], norms[-1, index]],
                    where="post", label=f"Atom {r.atom_ids[index]}",
                )
            axis.set(xlabel="Physical time (s)", ylabel="Net displacement (Å)")
        elif name == "msd":
            for key, data in r.transport["moments_A2"].items():
                trace = np.trace(data, axis1=1, axis2=2)
                axis.plot(r.transport["lags_s"], trace, label=key.capitalize())
            axis.set(xlabel="Lag time (s)", ylabel="Displacement moment (Å²)")
        elif name == "diffusion_tensor":
            ij = np.triu_indices(3)
            for label, tensor in r.transport["diffusivity_m2_s"].items():
                axis.plot(range(6), tensor[ij], "o", label=label.capitalize())
            axis.set_xticks(range(6), labels=["xx", "xy", "xz", "yy", "yz", "zz"])
            axis.set(xlabel="Cartesian component", ylabel="Window estimate (m²/s)")
        elif name == "network":
            _network(axis, r.catalog)
        if axis.get_legend_handles_labels()[1]:
            axis.legend()

    def plot_all(
        self, output_dir=".", output_prefix="akmc", *, properties=None,
        plot_config_file=None, plot_config=None, **settings,
    ) -> dict:
        """Save requested views or an explicit combined plot and report skips.

        Set export_plot_data=True for potential-free --plot-only replay.
        Distributions describe the current directed catalog. Barrier and time
        traces describe the historical channels selected at their own versions.
        """
        from matplotlib import pyplot as plt

        config = plot_config or self.plot_config
        if plot_config_file is not None:
            config = load_plot_config({"plot_config_file": plot_config_file})
        config = config.with_overrides(settings)
        if isinstance(properties, str):
            properties = [properties]
        selected = tuple(_VIEWS if properties is None else properties)
        if not selected or not set(selected).issubset(_VIEWS):
            raise ValueError(f"Select one or more AKMC views from {_VIEWS}")
        skipped = {
            key: reason for key in selected if (reason := self._unavailable(key))
        }
        views = [key for key in selected if key not in skipped]
        groups = [(key, [key]) for key in views]
        if len(views) > 1 and not config["separate_figures"]:
            groups = [("summary", views)]
        elif len(views) > 1 and config["plot_summary"]:
            groups.append(("summary", views))
        files = {}
        for key, names in groups:
            cols = min(2, len(names))
            rows = (len(names) + cols - 1) // cols
            prefix = Path(output_dir).expanduser() / output_prefix
            style = config
            if key == "summary":
                style = config.with_overrides({
                    "separate_figures": False,
                    "figure_width": cols * config["figure_width"],
                    "figure_height": rows * config["figure_height"],
                })
            with plot_config_context(style), style.context():
                figure = plt.figure()
                try:
                    for pos, name in enumerate(names, 1):
                        self._draw(figure.add_subplot(rows, cols, pos), name)
                    path = save_plot(figure, f"{prefix}_{key}.pdf")
                    files[key] = str(path)
                finally:
                    plt.close(figure)
        return {"saved": files, "skipped": skipped}
