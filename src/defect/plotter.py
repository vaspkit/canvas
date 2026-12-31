"""Separate defect energy plots using the shared CANVAS plot settings."""

import matplotlib.pyplot as plt

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plotter, save_plot


@configured_plotter
class DefectPlotter:
    """Plot representative energies in the same order as the text report."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def plot(self, prefix):
        """Save one figure per available scalar property."""
        files = []
        for key, label in (
            ("formation_ev", "Formation energy"),
            ("binding_ev", "Binding energy"),
            ("forward_ev", "Forward barrier"),
            ("reverse_ev", "Reverse barrier"),
        ):
            rows = self.result.candidates
            if not rows or key not in rows[0]:
                continue
            fig, ax = plt.subplots()
            try:
                x = list(range(1, len(rows) + 1))
                ax.bar(
                    x,
                    [row[key] for row in rows],
                    color=self.plot_config["line_colors"][0],
                )
                if len(x) <= 20:
                    ax.set_xticks(x)
                ax.set_xlabel("Candidate ID")
                ax.set_ylabel(f"{label} (eV)")
                name = key.removesuffix("_ev")
                property_axes(name, ax)
                files.append(
                    save_plot(fig, f"{prefix}_{name}.pdf", plot_config=self.plot_config)
                )
            finally:
                plt.close(fig)
        return files


    def plot_brouwer(self, rows, labels, prefix):
        """Plot charge-neutral concentrations versus dimensionless gas pressure.

        Rows are the output of defect_chemistry. An unresolved Fermi level or
        an underflowed concentration leaves a gap on logarithmic axes.
        """
        if not rows or not labels or len(set(labels)) != len(labels):
            raise ValueError("Supply a nonempty defect table and distinct species labels.")
        curves = []
        for temperature in sorted(set(r["temperature_k"] for r in rows)):
            group = sorted((r for r in rows if r["temperature_k"] == temperature),
                           key=lambda r: r["pressure_relative"])
            pressures = [r["pressure_relative"] for r in group]
            if len(set(pressures)) != len(pressures) or min(pressures) <= 0:
                raise ValueError("Require distinct positive pressures at each temperature.")
            columns = []
            for row in group:
                if row["fermi_ev"] is None:
                    columns.append([None]*(len(labels)+2))
                    continue
                defect_values = row["concentrations_cm3"]
                if len(defect_values) != len(labels):
                    raise ValueError("Use one label per defect in the same table order.")
                values = [*defect_values,row["electrons_cm3"],row["holes_cm3"]]
                columns.append([x if x > 0 else None for x in values])
            for label, series in zip([*labels,"electrons","holes"],zip(*columns)):
                if any(x is not None for x in series):
                    curves.append((pressures,series,f"{label}, {temperature:g} K"))
        if not curves:
            raise ValueError("No finite charge-neutral concentration to draw.")
        fig, ax = plt.subplots()
        try:
            for x, y, name in curves:
                ax.loglog(x, y, label=name)
            ax.set_xlabel("Relative gas pressure")
            ax.set_ylabel("Concentration (cm⁻³)")
            ax.legend()
            property_axes("brouwer", ax)
            return save_plot(fig, f"{prefix}_brouwer.pdf", plot_config=self.plot_config)
        finally:
            plt.close(fig)
