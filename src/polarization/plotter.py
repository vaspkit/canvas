"""Separate periodic electrical response plots using the shared CANVAS settings."""

import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_runtime import save_plot


def plot_response(result, prefix, config):
    """Show charge components and distinguish the two sorted spectra."""
    gamma = result.get("lattice", {})
    key, unit = {
        1: ("delta_p_c", "C"),
        2: ("delta_p_pc_m", "pC/m"),
        3: ("delta_p_c_m2", "C/m²"),
    }[result.get("dimension", 3)]
    plots = [
        (
            "born",
            np.diagonal(result["born_e"], axis1=1, axis2=2),
            "Atom index",
            "Born charge (e)",
            ["xx", "yy", "zz"],
        )
    ]
    plots.append(
        (
            "polarization",
            np.array(result[key])[:, None],
            "Cartesian component",
            f"ΔP ({unit})",
            ["Polarization change"],
        )
    )
    if gamma:
        spectra = np.column_stack((gamma["gamma_thz"], gamma["gamma_nac_thz"]))
        plots.append(
            (
                "gamma",
                spectra,
                "Sorted mode index",
                "Frequency (THz)",
                ["Analytic Γ", "Directional limit"],
            )
        )
    if "dielectric_static" in gamma:
        plots.append(
            (
                "dielectric",
                np.array(
                    [
                        np.diag(gamma["dielectric_" + name])
                        for name in ("clamped", "ionic", "static")
                    ]
                ).T,
                "Cartesian index",
                "Relative permittivity",
                ["Electronic", "Ionic", "Static"],
            )
        )
    elif "dielectric_clamped" in result:
        plots.append(
            (
                "dielectric",
                np.diag(result["dielectric_clamped"])[:, None],
                "Cartesian component",
                "Relative permittivity",
                ["Electronic"],
            )
        )
    for name, data, xlabel, ylabel, labels in plots:
        fig, ax = plt.subplots()
        try:
            x = np.arange(1, len(data) + 1)
            for i, label in enumerate(labels):
                ax.bar(
                    x + (i - (len(labels) - 1) / 2) * 0.25,
                    data[:, i],
                    width=0.24,
                    label=label,
                )
            ax.set(xlabel=xlabel, ylabel=ylabel)
            if name in ("polarization", "dielectric"):
                ax.set_xticks(x, ("x", "y", "z"))
            ax.legend()
            save_plot(fig, f"{prefix}_{name}.pdf", plot_config=config)
        finally:
            plt.close(fig)
