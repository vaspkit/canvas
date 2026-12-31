"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.eos.plotter
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Publication-Quality Dual-Panel Rendering:
   - Panel 1: Energy vs Volume E(V) with discrete simulated knots, optimal model curve,
     and optional multi-model comparison overlays (top candidates).
   - Panel 2: Cold Pressure P(V) equation of state with P=0 equilibrium reference.
2. Clean Scientific Styling:
   - Standard serif typography with inward ticks and high-DPI vector/raster output.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from canvas.eos.result import EOSResult


from canvas.io.plot_export import EOS_PROPERTIES, property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class EOSPlotter:
    """
    Dedicated visualization renderer for Equation of State E(V) and P(V) curves.
    """

    def __init__(self, result: EOSResult, dpi: int = 300) -> None:
        self.res = result
        self.dpi = dpi

    def plot_eos(
        self,
        output_filename: Union[str, Path] = "eos_curve.pdf",
        figsize: Tuple[float, float] = (11.5, 5.0),
        overlay_top_models: bool = True,
    ) -> None:
        """
        Renders a publication-grade dual-panel diagram:
          - (Left) Energy-Volume E(V) curve with simulated points, fit, and model overlays.
          - (Right) Cold Pressure P(V) equation of state with P=0 equilibrium line.
        """
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 11,
            "axes.linewidth": 1.0,
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 5,
            "ytick.major.size": 5,
        })

        fig, (ax_e, ax_p) = plt.subplots(
            1, 2, figsize=figsize, dpi=self.dpi, layout="constrained"
        )

        property_axes(EOS_PROPERTIES[0], ax_e)
        property_axes(EOS_PROPERTIES[1], ax_p)

        v_min = float(np.min(self.res.raw_volumes))
        v_max = float(np.max(self.res.raw_volumes))
        v_dense = np.linspace(v_min * 0.98, v_max * 1.02, 350)

        e_dense = self.res.energy(v_dense)
        p_dense = self.res.pressure(v_dense)

        # ---------------------------------------------------------------------
        # Panel 1: Energy vs Volume E(V)
        # ---------------------------------------------------------------------
        ax_e.scatter(
            self.res.raw_volumes,
            self.res.raw_energies,
            color="#D9531E",
            edgecolor="black",
            s=55,
            zorder=6,
            label="Simulated States",
        )
        ax_e.plot(
            v_dense,
            e_dense,
            color="#0072BD",
            lw=2.0,
            zorder=5,
            label=f"{self.res.model_name.upper()} (Best)",
        )

        if overlay_top_models and self.res.all_models_summary:
            overlay_colors = ["#77AC30", "#4DBEEE", "#EDB120"]
            c_idx = 0
            sorted_others = sorted(
                self.res.all_models_summary.keys(),
                key=lambda k: self.res.all_models_summary[k]["rmse"],
            )
            for m_name in sorted_others:
                if m_name != self.res.model_name and c_idx < len(overlay_colors):
                    from canvas.eos.models import EOS_REGISTRY
                    m_info = self.res.all_models_summary[m_name]
                    m_func = EOS_REGISTRY[m_name]["energy"]
                    m_popt = m_info["popt"]
                    try:
                        e_comp = m_func(v_dense, *m_popt)
                        ax_e.plot(
                            v_dense,
                            e_comp,
                            linestyle="--",
                            lw=1.2,
                            alpha=0.75,
                            color=overlay_colors[c_idx],
                            label=f"{m_name.upper()}",
                            zorder=4,
                        )
                        c_idx += 1
                    except Exception:
                        pass

        ax_e.axvline(
            self.res.v0_ang3,
            color="#888888",
            linestyle="--",
            lw=1.0,
            alpha=0.7,
            label=f"$V_0 = {self.res.v0_ang3:.2f}$ Å³",
        )

        ax_e.set_xlabel(r"Unit Cell Volume $V$ (Å³)")
        ax_e.set_ylabel(r"Total Energy $E$ (eV)")
        ax_e.set_title(r"$E(V)$ Equation of State", pad=10)
        ax_e.legend(frameon=True, edgecolor="#CCCCCC", facecolor="#FAFAFA", fontsize=9)
        ax_e.grid(True, linestyle=":", alpha=0.6)

        annot_text = (
            f"$E_0$ = {self.res.e0_ev:.4f} eV\n"
            f"$V_0$ = {self.res.v0_ang3:.3f} Å³\n"
            f"$B_0$ = {self.res.b0_gpa:.2f} GPa\n"
            f"$B'$  = {self.res.bp:.2f}\n"
            f"$R^2$ = {self.res.r_squared:.6f}"
        )
        ax_e.text(
            0.05,
            0.95,
            annot_text,
            transform=ax_e.transAxes,
            verticalalignment="top",
            fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="#DDDDDD"),
        )

        # ---------------------------------------------------------------------
        # Panel 2: Pressure vs Volume P(V)
        # ---------------------------------------------------------------------
        ax_p.plot(
            v_dense,
            p_dense,
            color="#7E2F8E",
            lw=2.0,
            label=r"$P(V) = -\mathrm{d}E/\mathrm{d}V$",
        )
        ax_p.scatter(
            self.res.raw_volumes,
            self.res.pressure(self.res.raw_volumes),
            color="#EDB120",
            edgecolor="black",
            s=40,
            zorder=5,
        )
        ax_p.axhline(0.0, color="#888888", linestyle="--", lw=1.0, alpha=0.7)
        ax_p.axvline(self.res.v0_ang3, color="#888888", linestyle="--", lw=1.0, alpha=0.7)

        ax_p.set_xlabel(r"Unit Cell Volume $V$ (Å³)")
        ax_p.set_ylabel(r"Cold Pressure $P$ (GPa)")
        ax_p.set_title(r"$P(V)$ Isotherm ($T=0$ K)", pad=10)
        ax_p.legend(frameon=True, edgecolor="#CCCCCC", facecolor="#FAFAFA", fontsize=9)
        ax_p.grid(True, linestyle=":", alpha=0.6)

        out_path = Path(output_filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [EOSPlotter] High-resolution figure saved to: '{out_path}'")


@configured_plot
def plot_eos(
    result: EOSResult,
    output_filename: Union[str, Path] = "eos_curve.pdf",
    dpi: int = 300,
    **kwargs: Any,
) -> None:
    """Functional wrapper for backward-compatible invocations."""
    plotter = EOSPlotter(result, dpi=dpi)
    plotter.plot_eos(output_filename=output_filename, **kwargs)


__all__ = ["EOSPlotter", "plot_eos"]