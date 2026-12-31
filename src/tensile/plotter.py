"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.tensile.plotter
Author: CANVAS Core Development Team

ARCHITECTURAL SPECIFICATIONS & VISUAL STYLING ENGINE:
=====================================================
1. Centralized Publication Layout Configuration (LAYOUT_CONFIG):
   - Unifies typography (Arial / DejaVu Sans), DPI (400), line weights, marker
     dimensions, and color palettes into a top-level dictionary ready for
     future VASPKIT-style external configuration file overrides.

2. Multi-Dimensional & Multi-Modal Constitutive Adaptation:
   - Automatically adapts axis labels, mathematical symbols, and physical units
     across 3D Bulk (GPa), 2D Monolayer (N/m), and 1D Nanowire (nN) systems.
   - Distinctly formats normal tensile elongation (strain epsilon, stress sigma,
     Young's modulus E / Stiffness C_2D, UTS) versus simple shear deformation
     (shear strain gamma, shear stress tau, Shear modulus G, Ideal shear strength).

3. Complete Multi-Axis Transverse Poisson Visualization & Unified Legend:
   - Plots all active transverse contraction components (e.g., both epsilon_y
     and epsilon_z in 3D anisotropic crystals) on the secondary twin axis.
   - Merges primary (Strain Energy) and secondary (Transverse Strain) handles
     into a unified, non-overlapping legend box in Panel (b).

4. Extended Diagnostic Entrypoints:
   - plot_deformation()      : Mechanical response and optional stability plots.
   - plot_stress_strain_only(): Standalone high-resolution constitutive curve.
   - plot_true_stress_strain(): True stress vs. logarithmic true strain plot.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from canvas.tensile.result import TensileResult


# ==============================================================================
# CENTRALIZED PUBLICATION LAYOUT & STYLE CONFIGURATION
# ==============================================================================
LAYOUT_CONFIG: Dict[str, Any] = {
    "font_family": "sans-serif",
    "font_sans_serif": ["Arial", "DejaVu Sans"],
    "dpi": 400,
    "fig_size_dual": (11.5, 4.8),
    "fig_size_single": (6.0, 4.6),
    "title_fontsize": 11.5,
    "axis_label_fontsize": 10.5,
    "tick_fontsize": 9.5,
    "legend_fontsize": 9.0,
    "annotation_fontsize": 9.0,

    # Color Palette (Publication High-Contrast Scheme)
    "color_stress": "#1E3A8A",          # Deep Cobalt Blue
    "color_stress_marker": "#3B82F6",   # Royal Blue Fill
    "color_elastic_fit": "#059669",     # Emerald Green
    "color_uts_point": "#DC2626",       # Crimson Red
    "color_uts_text": "#991B1B",        # Dark Red
    "color_uts_box_fc": "#FEF2F2",      # Soft Red Tint
    "color_uts_box_ec": "#FCA5A5",      # Light Red Border
    "color_energy": "#7C3AED",          # Vivid Violet
    "color_trans_1": "#D97706",         # Amber Gold
    "color_trans_2": "#0D9488",         # Teal Cyan (for 2nd transverse axis in 3D)
    "grid_alpha": 0.60,
    "grid_linewidth": 0.50,
}


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class TensilePlotter:
    """
    Dedicated publication-grade visualization renderer for quasi-static tensile
    and shear constitutive curves, strain energy evolution, toughness shading,
    and multi-axis Poisson contraction.
    """

    def __init__(self, result: TensileResult, dpi: int = LAYOUT_CONFIG["dpi"]) -> None:
        """
        Initializes the tensile/shear visualization engine.

        Parameters
        ----------
        result : TensileResult
            Evaluated deformation trajectory and mechanical response container.
        dpi : int, default=400
            Target figure resolution in dots per inch.
        """
        self.res = result
        self.dpi = int(dpi)

    @staticmethod
    def _apply_global_rcparams(dpi: int) -> None:
        """Applies standardized Matplotlib typography and rendering settings."""
        mpl.rcParams["font.family"] = LAYOUT_CONFIG["font_family"]
        mpl.rcParams["font.sans-serif"] = LAYOUT_CONFIG["font_sans_serif"]
        mpl.rcParams["axes.unicode_minus"] = False
        mpl.rcParams["figure.dpi"] = dpi

    def _resolve_nomenclature(self) -> Dict[str, str]:
        """
        Resolves dimensionality-aware and mode-aware (tensile vs. shear)
        mathematical symbols, physical units, and legend nomenclature.
        """
        stress_unit = self.res.stress_unit

        if self.res.is_shear:
            strain_sym = r"\gamma"
            strain_Title = "Shear Strain"
            if self.res.dimension == 2:
                stress_sym = r"\tau_{\mathrm{2D}}"
                mod_sym = r"G_{\mathrm{2D}}"
            elif self.res.dimension == 1:
                stress_sym = r"F_{\tau,\mathrm{1D}}"
                mod_sym = r"K_{\tau,\mathrm{1D}}"
            else:
                stress_sym = r"\tau"
                mod_sym = r"G"
            peak_name = r"\tau_{\max}"
            peak_title = "Shear Strength"
        else:
            strain_sym = r"\varepsilon"
            strain_Title = "Engineering Strain"
            if self.res.dimension == 2:
                stress_sym = r"\sigma_{\mathrm{2D}}"
                mod_sym = r"C_{\mathrm{2D}}"
            elif self.res.dimension == 1:
                stress_sym = r"F_{\mathrm{1D}}"
                mod_sym = r"K_{\mathrm{1D}}"
            else:
                stress_sym = r"\sigma"
                mod_sym = r"E" if self.res._uniaxial_relaxed else r"M"
            peak_name = "UTS"
            peak_title = "UTS"

        if self.res.dimension == 3 or self.res._endpoint_maximum:
            peak_title = "Sampled maximum"

        return {
            "strain_sym": strain_sym,
            "strain_title": strain_Title,
            "stress_sym": stress_sym,
            "stress_unit": stress_unit,
            "mod_sym": mod_sym,
            "peak_name": peak_name,
            "peak_title": peak_title,
        }

    def _draw_stability(self, axes, xlabel):
        """Draw only measured modes at the sampled engineering or shear strains."""
        data = self.res.stability
        strain = 100.0 * data[:, 1]
        blue = LAYOUT_CONFIG["color_stress"]
        red = LAYOUT_CONFIG["color_uts_point"]
        tolerance = self.res.stability_imag_tol
        if "min_hessian" in axes:
            ax = axes["min_hessian"]
            ax.plot(
                strain, data[:, 2], color=blue, lw=2.2, marker="o", ms=4,
                label=r"$\Gamma$ (internal modes)", zorder=3,
            )
            negative = np.flatnonzero(data[:, 2] < 0)
            if negative.size:
                i = negative[0]
                ax.scatter(
                    strain[i], data[i, 2], s=44, facecolors="none",
                    edgecolors=red, linewidths=1.4, zorder=4,
                    label=f"First negative ({strain[i]:.2f}%)",
                )
            ax.set_title("Minimum Hessian Eigenvalue")
            ax.set_ylabel(r"$\lambda_{\min}$ (eV/$\mathrm{\AA}^2$)")

        if "min_frequency" in axes:
            ax = axes["min_frequency"]
            for col, label, color, marker in (
                (3, r"$\Gamma$ (internal modes)", blue, "o"),
                (4, r"Finite $q$ minimum", red, "s"),
            ):
                if np.isfinite(data[:, col]).any():
                    ax.plot(
                        strain, data[:, col], color=color, lw=2.0,
                        marker=marker, ms=3.8, label=label, zorder=3,
                    )
            if tolerance is not None and tolerance > 0:
                ax.axhline(
                    -tolerance, ls="--", color=LAYOUT_CONFIG["color_trans_1"],
                    lw=1.2, label=f"Threshold ({-tolerance:g} THz)",
                )
            first = self.res._first_unstable_sample
            if first is not None:
                ax.scatter(
                    first[1] * 100, np.nanmin(first[3:5]), s=48, facecolors="none",
                    edgecolors=LAYOUT_CONFIG["color_trans_1"], linewidths=1.5,
                    label=f"First instability ({first[1] * 100:.2f}%)", zorder=4,
                )
            ax.set_title("Minimum Phonon Frequency")
            ax.set_ylabel(r"Signed frequency $\nu_{\min}$ (THz)")

        for name in ("min_hessian", "min_frequency"):
            if name not in axes:
                continue
            ax = axes[name]
            ax.axhline(0, color="#475569", ls=":", lw=1.0, zorder=1)
            bottom, top = ax.get_ylim()
            if bottom < 0:
                ax.axhspan(bottom, 0, color=red, alpha=0.05, zorder=0)
                ax.set_ylim(bottom, top)
            ax.set_xlabel(xlabel, fontsize=LAYOUT_CONFIG["axis_label_fontsize"])
            ax.set_xlim(-0.025 * strain.max(), 1.04 * strain.max())
            ax.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
            ax.grid(
                True, ls="--", lw=LAYOUT_CONFIG["grid_linewidth"],
                alpha=LAYOUT_CONFIG["grid_alpha"],
            )
            ax.legend(
                frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
                fontsize=LAYOUT_CONFIG["legend_fontsize"], loc="best",
            )

    # =========================================================================
    # 1. Primary deformation and stability figures
    # =========================================================================
    def plot_deformation(
        self,
        filename: Union[str, Path] = "tensile_curve.pdf",
        figsize: Tuple[float, float] = LAYOUT_CONFIG["fig_size_dual"],
        shade_toughness: bool = True,
        show_failure_line: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Generate the mechanical response and any sampled stability curves:
          - (a) Stress-strain constitutive curve with peak strength (UTS / tau_max)
                annotation, optional toughness area shading, and linear elastic fit.
          - (b) Potential strain energy evolution per atom and multi-axis transverse
                Poisson contraction with unified dual-axis legend.
          - Optional minimum Gamma curvature and signed phonon frequencies.

        Parameters
        ----------
        filename : Union[str, Path], default="tensile_curve.pdf"
            Output file path (.pdf, .png, .svg).
        figsize : Tuple[float, float], default=(11.5, 4.8)
            Figure dimensions (width, height) in inches.
        shade_toughness : bool, default=True
            Lightly shade the area under the stress-strain curve representing toughness.
        show_failure_line : bool, default=True
            Draw a subtle vertical dashed line marking the critical strain at peak stress.
        """
        if len(self.res.engineering_strains) < 2:
            return

        self._apply_global_rcparams(self.dpi)
        nom = self._resolve_nomenclature()

        strains_pct = self.res.engineering_strains * 100.0
        stresses = self.res.dimensional_stresses
        stress_unit = nom["stress_unit"]
        strain_sym = nom["strain_sym"]
        stress_sym = nom["stress_sym"]
        mod_sym = nom["mod_sym"]

        uts_val, uts_strain = self.res.ultimate_dimensional_strength
        e_mod, sigma_0 = self.res._elastic_fit(stresses)

        layout = [["stress_strain", "strain_energy"]]
        data = self.res.stability
        if data is not None:
            panels = []
            if np.isfinite(data[:, 2]).any():
                panels.append("min_hessian")
            if np.isfinite(data[:, 3:5]).any():
                panels.append("min_frequency")
            if panels:
                layout.append(panels if len(panels) == 2 else panels * 2)
                figsize = (figsize[0], 2 * figsize[1])
        fig, axes = plt.subplot_mosaic(
            layout, figsize=figsize, dpi=self.dpi, layout="constrained"
        )
        for name, axis in axes.items():
            property_axes(name, axis)
        ax1, ax2 = axes["stress_strain"], axes["strain_energy"]

        # ----------------------------------------------------------------------
        # Panel (a): Stress-Strain Constitutive Relation
        # ----------------------------------------------------------------------
        ax1.plot(
            strains_pct,
            stresses,
            color=LAYOUT_CONFIG["color_stress"],
            linewidth=2.2,
            marker="o",
            markersize=4.0,
            markerfacecolor=LAYOUT_CONFIG["color_stress_marker"],
            markeredgewidth=0.6,
            label=f"Loading ({self.res.tensile_axis.upper()})",
            zorder=3,
        )

        # Optional shaded mechanical toughness integral under the curve
        if shade_toughness:
            ax1.fill_between(
                strains_pct,
                0.0,
                stresses,
                color=LAYOUT_CONFIG["color_stress_marker"],
                alpha=0.08,
                zorder=1,
            )

        # Linear elastic regime regression line
        if e_mod > 1e-3 and self.res._has_initial_slope:
            fit_max_eps = min(
                0.035, float(np.max(self.res.engineering_strains) * 0.45)
            )
            eps_fit = np.linspace(0.0, fit_max_eps, 50)
            ax1.plot(
                eps_fit * 100.0,
                sigma_0 + e_mod * eps_fit,
                "--",
                color=LAYOUT_CONFIG["color_elastic_fit"],
                linewidth=1.6,
                label=f"Linear Fit (${mod_sym}$ = {e_mod:.1f} {stress_unit})",
                zorder=2,
            )

        # Annotate Peak Strength (UTS or Ideal Shear Strength)
        if uts_val > 0.0:
            uts_x = uts_strain * 100.0
            ax1.scatter(
                [uts_x],
                [uts_val],
                color=LAYOUT_CONFIG["color_uts_point"],
                s=70,
                zorder=4,
                edgecolors="black",
                linewidths=0.8,
            )

            if show_failure_line and not self.res._endpoint_maximum:
                ax1.axvline(
                    x=uts_x,
                    color=LAYOUT_CONFIG["color_uts_point"],
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.65,
                    zorder=2,
                )

            # Adaptive text offset to prevent clipping near right border
            x_max_plot = float(np.max(strains_pct)) * 1.04
            text_dx = x_max_plot * (-0.28 if uts_x > 0.72 * x_max_plot else 0.05)
            ha_align = "right" if uts_x > 0.72 * x_max_plot else "left"

            text_y = uts_val * (0.86 if self.res._endpoint_maximum else 1.10)
            suffix = "max" if nom["peak_title"] == "Sampled maximum" else "c"
            ax1.annotate(
                f"{nom['peak_title']}: {uts_val:.2f} {stress_unit}\n"
                f"(${strain_sym}_{{{suffix}}}$ = {uts_x:.1f}%)",
                xy=(uts_x, uts_val),
                xytext=(uts_x + text_dx, text_y),
                ha=ha_align,
                arrowprops=dict(
                    arrowstyle="->",
                    color=LAYOUT_CONFIG["color_uts_point"],
                    lw=1.2,
                ),
                fontsize=LAYOUT_CONFIG["annotation_fontsize"],
                fontweight="normal",
                color=LAYOUT_CONFIG["color_uts_text"],
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    fc=LAYOUT_CONFIG["color_uts_box_fc"],
                    ec=LAYOUT_CONFIG["color_uts_box_ec"],
                    lw=0.8,
                ),
                zorder=5,
            )

        # The first flagged sample need not coincide with the peak stress.
        first = self.res._first_unstable_sample
        if first is not None:
            x = 100.0 * first[1]
            color = LAYOUT_CONFIG["color_trans_1"]
            ax1.axvline(
                x, color=color, ls="--", lw=1.4, zorder=2,
                label=f"First sampled instability ({x:.2f}%)",
            )
            ax1.scatter(
                x, stresses[int(first[0])], s=54, facecolors="none",
                edgecolors=color, linewidths=1.5, zorder=5,
            )

        ax1.set_xlabel(
            f"{nom['strain_title']} ${strain_sym}$ (%)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax1.set_ylabel(
            f"Stress ${stress_sym}$ ({stress_unit})",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax1.set_title(
            "(a) Stress-Strain Constitutive Relation",
            fontsize=LAYOUT_CONFIG["title_fontsize"],
            pad=10,
        )
        ax1.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        end = float(np.max(strains_pct))
        ax1.set_xlim(-0.025 * end if first is not None else 0.0, 1.04 * end)
        ax1.set_ylim(
            bottom=min(0.0, float(np.min(stresses)) * 1.05),
            top=max(uts_val * (1.16 if self.res._endpoint_maximum else 1.30), 1.0),
        )
        ax1.grid(
            True,
            linestyle="--",
            linewidth=LAYOUT_CONFIG["grid_linewidth"],
            alpha=LAYOUT_CONFIG["grid_alpha"],
            zorder=1,
        )
        ax1.legend(
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=LAYOUT_CONFIG["legend_fontsize"],
            loc="lower right",
        )

        # ----------------------------------------------------------------------
        # Panel (b): Strain Energy Evolution & Transverse Poisson Contraction
        # ----------------------------------------------------------------------
        delta_e = self.res.energies - self.res.energies[0]
        num_atoms = self.res.structures[0].num_atoms if self.res.structures else 1
        delta_e_per_atom = delta_e / max(num_atoms, 1)

        color_e = LAYOUT_CONFIG["color_energy"]
        line_e = ax2.plot(
            strains_pct,
            delta_e_per_atom,
            color=color_e,
            linewidth=2.0,
            marker="s",
            markersize=3.2,
            label=r"$\Delta E$ (eV/atom)",
            zorder=3,
        )
        ax2.set_xlabel(
            f"{nom['strain_title']} ${strain_sym}$ (%)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax2.set_ylabel(
            r"Strain Energy $\Delta E$ (eV/atom)",
            color=color_e,
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax2.tick_params(
            axis="y", labelcolor=color_e, labelsize=LAYOUT_CONFIG["tick_fontsize"]
        )
        ax2.tick_params(axis="x", labelsize=LAYOUT_CONFIG["tick_fontsize"])
        ax2.set_xlim(left=0.0, right=float(np.max(strains_pct)) * 1.04)
        ax2.grid(
            True,
            linestyle="--",
            linewidth=LAYOUT_CONFIG["grid_linewidth"],
            alpha=LAYOUT_CONFIG["grid_alpha"],
        )

        combined_lines = list(line_e)

        has_transverse = (
            self.res.relax_transverse
            and not self.res.is_shear
            and len(self.res.transverse_strains) > 0
            and not np.allclose(self.res.transverse_strains, 0.0)
        )

        if has_transverse:
            ax2_twin = ax2.twinx()
            property_axes('poisson_contraction', ax2_twin)
            ax2_twin.set_xlabel(ax2.get_xlabel())
            color_t1 = LAYOUT_CONFIG["color_trans_1"]
            color_t2 = LAYOUT_CONFIG["color_trans_2"]

            if self.res.transverse_strains.ndim > 1:
                n_trans_cols = self.res.transverse_strains.shape[1]
                trans_1_pct = self.res.transverse_strains[:, 0] * 100.0
                lbl_1 = (
                    r"$\varepsilon_{\perp, 1}$ (Poisson)"
                    if n_trans_cols > 1
                    else r"$\varepsilon_{\perp}$ (Poisson)"
                )
                l_t1 = ax2_twin.plot(
                    strains_pct,
                    trans_1_pct,
                    "--",
                    color=color_t1,
                    linewidth=1.8,
                    label=lbl_1,
                    zorder=2,
                )
                combined_lines.extend(l_t1)

                # Plot second transverse axis if present (e.g., 3D uniaxial loading)
                if n_trans_cols >= 2 and not np.allclose(
                    self.res.transverse_strains[:, 1], 0.0
                ):
                    trans_2_pct = self.res.transverse_strains[:, 1] * 100.0
                    l_t2 = ax2_twin.plot(
                        strains_pct,
                        trans_2_pct,
                        "-.",
                        color=color_t2,
                        linewidth=1.6,
                        label=r"$\varepsilon_{\perp, 2}$ (Poisson)",
                        zorder=2,
                    )
                    combined_lines.extend(l_t2)
            else:
                trans_1_pct = self.res.transverse_strains * 100.0
                l_t1 = ax2_twin.plot(
                    strains_pct,
                    trans_1_pct,
                    "--",
                    color=color_t1,
                    linewidth=1.8,
                    label=r"$\varepsilon_{\perp}$ (Poisson)",
                    zorder=2,
                )
                combined_lines.extend(l_t1)

            ax2_twin.set_ylabel(
                r"Transverse Strain $\varepsilon_\perp$ (%)",
                color=color_t1,
                fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
            )
            ax2_twin.tick_params(
                axis="y",
                labelcolor=color_t1,
                labelsize=LAYOUT_CONFIG["tick_fontsize"],
            )
            ax2.set_title(
                "(b) Energy & Poisson Contraction",
                fontsize=LAYOUT_CONFIG["title_fontsize"],
                pad=10,
            )
        else:
            ax2.set_title(
                "(b) Strain Energy Evolution",
                fontsize=LAYOUT_CONFIG["title_fontsize"],
                pad=10,
            )

        # Render unified legend for Panel (b)
        labels_b = [h.get_label() for h in combined_lines]
        ax2.legend(
            combined_lines,
            labels_b,
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=LAYOUT_CONFIG["legend_fontsize"],
            loc="upper left",
        )

        if len(layout) > 1:
            self._draw_stability(axes, ax1.get_xlabel())

        out_path = Path(filename).expanduser().resolve()
        if self.plot_config['separate_figures']:
            ax2.set_title('Strain Energy Evolution')
            ax2.legend(loc='upper left')
            if 'ax2_twin' in locals():
                ax2_twin.set_title('Poisson Contraction')
                ax2_twin.legend(loc='best')
        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [TensilePlotter] Constitutive response plot saved to: '{out_path}'")

    # =========================================================================
    # 2. Standalone Single-Panel True vs. Engineering Stress-Strain Plot
    # =========================================================================
    def plot_true_vs_engineering(
        self,
        filename: Union[str, Path] = "tensile_true_vs_eng.pdf",
        figsize: Tuple[float, float] = LAYOUT_CONFIG["fig_size_single"],
    ) -> None:
        """
        Renders a standalone comparison between Engineering Stress-Strain and
        True (Logarithmic) Strain constitutive curves.
        """
        if len(self.res.engineering_strains) < 2:
            return

        self._apply_global_rcparams(self.dpi)
        nom = self._resolve_nomenclature()

        eng_pct = self.res.engineering_strains * 100.0
        true_pct = self.res.true_strains * 100.0
        stresses = self.res.dimensional_stresses

        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi, layout="constrained")

        ax.plot(
            eng_pct,
            stresses,
            color=LAYOUT_CONFIG["color_stress"],
            linewidth=2.2,
            marker="o",
            markersize=4.0,
            label=f"Engineering (${nom['strain_sym']}$)",
        )
        if not self.res.is_shear:
            ax.plot(
                true_pct,
                stresses,
                "--",
                color=LAYOUT_CONFIG["color_energy"],
                linewidth=2.0,
                label=r"Logarithmic True ($\varepsilon_{\mathrm{true}} = \ln(1+\varepsilon)$)",
            )

        ax.set_xlabel(
            f"Strain (%)", fontsize=LAYOUT_CONFIG["axis_label_fontsize"]
        )
        ax.set_ylabel(
            f"Stress ${nom['stress_sym']}$ ({nom['stress_unit']})",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax.set_title(
            f"Constitutive Curve ({self.res.tensile_axis.upper()})",
            fontsize=LAYOUT_CONFIG["title_fontsize"],
            pad=10,
        )
        ax.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        ax.grid(
            True,
            linestyle="--",
            linewidth=LAYOUT_CONFIG["grid_linewidth"],
            alpha=LAYOUT_CONFIG["grid_alpha"],
        )
        ax.legend(
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=LAYOUT_CONFIG["legend_fontsize"],
        )

        out_path = Path(filename).expanduser().resolve()
        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [TensilePlotter] True vs. Engineering plot saved to: '{out_path}'")


@configured_plot
def plot_tensile(
    result: TensileResult,
    filename: Union[str, Path] = "tensile_curve.pdf",
    **kwargs: Any,
) -> None:
    """Canonical functional wrapper for tensile/shear deformation plotting."""
    plotter = TensilePlotter(result)
    plotter.plot_deformation(filename=filename, **kwargs)


@configured_plot
def plot_deformation(
    result: TensileResult,
    filename: Union[str, Path] = "tensile_curve.pdf",
    **kwargs: Any,
) -> None:
    """Standard six-pack uniform visualization entry point."""
    plot_tensile(result, filename=filename, **kwargs)


__all__ = [
    "LAYOUT_CONFIG",
    "TensilePlotter",
    "plot_tensile",
    "plot_deformation",
]
