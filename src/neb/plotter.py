"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.plotter
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Centralized Publication Layout Configuration (LAYOUT_CONFIG):
   - Unifies typography (Arial / DejaVu Sans), high-resolution DPI (400), figure
     dimensions, and high-contrast publication color palettes into a top-level
     dictionary ready for external configuration overrides.

2. Dual-Mode Spline Visualization Pipeline with Overshoot Suppression:
   - 'hermite': Physical Cubic Hermite Spline utilizing analytical parallel forces
                dE/ds = -F_parallel, augmented with Fritsch-Carlson slope limiting
                and exact zero-slope saddle-point locking to prevent artificial
                inter-image oscillations.
   - 'pchip'  : Shape-preserving monotonic cubic interpolation (energy knots only).

3. Strict Monotonicity Guard (Numerical Stability):
   - Audits cumulative reaction coordinate increments Delta s.
   - Injects negligible positive numerical epsilon (1e-6 Å) when adjacent structures
     are identical or round-off creates Delta s <= 0, preventing SciPy spline crashes.

4. True Physical Force Convergence Auditing in Summary Plots:
   - Displays true convergence forces (|F_perp| for regular images, |F_CI| for the
     climbing image) against the fmax threshold line in `plot_summary()`, alongside
     optional background bars for total spring-coupled forces.

Mathematical & Physical Formulations:
=====================================
1. Active-Subspace Force-Hermite Spline Tangent:
   dE/ds |_k = - (M (*) F_k^true) . tau_hat_k
   dE/ds |_IS = 0.0,  dE/ds |_FS = 0.0,  dE/ds |_TS = 0.0
2. Monotonicity Enforcement:
   s_{k+1} = max(s_{k+1}, s_k + 1e-6)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

if TYPE_CHECKING:
    from canvas.neb.result import NEBResult


# ==============================================================================
# CENTRALIZED PUBLICATION LAYOUT & STYLE CONFIGURATION
# ==============================================================================
LAYOUT_CONFIG: Dict[str, Any] = {
    "font_family": "sans-serif",
    "font_sans_serif": ["Arial", "DejaVu Sans"],
    "dpi": 400,
    "fig_size_mep": (7.5, 5.0),
    "fig_size_summary": (7.5, 7.2),
    "title_fontsize": 11.5,
    "axis_label_fontsize": 11.0,
    "tick_fontsize": 9.5,
    "legend_fontsize": 9.0,
    "badge_fontsize": 9.5,

    # Publication Color Palette
    "color_curve": "#104E8B",           # Deep Prussian Blue
    "color_ts": "#D9531E",              # Vermilion Orange-Red
    "color_intermediate": "#0072BD",    # Cerulean Blue
    "color_endpoints": "#222222",       # Charcoal Black
    "color_force_conv": "#2B5B84",      # Slate Blue (True |F_perp| convergence bars)
    "color_force_proj": "#CBD5E1",      # Light Cool Gray (Total |F_proj| background bars)
    "color_tol_line": "#DC2626",        # Crimson Red
    "grid_alpha": 0.55,
    "grid_linewidth": 0.50,
}


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class NEBPlotter:
    """
    Renders publication-grade Minimum Energy Path (MEP) curves and multi-panel
    force convergence diagnostic diagrams.
    """

    def __init__(
        self,
        result: NEBResult,
        dpi: int = LAYOUT_CONFIG["dpi"],
    ) -> None:
        self.res = result
        self.dpi = int(dpi)

    @staticmethod
    def _apply_global_rcparams(dpi: int) -> None:
        """Applies standardized Matplotlib typography and rendering parameters."""
        mpl.rcParams["font.family"] = LAYOUT_CONFIG["font_family"]
        mpl.rcParams["font.sans-serif"] = LAYOUT_CONFIG["font_sans_serif"]
        mpl.rcParams["axes.unicode_minus"] = False
        mpl.rcParams["figure.dpi"] = dpi

    def _sanitize_reaction_coordinates(self, dists: np.ndarray) -> np.ndarray:
        """
        Enforces strict monotonic increase on reaction coordinate knots to prevent
        SciPy CubicHermiteSpline / PchipInterpolator singularities.
        """
        s_clean = np.asarray(dists, dtype=np.float64).copy()
        for i in range(1, len(s_clean)):
            if s_clean[i] <= s_clean[i - 1]:
                s_clean[i] = s_clean[i - 1] + 1e-6
        return s_clean

    def _compute_path_derivatives(self, s_safe: np.ndarray, rel_e: np.ndarray) -> np.ndarray:
        """
        Evaluates analytical energy gradient dE/ds = -F_parallel at each image
        within the active selective dynamics subspace, applying saddle-point
        zero-slope locking and Fritsch-Carlson slope bounding to prevent artificial
        Hermite spline overshoot.
        """
        num_images = len(rel_e)
        dydx = np.zeros(num_images, dtype=np.float64)

        dydx[0] = 0.0
        dydx[-1] = 0.0

        has_forces = hasattr(self.res, "true_forces") and bool(self.res.true_forces)
        has_tangents = hasattr(self.res, "tangents") and bool(self.res.tangents)
        pchip_deriv = PchipInterpolator(s_safe, rel_e).derivative()(s_safe)

        if has_forces and has_tangents and len(self.res.true_forces) == num_images:
            for k in range(1, num_images - 1):
                f_k = np.asarray(self.res.true_forces[k], dtype=np.float64).copy()
                if (
                    k < len(self.res.path_structures)
                    and self.res.path_structures[k].selective_mask is not None
                ):
                    f_k = np.where(self.res.path_structures[k].selective_mask, f_k, 0.0)

                tau_k = (
                    np.asarray(self.res.tangents[k], dtype=np.float64)
                    if len(self.res.tangents) == num_images
                    else np.asarray(self.res.tangents[k - 1], dtype=np.float64)
                )
                if (
                    k < len(self.res.path_structures)
                    and self.res.path_structures[k].selective_mask is not None
                ):
                    tau_k = np.where(self.res.path_structures[k].selective_mask, tau_k, 0.0)

                norm_tau = float(np.linalg.norm(tau_k))
                if norm_tau > 1e-12:
                    tau_hat = tau_k / norm_tau
                    raw_slope = -float(np.sum(f_k * tau_hat))
                else:
                    raw_slope = float(pchip_deriv[k])

                if self.res.enthalpy_slopes is not None:
                    raw_slope = self.res.enthalpy_slopes[k - 1]

                # Secant slopes on left and right intervals
                sec_left = (rel_e[k] - rel_e[k - 1]) / max(s_safe[k] - s_safe[k - 1], 1e-6)
                sec_right = (rel_e[k + 1] - rel_e[k]) / max(s_safe[k + 1] - s_safe[k], 1e-6)

                # If image k is a local extremum, damp derivative to prevent double-hump overshoot
                if sec_left * sec_right <= 0.0:
                    max_bound = 1.5 * max(abs(sec_left), abs(sec_right))
                    dydx[k] = float(np.clip(raw_slope, -max_bound, max_bound))
                else:
                    # Monotonic segment: bound slope within 3x of local secant magnitude
                    max_sec = 3.0 * max(abs(sec_left), abs(sec_right))
                    if raw_slope * sec_left < 0.0:
                        dydx[k] = float(pchip_deriv[k])
                    else:
                        dydx[k] = float(np.clip(raw_slope, -max_sec, max_sec))
        else:
            dydx = pchip_deriv.copy()
            dydx[0] = 0.0
            dydx[-1] = 0.0

        # Strictly lock zero stationary slope at the interior Transition State peak
        ci_idx = getattr(self.res, "climbing_index", -1)
        if 0 < ci_idx < num_images - 1:
            if rel_e[ci_idx] >= rel_e[ci_idx - 1] and rel_e[ci_idx] >= rel_e[ci_idx + 1]:
                dydx[ci_idx] = 0.0

        return dydx

    def _interpolate_path(
        self,
        dists: np.ndarray,
        rel_e: np.ndarray,
        method: str = "hermite",
        num_dense: int = 400,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Builds a continuous interpolated MEP curve based on the selected spline method
        with monotonicity and overshoot protection.
        """
        s_safe = self._sanitize_reaction_coordinates(dists)
        dists_dense = np.linspace(s_safe[0], s_safe[-1], num_dense)
        method_clean = str(method).strip().lower()

        if method_clean == "hermite":
            dydx = self._compute_path_derivatives(s_safe, rel_e)
            spline = CubicHermiteSpline(s_safe, rel_e, dydx=dydx)
            label = "MEP (Force-Hermite)"
        elif method_clean == "pchip":
            spline = PchipInterpolator(s_safe, rel_e)
            label = "MEP (PCHIP Spline)"
        else:
            raise ValueError(
                f"[NEBPlotter] Unsupported spline method: '{method}'. Choose 'hermite' or 'pchip'."
            )

        return dists_dense, spline(dists_dense), label

    def _mark_candidates(self, ax, distances, profile, color):
        """Mark sampled maxima without implying Hessian certification."""
        peaks = self.res.saddle_candidates
        if peaks:
            ids = [p["image"] for p in peaks]
            ax.scatter(distances[ids], profile[ids], color=color, marker="^",
                       s=110, edgecolors="black", linewidths=0.8, zorder=5,
                       label="Path peaks (" + ", ".join(map(str, ids)) + ")")

    def plot_mep(
        self,
        filename: Union[str, Path] = "neb_mep.pdf",
        spline_method: str = "hermite",
        figsize: Tuple[float, float] = LAYOUT_CONFIG["fig_size_mep"],
        color_curve: str = LAYOUT_CONFIG["color_curve"],
        color_ts: str = LAYOUT_CONFIG["color_ts"],
        color_intermediate: str = LAYOUT_CONFIG["color_intermediate"],
        color_endpoints: str = LAYOUT_CONFIG["color_endpoints"],
        shade_barrier: bool = True,
    ) -> None:
        """
        Renders a publication-grade Minimum Energy Path (MEP) profile with
        selectable spline interpolation, saddle-point highlighting, and energetic badge.
        """
        self._apply_global_rcparams(self.dpi)

        dists = np.asarray(self.res.reaction_coordinates, dtype=np.float64)
        use_h = self.res.enthalpies is not None
        profile = self.res.enthalpies if use_h else self.res.energies
        rel_e = np.asarray(profile, dtype=np.float64) - profile[0]
        num_images = len(dists)

        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi, layout="constrained")

        if num_images >= 3:
            d_dense, e_dense, curve_label = self._interpolate_path(
                dists, rel_e, method=spline_method
            )
            ax.plot(
                d_dense, e_dense, color=color_curve, lw=2.3, label=curve_label, zorder=2
            )
            if shade_barrier:
                ax.fill_between(
                    d_dense,
                    0.0,
                    e_dense,
                    where=(e_dense >= 0.0),
                    color=color_intermediate,
                    alpha=0.07,
                    zorder=1,
                )
        else:
            ax.plot(dists, rel_e, color=color_curve, lw=2.0, zorder=2)

        # Render discrete image knots
        ax.scatter(
            [dists[0], dists[-1]],
            [rel_e[0], rel_e[-1]],
            color=color_endpoints,
            s=85,
            zorder=4,
            edgecolors="white",
            linewidths=0.8,
            label="Endpoints (IS / FS)",
        )
        ci_idx = getattr(self.res, "climbing_index", -1)
        inter_idx = [i for i in range(1, num_images - 1) if i != ci_idx]
        if inter_idx:
            ax.scatter(
                dists[inter_idx],
                rel_e[inter_idx],
                color=color_intermediate,
                s=65,
                zorder=3,
                edgecolors="white",
                linewidths=0.7,
                label="Intermediate Images",
            )

        if getattr(self.res, "saddle_candidates", None) is not None:
            self._mark_candidates(ax, dists, rel_e, color_ts)
        elif 0 < ci_idx < num_images - 1:
            ax.scatter(
                [dists[ci_idx]],
                [rel_e[ci_idx]],
                color=color_ts,
                s=135,
                marker="^",
                zorder=5,
                edgecolors="black",
                linewidths=0.8,
                label=f"Transition State (#{ci_idx})",
            )

        metrics_text = (
            f"$E_a^{{\\mathrm{{f}}}} = {self.res.forward_barrier:.3f}$ eV\n"
            f"$E_a^{{\\mathrm{{r}}}} = {self.res.reverse_barrier:.3f}$ eV\n"
            f"$\\Delta E_{{\\mathrm{{rxn}}}} = {self.res.reaction_energy:.3f}$ eV"
        )
        if use_h:
            metrics_text = (
                f"Forward ΔH = {max(rel_e):.3f} eV\n"
                f"Reverse ΔH = {max(rel_e) - rel_e[-1]:.3f} eV\n"
                f"Reaction ΔH = {rel_e[-1]:.3f} eV"
            )
        ax.text(
            0.03,
            0.95,
            metrics_text,
            transform=ax.transAxes,
            fontsize=LAYOUT_CONFIG["badge_fontsize"],
            verticalalignment="top",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1",
                alpha=0.92,
            ),
            zorder=6,
        )

        ax.axhline(0.0, color="#64748B", linestyle=":", lw=0.9, zorder=1)
        ax.set_xlabel(
            r"Reaction Coordinate $s$ ($\mathrm{\AA}$)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax.set_ylabel(
            r"Relative Enthalpy $\Delta H$ (eV)" if use_h else
            r"Relative Energy $\Delta E$ (eV)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax.set_title(
            "Minimum Enthalpy Path" if use_h else "Minimum Energy Path (MEP) Profile",
            fontsize=LAYOUT_CONFIG["title_fontsize"],
            pad=10,
        )
        ax.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        ax.grid(
            True,
            linestyle="--",
            lw=LAYOUT_CONFIG["grid_linewidth"],
            alpha=LAYOUT_CONFIG["grid_alpha"],
            zorder=1,
        )
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=LAYOUT_CONFIG["legend_fontsize"],
        )

        out_path = Path(filename).expanduser().resolve()
        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [NEBPlotter] MEP ({spline_method}) saved to: '{out_path}'")

    def plot_summary(
        self,
        filename: Union[str, Path] = "NEB_Summary.pdf",
        spline_method: str = "hermite",
        figsize: Tuple[float, float] = LAYOUT_CONFIG["fig_size_summary"],
    ) -> None:
        """
        Dual-panel publication diagnostic plot:
          - Top panel   : Minimum Energy Path (MEP) with chosen spline curve.
          - Bottom panel: True physical convergence force (|F_perp| / |F_CI|) per image
                          compared against the fmax tolerance threshold.
        """
        self._apply_global_rcparams(self.dpi)

        dists = np.asarray(self.res.reaction_coordinates, dtype=np.float64)
        use_h = self.res.enthalpies is not None
        profile = self.res.enthalpies if use_h else self.res.energies
        rel_e = np.asarray(profile, dtype=np.float64) - profile[0]
        num_images = len(dists)

        conv_forces = self.res.get_max_convergence_force_per_image()
        proj_forces = self.res.get_max_projected_force_per_image()

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, dpi=self.dpi, layout="constrained"
        )

        # ----------------------------------------------------------------------
        # 1. Top Panel: Minimum Energy Path Profile
        # ----------------------------------------------------------------------
        property_axes('energy_path', ax1)
        property_axes('force_path', ax2)
        if num_images >= 3:
            d_dense, e_dense, label = self._interpolate_path(
                dists, rel_e, method=spline_method
            )
            ax1.plot(
                d_dense,
                e_dense,
                color=LAYOUT_CONFIG["color_curve"],
                lw=2.2,
                label=label,
                zorder=2,
            )
        else:
            ax1.plot(
                dists,
                rel_e,
                color=LAYOUT_CONFIG["color_curve"],
                lw=2.0,
                label="MEP",
                zorder=2,
            )

        ax1.scatter(
            dists,
            rel_e,
            color=LAYOUT_CONFIG["color_intermediate"],
            s=55,
            zorder=3,
            edgecolors="white",
            linewidths=0.7,
        )
        ci_idx = getattr(self.res, "climbing_index", -1)
        if getattr(self.res, "saddle_candidates", None) is not None:
            self._mark_candidates(ax1, dists, rel_e, LAYOUT_CONFIG["color_ts"])
        elif 0 < ci_idx < num_images - 1:
            ax1.scatter(
                [dists[ci_idx]],
                [rel_e[ci_idx]],
                color=LAYOUT_CONFIG["color_ts"],
                s=125,
                marker="^",
                zorder=4,
                edgecolors="black",
                linewidths=0.8,
                label=f"Peak (#{ci_idx})" if use_h else f"TS (#{ci_idx}, $E_a^f={self.res.forward_barrier:.3f}$ eV)",
            )
        ax1.axhline(0.0, color="#64748B", linestyle=":", lw=0.8, zorder=1)
        ax1.set_ylabel(
            r"Relative Enthalpy $\Delta H$ (eV)" if use_h else
            r"Relative Energy $\Delta E$ (eV)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax1.set_title(
            "(a) Minimum Enthalpy Path" if use_h else "(a) Minimum Energy Path & Transition State",
            fontsize=LAYOUT_CONFIG["title_fontsize"],
            pad=8,
        )
        ax1.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        ax1.grid(
            True,
            linestyle="--",
            lw=LAYOUT_CONFIG["grid_linewidth"],
            alpha=LAYOUT_CONFIG["grid_alpha"],
        )
        ax1.legend(
            loc="upper right",
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=LAYOUT_CONFIG["legend_fontsize"],
        )

        # ----------------------------------------------------------------------
        # 2. Bottom Panel: Force Convergence per Image
        # ----------------------------------------------------------------------
        span_s = max(float(dists[-1] - dists[0]), 1e-3)
        bar_width = 0.22 * (span_s / max(num_images, 1))

        # Background bar: Total projected force (including spring component)
        ax2.bar(
            dists,
            proj_forces,
            width=bar_width * 1.25,
            color=LAYOUT_CONFIG["color_force_proj"],
            alpha=0.65,
            label=r"$\vert{}F_{\mathrm{NEB}}\vert{}^{\max}$ (with springs)",
            zorder=2,
        )
        # Foreground bar: True physical convergence force (|F_perp| or |F_CI|)
        ax2.bar(
            dists,
            conv_forces,
            width=bar_width * 0.85,
            color=LAYOUT_CONFIG["color_force_conv"],
            alpha=0.92,
            label=r"$\vert{}F_{\perp}\vert{}^{\max}$ (convergence metric)",
            zorder=3,
        )
        ax2.axhline(
            self.res.fmax,
            color=LAYOUT_CONFIG["color_tol_line"],
            linestyle="--",
            lw=1.3,
            label=f"Tol = {self.res.fmax:.3f} eV/Å",
            zorder=4,
        )
        ax2.set_xlabel(
            r"Reaction Coordinate $s$ ($\mathrm{\AA}$)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax2.set_ylabel(
            r"Max Residual Force (eV/$\mathrm{\AA}$)",
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
        )
        ax2.set_title(
            "(b) Per-Image Residual Force Convergence Audit",
            fontsize=LAYOUT_CONFIG["title_fontsize"],
            pad=8,
        )
        ax2.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        ax2.grid(
            True,
            linestyle="--",
            lw=LAYOUT_CONFIG["grid_linewidth"],
            alpha=LAYOUT_CONFIG["grid_alpha"],
            zorder=1,
        )
        ax2.legend(
            loc="upper right",
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=LAYOUT_CONFIG["legend_fontsize"],
        )

        out_path = Path(filename).expanduser().resolve()
        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [NEBPlotter] Summary plot saved to: '{out_path}'")


@configured_plot
def plot_mep(
    result: NEBResult,
    filename: Union[str, Path] = "neb_mep.pdf",
    **kwargs: Any,
) -> None:
    """Canonical functional wrapper for MEP curve plotting."""
    plotter = NEBPlotter(result)
    plotter.plot_mep(filename=filename, **kwargs)


@configured_plot
def plot_neb(
    result: NEBResult,
    filename: Union[str, Path] = "neb_mep.pdf",
    **kwargs: Any,
) -> None:
    """Standard six-pack uniform visualization entrypoint."""
    plot_mep(result, filename=filename, **kwargs)


__all__ = [
    "LAYOUT_CONFIG",
    "NEBPlotter",
    "plot_mep",
    "plot_neb",
    "plot_kinetics",
]


@configured_plot
def plot_kinetics(report, prefix, *, plot_config=None):
    """Plot verified steps from a segments/curvature archive, one property per file.

    Frequencies use signed THz. Log rates avoid dropping transitions whose
    exponentials underflow. No interpolation between stationary points.
    """
    from canvas.constants import PLANCK_CONSTANT_EV_S

    if report["status"] != "verified":
        raise ValueError("Only verified stationary points support kinetic plots")
    peaks = report["steps"]
    groups = {"barriers": ("Step", "Barrier (eV)", [])}
    for direction in ("forward", "reverse"):
        groups["barriers"][2].append((
            np.arange(1, len(peaks)+1), [p[direction+"_eV"] for p in peaks], direction))
    for i, peak in enumerate(peaks, 1):
        if peak.get("rates"):
            group = groups.setdefault("rates", ("Temperature (K)", "ln(k / s⁻¹)", []))
            for d in ("forward", "reverse"):
                group[2].append(([r["temperature_K"] for r in peak["rates"]],
                                 [r[d+"_log_rate"] for r in peak["rates"]], f"{i} {d}"))
    for point in report["points"]:
        if "stable_quanta_eV" not in point:
            continue
        quanta = list(point["stable_quanta_eV"])
        if "imaginary_quantum_abs_eV" in point:
            quanta.insert(0, -point["imaginary_quantum_abs_eV"])
        freq = np.asarray(quanta)/(PLANCK_CONSTANT_EV_S*1e12)
        group = groups.setdefault("frequencies", ("Mode", "Frequency (THz)", []))
        group[2].append((np.arange(1, len(freq)+1), freq, f"Image {point['image']}"))
    paths = []
    for name, (x_label, y_label, curves) in groups.items():
        fig, ax = plt.subplots(layout="constrained")
        try:
            for x, y, label in curves:
                ax.plot(x, y, "o-", label=label)
            ax.set(xlabel=x_label, ylabel=y_label)
            ax.legend()
            paths.append(save_plot(fig, f"{prefix}_{name}.pdf"))
        finally:
            plt.close(fig)
    return paths
