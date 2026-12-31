"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.gsfe.plotter
Author: CANVAS Core Development Team

ARCHITECTURAL SPECIFICATIONS & VISUAL STYLING ENGINE:
=====================================================
1. SlidingKit Aesthetic & Geometric Engine Alignment:
   - Borderless Crystal Geometry: Disables standard rectangular axes (ax.axis("off"))
     and enforces metric aspect ratio invariance (ax.axis("equal")).
   - Minimalist Unit Cell Framing: Overlays thin white/slate dashed boundaries
     outlining the 1x1 primitive cell or m x n periodic supercell manifold.
   - Angled In-Plane Coordinate Labels: Projects rotated text labels strictly along
     the physical directions of in-plane lattice vectors a and b.

2. Geometrically Compressed Colorbar Architecture (_attach_colorbar):
   - Decoupled from Matplotlib default colorbar resizing; uses independent axis
     geometric positioning (add_axes) to compress height to 45% (shrink=0.45)
     and width fraction to 0.040, vertically centering the bar on the right margin.

3. High-Fidelity Pseudocolor & Contour Rendering:
   - Employs continuous Gouraud shading (shading="gouraud") on dense 2D FFT
     interpolated potential energy manifolds.
   - Enforces controllable contour level arrays with subtle dark lines.
   - Defaults colormap palette strictly to SlidingKit publication standard ('jet').

4. Metric-Preserving Interlayer Shear Stress Quivers:
   - Renders 2D restoring shear stress vector fields with absolute linear arrow
     scaling (no artificial vector normalization), coloring arrows by magnitude
     tau(r) in GPa.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plot,
    configured_plotter,
    save_plot,
)

from canvas.gsfe.mep import GSFEMEPSolver

if TYPE_CHECKING:
    from canvas.gsfe.result import GSFEResult


# ==============================================================================
# CENTRALIZED PUBLICATION LAYOUT & GEOMETRY CONSTANTS (SlidingKit)
# ==============================================================================
LAYOUT_CONFIG: Dict[str, Any] = {
    "font_family": "sans-serif",
    "font_sans_serif": ["Arial", "DejaVu Sans"],
    "dpi": 400,
    "fig_size_surface": [5.00, 4.00],
    "fig_size_vector": [6.20, 4.80],
    "axis_label_fontsize": 13.0,
    "tick_fontsize": 10.0,

    # Standard Geometrically Compressed Colorbar Sizing
    "cbar_orientation": "vertical",
    "cbar_shrink": 0.45,
    "cbar_width_fraction": 0.040,
    "cbar_pad": 0.06,
    "cbar_ticks_num": 5,

    # Borderless Unit Cell Styling
    "show_boundary": True,
    "boundary_linestyle": "--",
    "boundary_linewidth": 1.2,
    "boundary_color_surface": "white",
    "boundary_color_quiver": "#64748b",
    "contour_linewidth": 0.60,
    "contour_color": "#222222",
    "contour_alpha": 0.55,

    # In-Plane Axis Directional Notation
    "label_a": r"Sliding along $\mathbf{a}$ direction",
    "label_b": r"Sliding along $\mathbf{b}$ direction",
}


@configured_plotter
class GSFEPlotter:
    """
    Dedicated publication-grade visualization renderer for 1D slip paths,
    2D continuous gamma-surfaces with MEP, interlayer breathing corrugations,
    and restoring shear stress vector fields.
    """

    def __init__(self, result: GSFEResult, dpi: int = 400) -> None:
        """
        Initializes the GSFE visualization renderer.

        Parameters
        ----------
        result : GSFEResult
            Container storing evaluated energy, stress, and structural snapshots.
        dpi : int, default=400
            Rasterization and export resolution.
        """
        self.res = result
        self.dpi = dpi

    # =========================================================================
    # 1. Geometric Utility: Compressed Colorbar Attachment
    # =========================================================================
    @staticmethod
    def _attach_colorbar(
        fig: mpl.figure.Figure,
        ax: mpl.axes.Axes,
        mappable: mpl.cm.ScalarMappable,
        vmin: float,
        vmax: float,
        label: str,
        precision: int = 2,
        custom_ticks: Optional[List[float]] = None,
        shrink: float = 0.45,
        width_fraction: float = 0.040,
        pad: float = 0.06,
        num_ticks: int = 5,
        use_sci: bool = False,
    ) -> mpl.colorbar.Colorbar:
        """
        Attaches a geometrically compressed, vertically centered colorbar
        independent of Matplotlib's default aspect stretching.

        Parameters
        ----------
        fig : mpl.figure.Figure
            Active figure canvas.
        ax : mpl.axes.Axes
            Primary coordinate axes.
        mappable : mpl.cm.ScalarMappable
            Colormap mappable artist (contourf, pcolormesh, or quiver).
        vmin : float
            Lower color scale bound.
        vmax : float
            Upper color scale bound.
        label : str
            Descriptive colorbar title with physical units.
        precision : int, default=2
            Decimal precision formatting.
        custom_ticks : Optional[List[float]], default=None
            Explicit tick value intervals.
        shrink : float, default=0.45
            Fractional vertical height compression factor.
        width_fraction : float, default=0.040
            Relative bar width fraction.
        pad : float, default=0.06
            Horizontal clearance from primary plot boundary.
        num_ticks : int, default=5
            Number of linear ticks when custom_ticks is None.
        use_sci : bool, default=False
            Whether to format tick labels with scientific exponential notation.

        Returns
        -------
        mpl.colorbar.Colorbar
            Positioned and styled colorbar instance.
        """
        pos = ax.get_position()
        cbar_h = pos.height * shrink
        cbar_w = pos.width * width_fraction
        cbar_x = pos.x1 + pad
        cbar_y = pos.y0 + (pos.height - cbar_h) * 0.5

        cax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h])
        ticks = (
            custom_ticks
            if custom_ticks is not None
            else np.linspace(vmin, vmax, num_ticks, endpoint=True)
        )
        fmt_str = f"%.{precision}e" if use_sci else f"%.{precision}f"

        cbar = add_colorbar(fig, mappable, cax=cax, ticks=ticks, orientation="vertical", format=fmt_str)
        cbar.ax.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        cbar.set_label(label, fontsize=LAYOUT_CONFIG["axis_label_fontsize"])
        return cbar

    # =========================================================================
    # 2. Geometric Utility: Angled Lattice Orientation Annotations
    # =========================================================================
    @staticmethod
    def _draw_angled_lattice_labels(
        ax: mpl.axes.Axes,
        lat2d: np.ndarray,
        m_sc: int = 1,
        n_sc: int = 1,
    ) -> None:
        """
        Draws rotated textual annotations aligned along the projected in-plane
        lattice vectors a and b at the exterior boundary of the unit cell / supercell.
        """
        a1_super = lat2d[0] * float(m_sc)
        a2_super = lat2d[1] * float(n_sc)

        mid_a = 0.5 * a1_super
        mid_b = 0.5 * a2_super

        angle_a = float(np.degrees(np.arctan2(a1_super[1], a1_super[0])))
        angle_b = float(np.degrees(np.arctan2(a2_super[1], a2_super[0])))

        norm_a1 = max(float(np.linalg.norm(a1_super)), 1e-6)
        norm_a2 = max(float(np.linalg.norm(a2_super)), 1e-6)

        # Outward normal offsets
        offset_a = np.array([-a1_super[1], a1_super[0]]) / norm_a1 * (0.16 * norm_a2)
        offset_b = np.array([-a2_super[1], a2_super[0]]) / norm_a2 * (0.16 * norm_a1)

        if np.dot(offset_a, a2_super) > 0:
            offset_a = -offset_a
        if np.dot(offset_b, a1_super) > 0:
            offset_b = -offset_b

        ax.text(
            mid_a[0] + offset_a[0],
            mid_a[1] + offset_a[1],
            LAYOUT_CONFIG["label_a"],
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
            ha="center",
            va="center",
            rotation=angle_a,
        )
        ax.text(
            mid_b[0] + offset_b[0],
            mid_b[1] + offset_b[1],
            LAYOUT_CONFIG["label_b"],
            fontsize=LAYOUT_CONFIG["axis_label_fontsize"],
            ha="center",
            va="center",
            rotation=angle_b,
        )

    # =========================================================================
    # 3. Primary Plot Dispatcher
    # =========================================================================
    def plot(
        self,
        filename: Union[str, Path] = "gsfe_curve.pdf",
        mep_output: Optional[Union[str, Path]] = None,
        tile: Tuple[int, int] = (2, 2),
        start_frac: Optional[Tuple[float, float]] = None,
        end_frac: Optional[Tuple[float, float]] = None,
        fine_factor: int = 8,
        n_mep_points: int = 80,
        show_contours: bool = True,
        num_contourf_levels: int = 5,
        color_map: str = "jet",
        **kwargs: Any,
    ) -> None:
        """
        Master plotting entrypoint delegating to 1D path curves or 2D Cartesian
        Gouraud potential surfaces conforming to SlidingKit visual guidelines.

        Parameters
        ----------
        filename : Union[str, Path], default="gsfe_curve.pdf"
            Destination figure filename (.pdf, .png, .svg).
        mep_output : Optional[Union[str, Path]], default=None
            Destination ASCII coordinates file for the relaxed minimum energy path.
        tile : Tuple[int, int], default=(2, 2)
            Supercell tiling factors [m, n] across periodic slip boundaries.
        start_frac : Optional[Tuple[float, float]], default=None
            Initial fractional endpoint for MEP string relaxation.
        end_frac : Optional[Tuple[float, float]], default=None
            Final fractional endpoint for MEP string relaxation.
        fine_factor : int, default=8
            Interpolation refinement multiplier for MEP calculation.
        n_mep_points : int, default=80
            Number of discrete string nodes discretizing the slip path.
        show_contours : bool, default=True
            Overlay discrete contour lines on top of the continuous surface.
        num_contourf_levels : int, default=5
            Number of discrete contour levels (0 suppresses contours).
        color_map : str, default='jet'
            Matplotlib colormap conforming strictly to SlidingKit standards.
        **kwargs : Any
            Dynamic keyword argument overrides.
        """
        out_file = str(Path(filename).expanduser().resolve())
        mep_file = str(Path(mep_output).expanduser().resolve()) if mep_output else None

        # Resolve colormap aliases
        effective_cmap = kwargs.get("cmap", color_map)
        effective_tile = kwargs.get("plot_tile", tile)
        effective_show_contour = kwargs.get("show_contour", show_contours)
        effective_levels = kwargs.get("contour_levels", num_contourf_levels)

        if self.res.calc_mode == "path" or self.res.grid_shape is None:
            self._plot_1d_path(out_file)
            return

        self._plot_2d_cartesian(
            filename=out_file,
            mep_output=mep_file,
            tile=effective_tile,
            start_frac=start_frac,
            end_frac=end_frac,
            fine_factor=fine_factor,
            n_mep_points=n_mep_points,
            show_contours=effective_show_contour,
            num_contour_levels=effective_levels,
            color_map=effective_cmap,
        )

        if self.res.polarization_pc_m is not None:
            self._plot_polarization(Path(out_file), effective_tile, effective_cmap)

        # Automatically export shear stress quiver plot if stress tensors are populated
        if self.res.shear_stress_x is not None and self.res.shear_stress_y is not None:
            stress_file = str(Path(out_file).with_name((
                f'{Path(out_file).stem}'
                '_shear_stress.pdf'
            )))
            self.plot_shear_stress_quiver(filename=stress_file, tile=effective_tile, color_map=effective_cmap)

        # Automatically export corrugation map if breathing corrugation is enabled
        if self.res.corrugation_dz is not None and np.ptp(self.res.corrugation_dz) > 1e-4:
            dz_file = str(Path(out_file).with_name((
                f'{Path(out_file).stem}'
                '_corrugation_dz.pdf'
            )))
            self.plot_corrugation(filename=dz_file, tile=effective_tile, color_map=effective_cmap)

    # =========================================================================
    # 4. Mode 1: 1D Linear Slip Path Profile
    # =========================================================================
    def _plot_polarization(self, filename, tile, color_map):
        """Plot signed Cartesian components on the periodic slip lattice."""
        from canvas.gsfe.stress import fft_interpolate_2d

        basis = self.res._slip_lattice_2d()
        shape = self.res.interp_grid_shape or self.res.grid_shape
        coords = [np.arange(n * size + 1) / n for n, size in zip(shape, tile)]
        uv = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1)
        x, y = np.moveaxis(uv @ basis, -1, 0)
        labels = ["xyz"[i] for i in self.res.slip_axes]
        normal = self.res.normal_axis
        for component in ("x", "y", "z", "_vector"):
            index = normal if component == "_vector" else "xyz".index(component)
            values = self.res.polarization_pc_m[:, index].reshape(self.res.grid_shape)
            if shape != self.res.grid_shape:
                values = fft_interpolate_2d(values, *shape)
            # Close the right and top edges without counting periodic images.
            grid = np.pad(np.tile(values, tile), ((0, 1), (0, 1)), mode="wrap")
            scale = max(float(np.max(np.abs(grid))), 1e-12)
            fig, ax = plt.subplots(figsize=LAYOUT_CONFIG["fig_size_surface"])
            try:
                ps = ax.pcolormesh(
                    x, y, grid, shading="gouraud", rasterized=True,
                    cmap=color_map, vmin=-scale, vmax=scale,
                )
                if component == "_vector":
                    self._draw_sheet_vectors(ax, tile, basis)
                add_colorbar(
                    fig, ps, ax=ax, label=f"$P_{'xyz'[index]}$ (pC/m)", shrink=0.55
                )
                ax.set(
                    xlabel=f"Shift along {labels[0]} (Å)",
                    ylabel=f"Shift along {labels[1]} (Å)",
                    aspect="equal",
                )
                name = filename.with_name(f"{filename.stem}_p{component}.pdf")
                save_plot(fig, name, dpi=self.dpi, bbox_inches="tight")
            finally:
                plt.close(fig)

    def _draw_sheet_vectors(self, ax, tile, basis):
        """Draw measured in-plane components with one common length scale."""
        shape = self.res.grid_shape
        vectors = self.res.polarization_pc_m[:, list(self.res.slip_axes)]
        length = np.linalg.norm(vectors, axis=1).max()
        if length == 0:
            return
        spacing = min(np.linalg.norm(basis, axis=1) / shape)
        offsets = np.array(list(np.ndindex(*tile))) @ basis
        xy = (self.res.disp_cartesian[None, :, :] + offsets[:, None, :]).reshape(-1, 2)
        arrows = ax.quiver(
            *xy.T, *np.tile(vectors, (len(offsets), 1)).T,
            angles="xy", scale_units="xy", scale=length / (0.65 * spacing),
            color="black", pivot="mid", width=0.005, minlength=0,
        )
        limits_xy = ((ax.get_xlim(), ax.set_xlim), (ax.get_ylim(), ax.set_ylim))
        for limits, setter in limits_xy:
            setter(limits[0] - spacing * 0.4, limits[1] + spacing * 0.4)
        key = ax.quiverkey(
            arrows, 0.84, 0.95, length, f"{length:.3g} pC/m", labelpos="S"
        )
        key.text.set_bbox(dict(facecolor="white", alpha=0.85, edgecolor="none"))

    def _plot_1d_path(self, filename: str) -> None:
        """Renders 1D linear slip curve with clean sans-serif typography."""
        mpl.rcParams["font.family"] = LAYOUT_CONFIG["font_family"]
        mpl.rcParams["font.sans-serif"] = LAYOUT_CONFIG["font_sans_serif"]
        mpl.rcParams["figure.dpi"] = self.dpi

        fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=self.dpi, layout="constrained")

        disp_norm = np.r_[0., np.cumsum(np.linalg.norm(
            np.diff(self.res.disp_cartesian, axis=0), axis=1,
        ))]
        gamma_values = self.res.gamma_mj_per_m2

        ax.plot(disp_norm, gamma_values, color="#1D4ED8", lw=2.2, marker="o", ms=4.5)
        ax.set_xlabel(r"Displacement Length ($\mathrm{\AA}$)", fontsize=LAYOUT_CONFIG["axis_label_fontsize"])
        ax.set_ylabel(r"Stacking Fault Energy $\gamma\ (\mathrm{mJ / m^2})$", fontsize=LAYOUT_CONFIG["axis_label_fontsize"])
        ax.set_title("Generalized Stacking Fault Energy Path", fontsize=LAYOUT_CONFIG["axis_label_fontsize"], pad=10)
        ax.tick_params(labelsize=LAYOUT_CONFIG["tick_fontsize"])
        ax.grid(True, linestyle="--", alpha=0.5)

        filename = save_plot(fig, filename, dpi=self.dpi, apply_style=False)
        plt.close(fig)
        print(f">>> [GSFEPlotter] 1D path plot saved to: '{filename}'")

    # =========================================================================
    # 5. Mode 2: Publication-Grade 2D Gouraud Surface (SlidingKit Style)
    # =========================================================================
    def _plot_2d_cartesian(
        self,
        filename: str,
        mep_output: Optional[str],
        tile: Tuple[int, int],
        start_frac: Optional[Tuple[float, float]],
        end_frac: Optional[Tuple[float, float]],
        fine_factor: int,
        n_mep_points: int,
        show_contours: bool,
        num_contour_levels: int,
        color_map: str,
    ) -> None:
        """
        Renders 2D gamma-surface conforming strictly to SlidingKit publication standards:
        - Gouraud shading on Fourier-resampled dense grid.
        - Frameless parallelogram crystal canvas (ax.axis('off')).
        - Angled text annotations along lattice vectors a and b.
        - Geometrically compressed colorbar (shrink=0.45, vertically centered).
        """
        assert self.res.grid_shape is not None
        ax1, ax2 = self.res.slip_axes

        if self.res.structures:
            ref_lattice = self.res.structures[0].lattice
            lat2d = np.array([
                [ref_lattice[ax1, ax1], ref_lattice[ax1, ax2]],
                [ref_lattice[ax2, ax1], ref_lattice[ax2, ax2]],
            ], dtype=np.float64)
        else:
            lat2d = self.res._slip_lattice_2d()

        # Prefer 2D FFT spectrally interpolated manifold if populated
        if self.res.interp_gamma is not None and self.res.interp_grid_shape is not None:
            n1, n2 = self.res.interp_grid_shape
            gamma_2d = self.res.interp_gamma.reshape((n1, n2)).copy()
        else:
            n1, n2 = self.res.grid_shape
            gamma_2d = self.res.gamma_mj_per_m2.reshape((n1, n2)).copy()

        # Keep the same reference as the stored surface and its derivatives.
        if not np.isfinite(gamma_2d).all():
            raise ValueError('Cannot plot a nonfinite GSFE surface')

        # Resolve a checked MEP from independent sampled data. A dense display
        # grid must not multiply the graph-search cost or imply new information.
        raw_shape = self.res.grid_shape
        raw_gamma = self.res.gamma_mj_per_m2.reshape(raw_shape)
        solver = GSFEMEPSolver(gamma_grid=raw_gamma, lattice_2d=lat2d)
        mep_failure = None
        try:
            if (start_frac is None) != (end_frac is None):
                raise ValueError('Both MEP endpoints must be supplied together')
            if start_frac is not None:
                frac_mep, cart_mep, energy_mep = solver.find_mep_dijkstra(
                    start_frac=start_frac, end_frac=end_frac,
                    fine_factor=fine_factor, barrier_penalty=6.0,
                    n_output_pts=n_mep_points,
                )
                resolved_start, resolved_end = start_frac, end_frac
            else:
                (frac_mep, cart_mep, energy_mep, resolved_start,
                 resolved_end) = solver.find_fundamental_mep(
                    fine_factor=fine_factor, barrier_penalty=6.0,
                    n_pts=n_mep_points,
                )
            arc_dist = np.r_[0., np.cumsum(np.linalg.norm(
                np.diff(cart_mep, axis=0), axis=1,
            ))]
            if np.any(np.diff(arc_dist) <= 1e-12):
                raise RuntimeError('MEP contains repeated points')
            tau_restoring = -np.gradient(energy_mep, arc_dist) * 1e-2
            mep_data = np.column_stack([
                arc_dist, frac_mep, cart_mep, energy_mep, tau_restoring,
            ])
            header = (
                'Path_s(A) u_frac_1 u_frac_2 x_cart(A) y_cart(A) '
                'gamma(mJ/m2) tau_tangent(GPa)\n'
                'Converged local string; not certified globally optimal.'
            )
        except RuntimeError as error:
            mep_failure = str(error)
            warnings.warn(f'MEP unavailable: {error}', UserWarning)
            mep_data = np.empty((0, 7))
            header = f'MEP_UNAVAILABLE: {error}; no path is certified.'
        default_mep = Path(filename).with_name(f'{Path(filename).stem}_mep.dat')
        mep_file = Path(mep_output) if mep_output else default_mep
        mep_file.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(mep_file, mep_data, fmt='%14.6f', header=header)
        print(f'>>> [GSFEPlotter] MEP status/data saved to: {mep_file}')

        # 3. Supercell Domain Tiling
        m_sc, n_sc = tile
        gamma_tiled = np.pad(
            np.tile(gamma_2d, (m_sc, n_sc)), ((0, 1), (0, 1)), mode="wrap"
        )
        u1_vals = np.arange(n1 * m_sc + 1) / n1
        u2_vals = np.arange(n2 * n_sc + 1) / n2
        u1_mesh, u2_mesh = np.meshgrid(u1_vals, u2_vals, indexing="ij")

        x_mesh = u1_mesh * lat2d[0, 0] + u2_mesh * lat2d[1, 0]
        y_mesh = u1_mesh * lat2d[0, 1] + u2_mesh * lat2d[1, 1]

        # 4. Canvas Setup with SlidingKit Publication Rules
        mpl.rcParams["font.family"] = LAYOUT_CONFIG["font_family"]
        mpl.rcParams["font.sans-serif"] = LAYOUT_CONFIG["font_sans_serif"]
        mpl.rcParams["figure.dpi"] = self.dpi

        fig, ax = plt.subplots(figsize=LAYOUT_CONFIG["fig_size_surface"], facecolor="w")

        # Transpose arrays to conform to Matplotlib (X, Y, Z) Cartesian column conventions
        XX, YY, ZZ = x_mesh.T, y_mesh.T, gamma_tiled.T
        vmin = float(np.min(ZZ))
        vmax = float(np.max(ZZ))
        if vmax <= 1e-5:
            vmax = 1.0

        # Continuous Gouraud Pseudocolor Layer
        ps = ax.pcolormesh(
            XX, YY, ZZ, cmap=color_map, vmin=vmin, vmax=vmax,
            rasterized=True, shading="gouraud", alpha=0.90, zorder=1
        )

        # Strictly Spaced Contour Lines
        if show_contours and num_contour_levels > 0 and (vmax - vmin) > 1e-4:
            contour_levels = np.linspace(vmin, vmax, num_contour_levels + 2)[1:-1]
            contours = ax.contour(
                XX, YY, ZZ, levels=contour_levels, colors=LAYOUT_CONFIG["contour_color"],
                linewidths=LAYOUT_CONFIG["contour_linewidth"], alpha=LAYOUT_CONFIG["contour_alpha"], zorder=2
            )
            contours._canvas_grid = (XX, YY, ZZ)

        # 1x1 Primitive Unit Cell White Dashed Framing
        if LAYOUT_CONFIG["show_boundary"]:
            origin = np.array([0.0, 0.0])
            prim_corners = np.array([origin, lat2d[0], lat2d[0] + lat2d[1], lat2d[1], origin])
            ax.plot(
                prim_corners[:, 0], prim_corners[:, 1],
                linestyle=LAYOUT_CONFIG["boundary_linestyle"],
                color=LAYOUT_CONFIG["boundary_color_surface"],
                linewidth=LAYOUT_CONFIG["boundary_linewidth"],
                zorder=4,
            )

        # Overlay only a converged path; never display an unchecked string.
        if mep_failure is None:
            ax.plot(cart_mep[:, 0], cart_mep[:, 1], color="#EF4444", lw=2.2, label="MEP Slip Path", zorder=5)
            cart_endpoints = np.array([resolved_start, resolved_end]) @ lat2d
            ax.scatter(
                cart_endpoints[:, 0], cart_endpoints[:, 1],
                color="#DC2626", s=40, zorder=6, edgecolors="white", linewidths=0.8
            )

        else:
            ax.text(.02, .98, 'MEP unavailable: not converged',
                    transform=ax.transAxes, va='top', fontsize=9)

        # Angled Text Annotations strictly aligned with in-plane lattice vectors
        self._draw_angled_lattice_labels(ax=ax, lat2d=lat2d, m_sc=m_sc, n_sc=n_sc)

        # Borderless, equal aspect ratio
        ax.axis("off")
        ax.axis("equal")

        # Geometrically compressed colorbar attachment
        self._attach_colorbar(
            fig=fig,
            ax=ax,
            mappable=ps,
            vmin=vmin,
            vmax=vmax,
            label=r"$\gamma\ (\mathrm{mJ / m^2})$",
            precision=1,
            shrink=LAYOUT_CONFIG["cbar_shrink"],
            width_fraction=LAYOUT_CONFIG["cbar_width_fraction"],
            pad=LAYOUT_CONFIG["cbar_pad"],
            num_ticks=LAYOUT_CONFIG["cbar_ticks_num"],
        )

        filename = save_plot(
            fig, filename, bbox_inches="tight", dpi=self.dpi, apply_style=False
        )
        plt.close(fig)
        print((
            '>>> [GSFEPlotter] Publication-grade 2D GSFE '
            "surface plot saved to: '"
            f'{filename}'
            "'"
        ))

    # =========================================================================
    # 6. Mode 3: Publication-Grade Shear Stress Vector Quiver Plot
    # =========================================================================
    def plot_shear_stress_quiver(
        self,
        filename: str = "gsfe_shear_stress.pdf",
        tile: Tuple[int, int] = (2, 2),
        color_map: str = "jet",
    ) -> None:
        """
        Renders the restoring shear stress field tau(r) using linearly scaled
        quiver arrows colored by magnitude |tau| in GPa on a white canvas.
        """
        if self.res.shear_stress_x is None or self.res.shear_stress_y is None:
            return

        assert self.res.grid_shape is not None
        n1, n2 = self.res.grid_shape
        ax1, ax2 = self.res.slip_axes

        if self.res.structures:
            ref_lattice = self.res.structures[0].lattice
            lat2d = np.array([
                [ref_lattice[ax1, ax1], ref_lattice[ax1, ax2]],
                [ref_lattice[ax2, ax1], ref_lattice[ax2, ax2]],
            ], dtype=np.float64)
        else:
            lat2d = self.res._slip_lattice_2d()

        # Result fields may be flat or already gridded. Tile both components
        # with the same (u1, u2) axes before transposing their display grid.
        tx_base = np.asarray(self.res.shear_stress_x).reshape((n1, n2))
        ty_base = np.asarray(self.res.shear_stress_y).reshape((n1, n2))
        tmag_base = (
            np.asarray(self.res.shear_stress_mag).reshape((n1, n2))
            if self.res.shear_stress_mag is not None
            else np.sqrt(tx_base**2 + ty_base**2)
        )

        m_sc, n_sc = tile
        tx_tiled = np.tile(tx_base, (m_sc, n_sc))
        ty_tiled = np.tile(ty_base, (m_sc, n_sc))
        tmag_tiled = np.tile(tmag_base, (m_sc, n_sc))

        u1 = np.linspace(0.0, float(m_sc), n1 * m_sc, endpoint=False)
        u2 = np.linspace(0.0, float(n_sc), n2 * n_sc, endpoint=False)
        U, V = np.meshgrid(u1, u2, indexing="ij")
        xx = U * lat2d[0, 0] + V * lat2d[1, 0]
        yy = U * lat2d[0, 1] + V * lat2d[1, 1]

        XX, YY = xx.T, yy.T
        Vx, Vy, Vmag = tx_tiled.T, ty_tiled.T, tmag_tiled.T

        # Arrow downsampling stride
        stride = max(1, (n1 * m_sc) // 16)
        sl = (slice(None, None, stride), slice(None, None, stride))

        X_sub = XX[sl].flatten()
        Y_sub = YY[sl].flatten()
        Vx_sub = Vx[sl].flatten()
        Vy_sub = Vy[sl].flatten()
        Vmag_sub = Vmag[sl].flatten()

        max_in_plane = float(np.max(Vmag_sub))
        if len(X_sub) > 1:
            dists = np.sqrt((X_sub[1:] - X_sub[0])**2 + (Y_sub[1:] - Y_sub[0])**2)
            dpos = dists[dists > 1e-4]
            step_dist = float(np.min(dpos)) if len(dpos) > 0 else 0.4
        else:
            step_dist = 0.4

        # Linear proportional scaling (max arrow = 85% of grid spacing; NO unit normalization)
        scale_factor = (0.85 * step_dist) / max_in_plane if max_in_plane > 1e-5 else 1.0
        U_plot = Vx_sub * scale_factor
        V_plot = Vy_sub * scale_factor

        clim = (0.0, max(max_in_plane, 0.05))
        norm = mpl.colors.Normalize(vmin=clim[0], vmax=clim[1])

        mpl.rcParams["font.family"] = LAYOUT_CONFIG["font_family"]
        mpl.rcParams["font.sans-serif"] = LAYOUT_CONFIG["font_sans_serif"]
        mpl.rcParams["figure.dpi"] = self.dpi

        fig, ax = plt.subplots(figsize=LAYOUT_CONFIG["fig_size_vector"], facecolor="w")

        q = ax.quiver(
            X_sub, Y_sub, U_plot, V_plot, Vmag_sub,
            cmap=color_map, norm=norm, angles="xy", scale_units="xy", scale=1.0,
            pivot="tail", width=0.0055, headwidth=3.5, headlength=4.5, headaxislength=3.5,
            zorder=3
        )

        # 1x1 Primitive Cell Boundary Framing
        if LAYOUT_CONFIG["show_boundary"]:
            origin = np.array([0.0, 0.0])
            prim_corners = np.array([origin, lat2d[0], lat2d[0] + lat2d[1], lat2d[1], origin])
            ax.plot(
                prim_corners[:, 0], prim_corners[:, 1],
                linestyle=LAYOUT_CONFIG["boundary_linestyle"],
                color=LAYOUT_CONFIG["boundary_color_quiver"],
                linewidth=LAYOUT_CONFIG["boundary_linewidth"],
                zorder=4,
            )

        # Angled Text Annotations strictly aligned with in-plane lattice vectors
        self._draw_angled_lattice_labels(ax=ax, lat2d=lat2d, m_sc=m_sc, n_sc=n_sc)

        ax.axis("off")
        ax.axis("equal")

        # Geometrically compressed colorbar attachment
        self._attach_colorbar(
            fig=fig,
            ax=ax,
            mappable=q,
            vmin=clim[0],
            vmax=clim[1],
            label=r"Shear Stress $|\boldsymbol{\tau}|\ (\mathrm{GPa})$",
            precision=2,
            shrink=LAYOUT_CONFIG["cbar_shrink"],
            width_fraction=LAYOUT_CONFIG["cbar_width_fraction"],
            pad=LAYOUT_CONFIG["cbar_pad"],
            num_ticks=LAYOUT_CONFIG["cbar_ticks_num"],
        )

        filename = save_plot(
            fig, filename, bbox_inches="tight", dpi=self.dpi, apply_style=False
        )
        plt.close(fig)
        print((
            '>>> [GSFEPlotter] Publication-grade shear stress '
            "quiver saved to: '"
            f'{filename}'
            "'"
        ))

    # =========================================================================
    # 7. Mode 4: Out-Of-Plane Corrugation Surface d_z
    # =========================================================================
    def plot_corrugation(
        self,
        filename: str = "gsfe_corrugation_dz.pdf",
        tile: Tuple[int, int] = (2, 2),
        color_map: str = "jet",
    ) -> None:
        """
        Plots the vertical breathing corrugation field d_z using SlidingKit
        frameless parallelogram conventions and compressed colorbar styling.
        """
        if self.res.corrugation_dz is None or self.res.grid_shape is None:
            return

        assert self.res.grid_shape is not None
        ax1, ax2 = self.res.slip_axes

        if self.res.structures:
            ref_lattice = self.res.structures[0].lattice
            lat2d = np.array([
                [ref_lattice[ax1, ax1], ref_lattice[ax1, ax2]],
                [ref_lattice[ax2, ax1], ref_lattice[ax2, ax2]],
            ], dtype=np.float64)
        else:
            lat2d = self.res._slip_lattice_2d()

        if self.res.interp_corrugation_dz is not None and self.res.interp_grid_shape is not None:
            n1, n2 = self.res.interp_grid_shape
            dz_2d = self.res.interp_corrugation_dz.reshape((n1, n2))
        else:
            n1, n2 = self.res.grid_shape
            dz_2d = self.res.corrugation_dz.reshape((n1, n2))

        m_sc, n_sc = tile
        dz_tiled = np.tile(dz_2d, (m_sc, n_sc))

        u1 = np.linspace(0.0, float(m_sc), n1 * m_sc, endpoint=False)
        u2 = np.linspace(0.0, float(n_sc), n2 * n_sc, endpoint=False)
        U, V = np.meshgrid(u1, u2, indexing="ij")
        xx = U * lat2d[0, 0] + V * lat2d[1, 0]
        yy = U * lat2d[0, 1] + V * lat2d[1, 1]

        XX, YY, ZZ = xx.T, yy.T, dz_tiled.T
        vmin = float(np.min(ZZ))
        vmax = float(np.max(ZZ))
        if math.isclose(vmin, vmax, abs_tol=1e-5):
            vmax = vmin + 0.1

        mpl.rcParams["font.family"] = LAYOUT_CONFIG["font_family"]
        mpl.rcParams["font.sans-serif"] = LAYOUT_CONFIG["font_sans_serif"]
        mpl.rcParams["figure.dpi"] = self.dpi

        fig, ax = plt.subplots(figsize=LAYOUT_CONFIG["fig_size_surface"], facecolor="w")

        ps = ax.pcolormesh(
            XX, YY, ZZ, cmap=color_map, vmin=vmin, vmax=vmax,
            rasterized=True, shading="gouraud", alpha=0.90, zorder=1
        )

        contour_levels = np.linspace(vmin, vmax, 7)[1:-1]
        contours = ax.contour(
            XX, YY, ZZ, levels=contour_levels, colors=LAYOUT_CONFIG["contour_color"],
            linewidths=LAYOUT_CONFIG["contour_linewidth"], alpha=LAYOUT_CONFIG["contour_alpha"], zorder=2
        )
        contours._canvas_grid = (XX, YY, ZZ)

        if LAYOUT_CONFIG["show_boundary"]:
            origin = np.array([0.0, 0.0])
            prim_corners = np.array([origin, lat2d[0], lat2d[0] + lat2d[1], lat2d[1], origin])
            ax.plot(
                prim_corners[:, 0], prim_corners[:, 1],
                linestyle=LAYOUT_CONFIG["boundary_linestyle"],
                color=LAYOUT_CONFIG["boundary_color_surface"],
                linewidth=LAYOUT_CONFIG["boundary_linewidth"],
                zorder=4,
            )

        self._draw_angled_lattice_labels(ax=ax, lat2d=lat2d, m_sc=m_sc, n_sc=n_sc)

        ax.axis("off")
        ax.axis("equal")

        self._attach_colorbar(
            fig=fig,
            ax=ax,
            mappable=ps,
            vmin=vmin,
            vmax=vmax,
            label=r"Interlayer Distance $d_z\ (\mathrm{\AA})$",
            precision=2,
            shrink=LAYOUT_CONFIG["cbar_shrink"],
            width_fraction=LAYOUT_CONFIG["cbar_width_fraction"],
            pad=LAYOUT_CONFIG["cbar_pad"],
            num_ticks=LAYOUT_CONFIG["cbar_ticks_num"],
        )

        filename = save_plot(
            fig, filename, bbox_inches="tight", dpi=self.dpi, apply_style=False
        )
        plt.close(fig)
        print((
            '>>> [GSFEPlotter] Publication-grade corrugation '
            "map saved to: '"
            f'{filename}'
            "'"
        ))


@configured_plot
def plot_gsfe(
    result: GSFEResult,
    filename: Union[str, Path] = "gsfe_curve.pdf",
    **kwargs: Any,
) -> None:
    """Canonical functional interface for GSFE plotting."""
    plotter = GSFEPlotter(result)
    plotter.plot(filename=filename, **kwargs)


__all__ = ["GSFEPlotter", "plot_gsfe"]
