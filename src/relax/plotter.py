"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Publication-grade geometry optimization and convergence visualizer.

Theoretical & Visual Metrology Foundations:
    1. Thermodynamic Enthalpy & Potential Energy Trajectory:
       Tracks total energy E and unit-cell enthalpy H = E + P_ext * V across L-BFGS-B steps:
           lim_{k -> inf} |H_{k} - H_{k-1}| = 0
    2. Logarithmic Residual Ionic Force Decay:
       Visualizes the maximum Cartesian Euclidean force norm on unconstrained mobile atoms:
           F_max = max_{i in active} || F_i ||_2 < force_tol  (in eV/Å)
       Plotted on a semi-logarithmic scale to monitor asymptotic gradient convergence.
    3. Macroscopic Hydrostatic Pressure Relaxation:
       For variable-cell relaxation (relax_cell=True), audits virial pressure convergence:
           P_virial = - Tr(sigma_virial) / 3 -> P_ext
       Visualized alongside target pressure band (P_ext ± stress_tol).
"""

from __future__ import annotations

from itertools import product
from os.path import relpath
from pathlib import Path
from typing import TYPE_CHECKING, Any, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np

from canvas.constants import COVALENT_RADII_MAP
from canvas.core.neighborlist import half_neighbors
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)

if TYPE_CHECKING:
    from canvas.relax.result import RelaxResult


_ELEMENT_COLORS = {
    "H": "#FFFFFF", "B": "#FFB5B5", "C": "#909090", "N": "#3050F8",
    "O": "#FF0D0D", "F": "#90E050", "Al": "#BFA6A6", "Si": "#F0C8A0",
    "P": "#FF8000", "S": "#FFFF30", "Cl": "#1FF01F", "Ti": "#BFC2C7",
    "Fe": "#E06633", "Ni": "#50D050", "Cu": "#C88033", "Zn": "#7D80B0",
    "Ga": "#C28F8F", "Mo": "#54B5B5", "Au": "#FFD123",
}
_METAL_ELEMENTS = frozenset(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo "
    "Tc Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm "
    "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Fr Ra Ac Th Pa U Np Pu Am "
    "Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv".split()
)
_CELL_CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=float)
_CELL_EDGES = tuple(
    (i, j) for i in range(8) for j in range(i + 1, 8)
    if np.count_nonzero(_CELL_CORNERS[i] != _CELL_CORNERS[j]) == 1
)


def _structure_geometry(structure, bond_factor):
    """Build display atoms and radius-based bonds without changing geometry.

    Keep closed-cell images and complete missing bonds with one shell of
    periodic neighbors. Never repeat nonperiodic axes or link two metals.
    """
    cell = np.asarray(structure.lattice, dtype=float)
    fractional = np.array(structure.frac_coords, dtype=float, copy=True)
    periodic = np.asarray(structure.pbc, dtype=bool)
    tolerance = 1e-8
    periodic_axes = np.flatnonzero(periodic)
    fractional[:, periodic] %= 1.0
    for axis in periodic_axes:
        seam = (fractional[:, axis] <= tolerance) | (fractional[:, axis] >= 1 - tolerance)
        fractional[seam, axis] = 0.0
    positions = fractional @ cell
    elements = structure.elements
    origin = (0, 0, 0)
    images = [[origin] for _ in positions]
    visible = {(i, origin): point for i, point in enumerate(positions)}
    for index, coordinate in enumerate(fractional):
        if np.any((coordinate < -tolerance) | (coordinate > 1 + tolerance)):
            continue
        axes = [(0,)] * 3
        for axis in periodic_axes:
            if coordinate[axis] == 0:
                axes[axis] = (0, 1)
        for shift in product(*axes):
            if any(shift):
                images[index].append(shift)
                visible[index, shift] = positions[index] + shift @ cell

    bond_data = []
    if visible and not all(e in _METAL_ELEMENTS for e in elements):
        radii = np.array([COVALENT_RADII_MAP.get(e, 0.0) for e in elements])
        cutoff = 2 * bond_factor * radii.max()
        # The half list uses a strict cutoff. Include equal-length contacts.
        left, right, shifts, _, distances = half_neighbors(
            positions, cell, periodic, np.nextafter(cutoff, np.inf)
        )
        for i, j, shift, distance in zip(left, right, shifts, distances):
            first, second = elements[i], elements[j]
            if (first in _METAL_ELEMENTS and second in _METAL_ELEMENTS
                    or min(radii[i], radii[j]) <= 0
                    or not 0.4 < distance <= bond_factor * (radii[i] + radii[j])):
                continue
            # Preserve every copy already present on the closed cell.
            pairs = [(a, tuple(a + shift)) for a in images[i]
                     if tuple(a + shift) in images[j]]
            if not pairs:
                # Complete both ends without recursively growing the lattice.
                pairs = [(origin, tuple(shift)), (tuple(-shift), origin)]
            for a, b in pairs:
                for site, image in ((i, a), (j, b)):
                    if (site, image) not in visible:
                        visible[site, image] = positions[site] + image @ cell
                bond_data.append((visible[i, a], visible[j, b], first, second))
    return [(i, point) for (i, _), point in visible.items()], bond_data


def _sphere_colors(symbol, normals, light):
    """Shade atom surfaces using a camera-relative headlight."""
    base = np.asarray(to_rgb(_ELEMENT_COLORS.get(symbol, "#A5B0C0")))
    cosine = np.clip(normals @ light, 0, 1)
    return np.clip(base * (0.53 + 0.43 * cosine[..., None])
                   + 0.50 * cosine[..., None] ** 55, 0, 1)


@configured_plotter
class RelaxPlotter:
    """
    Render relaxation convergence and the final atomic structure independently.

    Convergence plots retain energy, force and pressure/volume histories. The
    structure view uses native geometry and never invokes a calculator.
    """

    def __init__(self, result: RelaxResult, dpi: int = 300) -> None:
        """
        Initializes the relaxation plotter instance.

        Args:
            result (RelaxResult): Populated relaxation results container.
            dpi (int): High-resolution rasterization density. Defaults to 300.
        """
        self.res = result
        self.dpi = dpi

    def plot_convergence(
        self,
        filename: Union[str, Path] = "relax_trajectory.pdf",
        figsize: Tuple[float, float] = (10.0, 7.5),
    ) -> None:
        """
        Generates a 3-panel publication-ready convergence diagram:
          - (Top) Enthalpy/Energy progression.
          - (Middle) Logarithmic maximum residual force decay vs criterion.
          - (Bottom) Virial pressure evolution vs target pressure.

        Args:
            filename (Union[str, Path]): Target output file destination.
            figsize (Tuple[float, float]): Matplotlib canvas dimensions in inches.
        """
        if len(self.res.steps) < 2:
            return

        out_path = Path(filename).expanduser().resolve()
        fig, (ax_e, ax_f, ax_p) = plt.subplots(
            3, 1, figsize=figsize, sharex=True, dpi=self.dpi, layout="constrained"
        )

        property_axes('energy', ax_e)
        property_axes('force', ax_f)
        property_axes('pressure_or_volume', ax_p)

        steps = self.res.steps

        # ---------------------------------------------------------------------
        # Panel 1: Energy & Enthalpy Evolution
        # ---------------------------------------------------------------------
        ax_e.plot(steps, self.res.energies, color="#1D4ED8", lw=1.8, label=r"Potential Energy $E$")
        if not np.allclose(self.res.energies, self.res.enthalpies, atol=1e-5):
            ax_e.plot(steps, self.res.enthalpies, "--", color="#7C3AED", lw=1.5, label=r"Enthalpy $H = E + P V$")
        ax_e.set_ylabel("Energy (eV)", fontsize=10.5)
        ax_e.grid(True, linestyle="--", alpha=0.5)
        ax_e.legend(frameon=True, fontsize=9.0)

        # ---------------------------------------------------------------------
        # Panel 2: Maximum Residual Force Decay (Log Scale)
        # ---------------------------------------------------------------------
        f_tol = float(self.res.params.get("force_tol", 1e-4))
        safe_fmax = np.maximum(np.asarray(self.res.fmax_history, dtype=float), 1e-12)
        ax_f.semilogy(steps, safe_fmax, color="#DC2626", lw=1.8, marker="o", ms=3.5, label=r"$F_{\max}$")
        ax_f.axhline(f_tol, color="black", linestyle="--", lw=1.2, label=f"Tolerance: {f_tol:.1e} eV/Å")
        ax_f.set_ylabel(r"$F_{\max}$ (eV/Å)", fontsize=10.5)
        ax_f.grid(True, linestyle="--", alpha=0.5, which="both")
        ax_f.legend(frameon=True, fontsize=9.0)

        # ---------------------------------------------------------------------
        # Panel 3: Hydrostatic Virial Pressure / Volume
        # ---------------------------------------------------------------------
        relax_cell = bool(self.res.params.get("relax_cell", True))
        property_axes('pressure' if relax_cell else 'volume', ax_p)
        if relax_cell:
            p_target = float(self.res.params.get("target_pressure", 0.0))
            p_tol = float(self.res.params.get("stress_tol", 0.01))
            p_hist = np.asarray(self.res.pressure_history, dtype=float)
            ax_p.plot(steps, p_hist, color="#059669", lw=1.8, label=r"Virial Pressure $P_{\mathrm{vir}}$")
            if getattr(self.res, "cell_residual_unit", "GPa") == "GPa":
                ax_p.axhline(p_target, color="black", linestyle="-", lw=1.0, label=f"Target: {p_target:.3f} GPa")
                ax_p.axhspan(p_target - p_tol, p_target + p_tol, color="#059669", alpha=0.15, label=f"Band (±{p_tol} GPa)")
            ax_p.set_ylabel("Pressure (GPa)", fontsize=10.5)
            if len(p_hist) > 0 and np.isclose(np.min(p_hist), np.max(p_hist), atol=1e-8):
                val = float(p_hist[0])
                ax_p.set_ylim(val - max(p_tol * 2.0, 0.1), val + max(p_tol * 2.0, 0.1))
        else:
            v_hist = np.asarray(self.res.volume_history, dtype=float)
            ax_p.plot(steps, v_hist, color="#D97706", lw=1.8, label="Cell Volume $V$")
            ax_p.set_ylabel("Volume (Å³)", fontsize=10.5)
            if len(v_hist) > 0 and np.isclose(np.min(v_hist), np.max(v_hist), atol=1e-8):
                val = float(v_hist[0])
                ax_p.set_ylim(val * 0.99, val * 1.01)

        ax_p.set_xlabel("Optimization Step", fontsize=10.5)
        ax_p.grid(True, linestyle="--", alpha=0.5)
        ax_p.legend(frameon=True, fontsize=9.0)

        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [RelaxPlotter] Convergence trajectory plot saved to: './{relpath(out_path)}'")

    def plot_structure(
        self,
        filename: Union[str, Path] = "relaxed_structure.pdf",
        figsize: Union[Tuple[float, float], None] = None,
        bond_factor: float = 1.2,
        atom_radius: float = 0.42,
        sphere_quality: int = 20,
    ) -> None:
        """Save a title-free orthographic view of the final saved structure.

        Atom surfaces are shaded and rasterized at the configured figure DPI;
        the cell frame, bond lines and legend remain vector PDF/SVG artists.
        Bond cutoffs are display heuristics, not inferred chemical bond orders.
        Periodic boundary images are added only for geometric completeness.
        The structure and optimization result are never modified or evaluated.
        """
        if not np.isfinite(bond_factor) or bond_factor <= 0:
            raise ValueError("bond_factor must be finite and positive.")
        if not np.isfinite(atom_radius) or atom_radius <= 0:
            raise ValueError("atom_radius must be finite and positive.")
        if (isinstance(sphere_quality, bool)
                or not isinstance(sphere_quality, (int, np.integer))
                or not 8 <= sphere_quality <= 128):
            raise ValueError("sphere_quality must be an integer in 8..128.")
        structure = self.res.structure
        if not len(structure.elements):
            raise ValueError("Cannot draw an empty optimized structure.")
        atoms, bonds = _structure_geometry(structure, bond_factor)
        size = figsize or (self.plot_config["figure_width"],
                           self.plot_config["figure_height"])
        fig = plt.figure(figsize=size, dpi=self.dpi)
        try:
            ax = fig.add_axes((0.02, 0.02, 0.96, 0.96), projection="3d")
            ax.set_proj_type("ortho")
            ax.set_axis_off()
            ax.view_init(elev=22, azim=-58)
            corners = _CELL_CORNERS @ structure.lattice
            if any(structure.pbc):
                for i, j in _CELL_EDGES:
                    ax.plot(*corners[[i, j]].T, color="black", lw=1.0)
            for start, end, first, second in bonds:
                midpoint = (start + end) / 2
                for points, symbol in (([start, midpoint], first),
                                        ([midpoint, end], second)):
                    ax.plot(*np.asarray(points).T, lw=2.5,
                            color=_ELEMENT_COLORS.get(symbol, "#A5B0C0"))
            points = np.array([position for _, position in atoms])
            if any(structure.pbc):
                points = np.vstack((points, corners))
            center = (points.max(axis=0) + points.min(axis=0)) / 2
            extent = max(float(np.max(np.abs(points - center))) + atom_radius,
                         atom_radius * 2) * 1.08
            ax.set(xlim=(center[0]-extent, center[0]+extent),
                   ylim=(center[1]-extent, center[1]+extent),
                   zlim=(center[2]-extent, center[2]+extent))
            ax.set_box_aspect((1, 1, 1), zoom=1.12)
            phi = np.linspace(0, np.pi, sphere_quality + 1)
            theta = np.linspace(0, 2*np.pi, 2*sphere_quality + 1)
            ph, th = np.meshgrid(phi, theta, indexing="ij")
            sphere = np.stack((np.sin(ph)*np.cos(th), np.sin(ph)*np.sin(th),
                               np.cos(ph)), axis=-1)
            ph, th = np.meshgrid((phi[:-1]+phi[1:])/2,
                                 (theta[:-1]+theta[1:])/2, indexing="ij")
            normals = np.stack((np.sin(ph)*np.cos(th), np.sin(ph)*np.sin(th),
                                np.cos(ph)), axis=-1)
            elevation, azimuth = np.radians([ax.elev, ax.azim])
            light = np.array([np.cos(elevation)*np.cos(azimuth),
                              np.cos(elevation)*np.sin(azimuth),
                              np.sin(elevation)])
            for index, position in atoms:
                surface = position + atom_radius*sphere
                ax.plot_surface(
                    surface[..., 0], surface[..., 1], surface[..., 2],
                    facecolors=_sphere_colors(structure.elements[index],
                                               normals, light),
                    rstride=1, cstride=1, linewidth=0, edgecolor="none",
                    shade=False, rasterized=True,
                )
            if self.plot_config["show_legend"]:
                handles = [Line2D([], [], marker="o", linestyle="none",
                                  markeredgecolor="0.3", label=symbol,
                                  markerfacecolor=_ELEMENT_COLORS.get(
                                      symbol, "#A5B0C0"))
                           for symbol in dict.fromkeys(structure.elements)]
                location = self.plot_config["legend_location"]
                ax.legend(handles=handles,
                          loc="upper right" if location == "best" else location,
                          fontsize=self.plot_config["legend_font_size"],
                          frameon=self.plot_config["legend_frame"])
            # Generic line/marker overrides must not recolor element identity
            # or replace the geometry's shaded surface collections.
            out_path = save_plot(fig, filename, apply_style=False,
                                 bbox_inches=None)
        finally:
            plt.close(fig)
        print(
            ">>> [RelaxPlotter] Final structure view saved to: "
            f"'./{relpath(out_path)}'"
        )


@configured_plot
def plot_relax(
    result: RelaxResult,
    filename: Union[str, Path] = "relax_trajectory.pdf",
    **kwargs: Any,
) -> None:
    """Canonical functional interface for relaxation plotting."""
    plotter = RelaxPlotter(result)
    plotter.plot_convergence(filename=filename, **kwargs)
    path = Path(filename)
    plotter.plot_structure(filename=path.with_name(
        f"{path.stem}_structure{path.suffix}"))


@configured_plot
def plot_convergence(
    result: RelaxResult,
    filename: Union[str, Path] = "relax_trajectory.pdf",
    **kwargs: Any,
) -> None:
    """Standard functional alias conforming to the six-pack visualization protocol."""
    plot_relax(result, filename=filename, **kwargs)
