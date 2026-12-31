# -*- coding: utf-8 -*-
"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.unfolding.result
Author: CANVAS Core Development Team

Encapsulates Effective Band Structure (EBS) spectral maps, discrete unfolded
eigenmodes, multi-channel AtomSelector weights, and 3D Brillouin-zone integrated
vibrational Density of States (DOS / PDOS) normalized per primitive cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple, Union
import numpy as np

from canvas.constants import HBAR_PLANCK_EV_PER_THZ, THZ_TO_CM_MINUS_ONE
from canvas.phonon.force_constants import StrictForceConstants
from canvas.core.structure import Structure
from canvas.io.plot_runtime import configured_plot


@dataclass
class UnfoldingResult:
    """
    Container encapsulating coordinates, frequencies, spectral unfolding weights,
    discrete reconstructed bands, high-resolution EBS maps, and primitive-normalized
    3D Brillouin-zone vibrational density of states (DOS and multi-channel PDOS).
    """
    q_path_dist: np.ndarray               # Cumulative path distance in 1/Angstrom (N_q,)
    q_coords_cart: np.ndarray             # Cartesian wavevectors (N_q, 3)
    q_coords_frac: np.ndarray             # Fractional wavevectors (N_q, 3)
    freqs: np.ndarray                     # Unfolded supercell frequencies (N_q, 3*N_sc)
    weights: np.ndarray                   # Total unfolding weights (N_q, 3*N_sc)
    w_grid: np.ndarray                    # Energy / Frequency mesh for EBS map (N_omega,)
    ebs_map: np.ndarray                   # Total spectral intensity grid (N_omega, N_q)
    discrete_bands: np.ndarray            # Extracted discrete branches (N_q, N_bands)
    q_ticks: List[float]                  # High-symmetry path node tick distances
    q_labels: List[str]                   # High-symmetry path node text labels
    fc_data: StrictForceConstants         # Reference IFC data container
    partial_weights: Optional[np.ndarray] = None   # Multi-channel weights (N_channels, N_q, 3*N_sc)
    channel_labels: Optional[List[str]] = None     # Channel descriptors (e.g., ['Vacancy 1NN', 'Bulk'])
    dos_omega: Optional[np.ndarray] = None         # 3D BZ DOS frequency grid in THz (N_dos,)
    total_dos: Optional[np.ndarray] = None         # Total DOS normalized per primitive cell (N_dos,)
    pdos_channels: Optional[np.ndarray] = None     # Channel/Species PDOS array (N_dos, N_channels)
    pdos_labels: Optional[List[str]] = None        # Legend labels for PDOS channels
    zpe_ev: Optional[float] = None                 # Zero-Point Energy in eV per primitive cell

    reference_primitive: Optional[Structure] = None  # Ideal host, independent of IFC primitive
    unfolding_supercell: Optional[Structure] = None  # Actual dynamic motif, not IFC sampling cell
    gamma_only: Optional[bool] = None
    numerical_smearing_thz: Optional[float] = None
    # Populated by optional postprocessing, without changing the constructor.
    # Cartesian supercell modal velocities [q, mode, xyz], in m/s.
    velocities: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    velocity_unique: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    adp: Optional[dict[str, np.ndarray]] = field(default=None, init=False, repr=False)
    animation_files: Optional[List[Path]] = field(default=None, init=False, repr=False)

    @property
    def host_primitive(self) -> Structure:
        return self.reference_primitive if self.reference_primitive is not None else self.fc_data.primitive

    @property
    def dynamic_supercell(self) -> Structure:
        return self.unfolding_supercell if self.unfolding_supercell is not None else self.fc_data.supercell

    def save_ebs_dat(self, filename: Union[str, Path] = "phonon_ebs.dat") -> None:
        """Saves the 2D Effective Band Structure intensity array to disk."""
        out_path = Path(filename).expanduser().resolve()
        header = (
            f"CANVAS Phonon Unfolding EBS Spectral Map: {self.host_primitive.comment}\n"
            f"Dimensions: {self.ebs_map.shape} (N_omega x N_q)\n"
            f"Columns: q-points along path | Rows: Frequency omega (THz)"
        )
        np.savetxt(out_path, self.ebs_map, fmt="%.6e", header=header)
        print(f">>> [UnfoldingResult] EBS spectral map written to: '{out_path}'")

    def save_dos_dat(self, filename: Union[str, Path] = "phonon_unfolded_dos.dat") -> None:
        """
        Serializes primitive-cell-normalized total DOS and multi-channel / species PDOS
        to an aligned multi-unit ASCII table.
        """
        if self.dos_omega is None or self.total_dos is None or len(self.dos_omega) == 0:
            print(">>> [UnfoldingResult] Skipping save_dos_dat: DOS was not evaluated.")
            return

        out_path = Path(filename).expanduser().resolve()
        header_cols = ["nu(THz)", "wavenumber(cm-1)", "energy(meV)", "Total_DOS"]

        has_pdos = (
            self.pdos_channels is not None
            and self.pdos_channels.ndim == 2
            and self.pdos_channels.shape[0] == len(self.dos_omega)
        )
        n_ch = self.pdos_channels.shape[1] if has_pdos else 0

        if has_pdos:
            for idx in range(n_ch):
                raw_lbl = (
                    self.pdos_labels[idx]
                    if self.pdos_labels and idx < len(self.pdos_labels)
                    else f"Ch_{idx+1}"
                )
                clean_lbl = re.sub(r"[^A-Za-z0-9_+.-]", "_", raw_lbl).strip("_") or f"Ch_{idx+1}"
                header_cols.append(f"PDOS_{clean_lbl[:11]}")

        header_line = "# " + " ".join(f"{col:>16}" for col in header_cols)

        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(
                f"# CANVAS Unfolded Phonon Density of States (Normalized per Primitive Cell): "
                f"{self.host_primitive.comment}\n"
            )
            if self.zpe_ev is not None:
                f_out.write(f"# Zero-Point Energy (ZPE per primitive cell): {self.zpe_ev:.6f} eV\n")
            if self.pdos_labels:
                f_out.write(f"# Active PDOS Channels: {', '.join(self.pdos_labels)}\n")
            f_out.write(header_line + "\n")

            for i in range(len(self.dos_omega)):
                w_thz = float(self.dos_omega[i])
                w_cm = w_thz * THZ_TO_CM_MINUS_ONE
                w_mev = w_thz * (HBAR_PLANCK_EV_PER_THZ * 1000.0)

                row_vals = [w_thz, w_cm, w_mev, float(self.total_dos[i])]
                if has_pdos and self.pdos_channels is not None:
                    row_vals.extend(float(x) for x in self.pdos_channels[i])

                line_str = " ".join(f"{val:16.8e}" for val in row_vals)
                f_out.write(line_str + "\n")

        print(f">>> [UnfoldingResult] Unfolded density of states saved to: '{out_path}'")

    def save_report_txt(self, filename: Union[str, Path] = "phonon_unfolding_report.txt") -> None:
        """Generates a strict 80-column diagnostic execution summary report."""
        out_path = Path(filename).expanduser().resolve()
        sep = "=" * 80
        sub_sep = "-" * 80

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{sep}\n")
            f.write(f"{'CANVAS PHONON BAND UNFOLDING EXECUTION REPORT':^80}\n")
            f.write(f"{sep}\n")
            f.write(f"  Primitive Formula        : {self.host_primitive.comment}\n")
            f.write(f"  Primitive Atoms (N_pc)   : {self.host_primitive.num_atoms}\n")
            f.write(f"  Supercell Atoms (N_sc)   : {self.dynamic_supercell.num_atoms}\n")
            f.write(f"  Total Path Points (N_q)  : {len(self.q_path_dist)}\n")
            f.write(f"  Frequency Grid Points    : {len(self.w_grid)} ({self.w_grid[0]:.2f} ~ {self.w_grid[-1]:.2f} THz)\n")
            if self.channel_labels:
                f.write("  Partial EBS Convention   : W(q,mode) * actual-atom participation\n")
                f.write(f"  Projected Channels       : {', '.join(self.channel_labels)}\n")
            if self.dos_omega is not None and self.total_dos is not None and len(self.dos_omega) > 1:
                int_modes = float(np.sum(.5 * (self.total_dos[1:] + self.total_dos[:-1])
                                         * np.diff(self.dos_omega)))
                f.write(f"  Integrated DOS Modes     : {int_modes:.4f} states / primitive cell\n")
            if self.zpe_ev is not None:
                f.write(f"  Zero-Point Energy (ZPE)  : {self.zpe_ev:.6f} eV / primitive cell\n")
            f.write(f"{sub_sep}\n")
            f.write(f"{'HIGH-SYMMETRY PATH TICKS':^80}\n")
            f.write(f"{sub_sep}\n")
            for lbl, dist in zip(self.q_labels, self.q_ticks):
                f.write(f"  Node {lbl:>12} : {dist:12.6f} 1/Å\n")
            f.write(f"{sep}\n")
        print(f">>> [UnfoldingResult] Execution report saved to: '{out_path}'")

    def plot(self, filename: Union[str, Path] = "phonon_unfolding_ebs.pdf", **kwargs: Any) -> None:
        """Delegates plotting to the specialized UnfoldingPlotter."""
        from canvas.unfolding.plotter import UnfoldingPlotter
        plotter = UnfoldingPlotter(self)
        plotter.plot_ebs(filename=filename, **kwargs)

    @configured_plot
    def plot_both(
        self,
        prefix: str = "phonon",
        cmap: str = "jet",
        min_weight: float = 0.03,
        *,
        kdos_file: Optional[Union[str, Path]] = None,
        fatbands_file: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Path]:
        """
        Delegates decoupled KDOS and Fat-Bands plotting to UnfoldingPlotter.
        Automatically generates synchronized dual-panel (+ DOS) figures when DOS data is available.
        """
        from canvas.unfolding.plotter import UnfoldingPlotter
        plotter = UnfoldingPlotter(self)
        return plotter.plot_both(prefix=prefix, cmap=cmap, min_weight=min_weight,
                                 kdos_file=kdos_file, fatbands_file=fatbands_file)

    @configured_plot
    def plot_combined(
        self,
        prefix: str = "phonon",
        cmap: str = "jet",
        min_weight: float = 0.03,
    ) -> Tuple[Path, Path]:
        """
        Explicitly renders dual-panel KDOS + DOS and Fat-Bands + DOS figures.
        """
        from canvas.unfolding.plotter import UnfoldingPlotter
        plotter = UnfoldingPlotter(self)
        from canvas.io.plot_runtime import plot_config_context

        # An explicit combined export overrides the default property splitting.
        # The shared context restores the caller even if rendering fails.
        with plot_config_context(
            plotter.plot_config.with_overrides({'separate_figures': False})
        ):
            p1 = plotter.plot_kdos_with_dos(
                filename=f"{prefix}_kdos_dos.pdf", cmap=cmap
            )
            p2 = plotter.plot_fatbands_with_dos(
                filename=f"{prefix}_fatbands_dos.pdf", min_weight=min_weight
            )
            return p1, p2


__all__ = ["UnfoldingResult"]
