"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.phonon.result
Author: CANVAS Core Development Team

ARCHITECTURAL GUARD & INVARIANT CONTRACT:
-------------------------------------------------------------------------------
This file is a core data and presentation component of the CANVAS phonon suite.
All dataclasses, attributes, methods, public APIs, and visualization routines
defined herein are permanent components of the system architecture.
Future refactoring cycles are strictly prohibited from deleting, deprecating,
renaming, stubbing, or truncating any class attributes or methods.

THEORETICAL FOUNDATIONS & MATHEMATICAL FORMULATIONS:
-------------------------------------------------------------------------------
1. Quantum Harmonic Lattice Thermodynamics:
   Thermal functions integrated over physical density of states D(nu).
   Dual normalization yields values per primitive unit cell and per mole of atoms.

2. Multi-Channel AtomSelector Projections (Fat-Bands & PDOS):
   Supports declarative AtomGroup partitioning (via select_atoms, select_species,
   and spatial ranges) to aggregate modal polarization weights and partial DOS
   across user-defined structural motifs, layers, or defect neighborhoods.

3. Mode Visualization & Vector Fields:
   Generates native VESTA (.vesta) files with 3D colored vector arrows using
   the VECTR/VECTT blocks, XCrySDen animated structures (.axsf), and ExtXYZ.

4. Analytical Group Velocities & Anisotropic Atomic Displacement Parameters (ADP):
   Supports export of modal group velocities and full Brillouin-zone integrated
   ADP U_ij tensors across finite temperature intervals via AtomicDisplacementEngine.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from canvas.constants import (
    ACCELERATION_FACTOR,
    BOLTZMANN_CONSTANT_EV_K,
    BOLTZMANN_CONSTANT_J_K,
    EV_AMU_ANG2_TO_THZ,
    HBAR_PLANCK_EV_PER_THZ,
    THZ_TO_CM_MINUS_ONE,
)
from canvas.core.selector import AtomGroup
from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants

GAS_CONSTANT_R: float = 8.31446261815324
EV_TO_KJ_PER_MOL: float = 96.48533212331
AVOGADRO_CONST: float = 6.02214076e23
JOULES_PER_EV: float = 1.602176634e-19


@dataclass
class PhononResult:
    """
    Standard data contract encapsulating spectral phonon dispersion,
    modal eigenvectors, complex phases, atom-projected weights, DOS/PDOS,
    group velocities, declarative AtomGroup channels, and visualization pipelines.
    """
    q_path_dist: np.ndarray
    q_coords_frac: np.ndarray
    q_coords_cart: np.ndarray
    bands: np.ndarray
    eigenvectors: np.ndarray
    projections: np.ndarray
    q_ticks: List[float]
    q_labels: List[str]
    dos_omega: np.ndarray
    total_dos: np.ndarray
    pdos_atoms: np.ndarray
    zpe_ev: Optional[float]
    is_dynamically_stable: bool
    fc_data: StrictForceConstants
    # Cartesian [q, mode, xyz] in m/s.
    velocities: Optional[np.ndarray] = None
    temperature_k: Optional[float] = None
    atom_groups: Optional[List[AtomGroup]] = None

    @property
    def num_prim(self) -> int:
        """Returns the number of atoms in the reference primitive unit cell."""
        if hasattr(self, "fc_data") and self.fc_data is not None:
            return int(self.fc_data.primitive.num_atoms)
        if self.pdos_atoms.ndim == 2 and self.pdos_atoms.shape[1] > 0:
            return int(self.pdos_atoms.shape[1])
        return max(1, self.bands.shape[1] // 3)

    @property
    def channel_labels(self) -> Optional[List[str]]:
        """Returns human-readable labels for active AtomSelector projection groups."""
        if self.atom_groups and len(self.atom_groups) > 0:
            return [grp.label for grp in self.atom_groups]
        return None

    @property
    def channel_projections(self) -> Optional[np.ndarray]:
        """
        Aggregates atomic modal projections into multi-channel weights according
        to active AtomGroup selections.

        Returns:
            Optional[np.ndarray]: Array of shape (N_q, dim, N_channels) if atom_groups
            are active, otherwise None.
        """
        if not self.atom_groups or len(self.atom_groups) == 0:
            return None
        num_q, dim, num_atoms = self.projections.shape
        n_ch = len(self.atom_groups)
        ch_proj = np.zeros((num_q, dim, n_ch), dtype=np.float64)
        for ch_idx, grp in enumerate(self.atom_groups):
            valid_idx = [int(i) for i in grp.indices if 0 <= int(i) < num_atoms]
            if valid_idx:
                ch_proj[:, :, ch_idx] = np.sum(self.projections[:, :, valid_idx], axis=2)
        return ch_proj

    @property
    def channel_pdos(self) -> Optional[np.ndarray]:
        """
        Aggregates site-resolved partial DOS into multi-channel PDOS curves
        according to active AtomGroup selections.

        Returns:
            Optional[np.ndarray]: Array of shape (N_omega, N_channels) if atom_groups
            and DOS data are populated, otherwise None.
        """
        if (
            not self.atom_groups
            or len(self.atom_groups) == 0
            or self.pdos_atoms.ndim != 2
            or len(self.dos_omega) == 0
        ):
            return None
        num_omega, num_atoms = self.pdos_atoms.shape
        n_ch = len(self.atom_groups)
        ch_dos = np.zeros((num_omega, n_ch), dtype=np.float64)
        for ch_idx, grp in enumerate(self.atom_groups):
            valid_idx = [int(i) for i in grp.indices if 0 <= int(i) < num_atoms]
            if valid_idx:
                ch_dos[:, ch_idx] = np.sum(self.pdos_atoms[:, valid_idx], axis=1)
        return ch_dos

    # =========================================================================
    # 1. Quantum Statistical Thermodynamics (Dual Normalization)
    # =========================================================================
    def participation(self, *, displacement=False, tolerance_thz=1e-5):
        """Resolve PR and IPR by q point and branch, including degeneracies."""
        from canvas.phonon.localization import participation

        masses = None
        if displacement:
            masses = getattr(self, "atomic_masses", None)
            if masses is None:
                masses = self.fc_data.primitive.masses
        gaps = np.isnan(self.q_coords_frac).all(axis=1)
        if not gaps.any():
            return participation(
                self.eigenvectors, self.bands, masses=masses, tolerance_thz=tolerance_thz
            )
        if not (np.isnan(self.bands[gaps]).all()
                and np.isnan(self.eigenvectors[gaps]).all() and (~gaps).any()):
            raise ValueError("Inconsistent phonon path separators.")
        values = participation(
            self.eigenvectors[~gaps], self.bands[~gaps],
            masses=masses, tolerance_thz=tolerance_thz,
        )
        for name, data in values.items():
            values[name] = np.full((len(gaps), *data.shape[1:]), np.nan)
            values[name][~gaps] = data
        return values

    def compute_thermal_properties(
        self,
        temperatures: Optional[Sequence[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute harmonic Cv, F, U and S from a DOS in cycles per picosecond.

        The DOS is expressed in states/THz per primitive cell.  Consequently
        the integral over frequency must contain 3*N_primitive states.  Every
        integral below uses the actual (possibly nonuniform) frequency grid.

        The constant HBAR_PLANCK_EV_PER_THZ is interpreted as h in eV/THz,
        i.e. the energy quantum for a *cyclic* phonon frequency in THz.
        This is the convention already used by the band/DOS exporters.

        Returned dictionary keys and their legacy units are unchanged:
          Cv, S_vib: J/(mol of primitive cells K)
          F_vib, U_vib: kJ/(mol of primitive cells)
          Cv_per_cell: eV/(primitive cell K)
          F_vib_ev, U_vib_ev: eV/primitive cell
        """
        frequency = np.asarray(self.dos_omega, dtype=np.float64)
        density = np.asarray(self.total_dos, dtype=np.float64)
        if frequency.ndim != 1 or density.ndim != 1 or frequency.size < 2:
            raise RuntimeError("[PhononResult] A frequency-resolved DOS is required.")
        if frequency.shape != density.shape:
            raise ValueError("[PhononResult] DOS frequency/density shape mismatch.")
        if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(density)):
            raise ValueError("[PhononResult] DOS contains NaN or Inf.")
        if np.any(np.diff(frequency) <= 0):
            raise ValueError("[PhononResult] DOS frequencies must be strictly increasing.")
        if np.min(density) < -1e-8 * max(1.0, float(np.max(np.abs(density)))):
            raise ValueError("[PhononResult] DOS contains significantly negative weights.")
        if not self.is_dynamically_stable:
            raise ValueError(
                "[PhononResult] Harmonic thermodynamics are undefined for "
                "significantly imaginary phonon modes."
            )
        density = np.maximum(density, 0.0)
        if temperatures is None:
            t_grid = np.linspace(0.0, 1000.0, 101, dtype=np.float64)
        else:
            t_grid = np.atleast_1d(np.asarray(temperatures, dtype=np.float64))
        if t_grid.ndim != 1 or not np.all(np.isfinite(t_grid)) or np.any(t_grid < 0):
            raise ValueError("[PhononResult] Temperatures must be a 1D nonnegative finite array.")

        # Zero-frequency translational modes carry no finite-volume ZPE.
        # Integrating from the original DOS grid, rather than discarding
        # frequencies below an arbitrary threshold, avoids a low-T bias.
        w_phys = np.maximum(frequency, 0.0)
        energy = HBAR_PLANCK_EV_PER_THZ * w_phys
        zpe_integral = 0.5 * float(np.trapz(energy * density, frequency))
        zpe_val_ev = zpe_integral if self.zpe_ev is None else float(self.zpe_ev)
        if not np.isfinite(zpe_val_ev) or zpe_val_ev < 0:
            raise ValueError("[PhononResult] Invalid zero-point energy.")

        cv_arr = np.zeros_like(t_grid)
        f_arr_ev = np.full_like(t_grid, zpe_val_ev)
        u_arr_ev = np.full_like(t_grid, zpe_val_ev)
        s_arr = np.zeros_like(t_grid)
        num_prim = self.num_prim

        for idx, temp in enumerate(t_grid):
            if temp == 0:
                continue
            x = energy / (BOLTZMANN_CONSTANT_EV_K * temp)
            # At zero frequency, the continuous harmonic limits are
            # Cv/kB -> 1, thermal U -> kBT, and F has a log singularity.
            # A physically meaningful continuous DOS has zero integrated
            # weight at exactly nu=0.  For numerical meshes use the smallest
            # positive mesh frequency to evaluate the limiting logarithm.
            positive_x = x[x > 0]
            if positive_x.size == 0:
                raise ValueError("[PhononResult] DOS has no positive-frequency support.")
            x_safe = np.maximum(x, max(float(np.min(positive_x)) * 0.5, 1e-12))
            # Exponentially stable Bose kernels (no exp(x) overflow).
            large = x_safe > 50.0
            n_bose = np.zeros_like(x_safe)
            n_bose[~large] = 1.0 / np.expm1(x_safe[~large])
            n_bose[large] = np.exp(-x_safe[large]) / (1.0 - np.exp(-x_safe[large]))
            cv_kernel = x_safe**2 * n_bose * (n_bose + 1.0)
            log_one_minus_exp = np.log(-np.expm1(-x_safe))
            cv_arr[idx] = GAS_CONSTANT_R * np.trapz(density * cv_kernel, frequency)
            thermal_u = np.trapz(density * energy * n_bose, frequency)
            u_arr_ev[idx] += float(thermal_u)
            f_arr_ev[idx] += float(
                BOLTZMANN_CONSTANT_EV_K * temp *
                np.trapz(density * log_one_minus_exp, frequency)
            )
            entropy_kernel = x_safe * n_bose - log_one_minus_exp
            s_arr[idx] = GAS_CONSTANT_R * np.trapz(density * entropy_kernel, frequency)

        cv_per_cell = (cv_arr / AVOGADRO_CONST) / JOULES_PER_EV
        f_vib_cell = f_arr_ev * EV_TO_KJ_PER_MOL
        u_vib_cell = u_arr_ev * EV_TO_KJ_PER_MOL
        return {
            "T": t_grid,
            "Cv": cv_arr,
            "Cv_per_atom": cv_arr / float(num_prim),
            "Cv_per_cell": cv_per_cell,
            "F_vib": f_vib_cell,
            "F_vib_per_atom": f_vib_cell / float(num_prim),
            "F_vib_ev": f_arr_ev,
            "U_vib": u_vib_cell,
            "U_vib_per_atom": u_vib_cell / float(num_prim),
            "U_vib_ev": u_arr_ev,
            "S_vib": s_arr,
            "S_vib_per_atom": s_arr / float(num_prim),
            "zpe_ev": float(zpe_val_ev),
            "zpe_ev_atom": float(zpe_val_ev / num_prim),
            "dulong_petit_limit": float(3.0 * num_prim * GAS_CONSTANT_R),
            "dulong_petit_limit_atom": float(3.0 * GAS_CONSTANT_R),
        }

    def save_thermo_dat(
        self,
        filename: str = "phonon_thermo.dat",
        temperatures: Optional[Sequence[float]] = None,
    ) -> None:
        """Serializes harmonic thermodynamic functions into an aligned ASCII table."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f_out:
            self._write_thermo_dat(f_out, temperatures)
        print(f">>> [PhononResult] Thermodynamic data table saved to: '{out_path}'")

    def _write_thermo_dat(self, f_out, temperatures=None):
        """Stream the numerical table to the supplied text sink."""
        thermo = self.compute_thermal_properties(temperatures=temperatures)
        nat = self.num_prim

        header_cols = [
            "T(K)", "Cv(cell)", "Cv(atom)", "S(cell)", "S(atom)",
            "F(cell)", "F(atom)", "U(cell)", "U(atom)",
        ]
        units_cols = [
            "", "J/(mol*K)", "J/(mol*K)", "J/(mol*K)", "J/(mol*K)",
            "kJ/mol", "kJ/mol", "kJ/mol", "kJ/mol",
        ]

        header_line = "# " + " ".join(f"{col:>14}" for col in header_cols)
        units_line = "# " + " ".join(f"{col:>14}" for col in units_cols)

        f_out.write(f"# CANVAS Phonon Lattice Thermodynamic Properties: {self.fc_data.primitive.comment}\n")
        f_out.write(f"# Primitive Cell Atom Count: {nat}\n")
        f_out.write(
            f"# Zero-Point Energy (ZPE)  : {thermo['zpe_ev']:.8f} eV/cell "
            f"({thermo['zpe_ev_atom']:.8f} eV/atom)\n"
        )
        f_out.write(
            f"# Dulong-Petit Cv Limit    : {thermo['dulong_petit_limit']:.4f} J/(mol-cell*K) | "
            f"{thermo['dulong_petit_limit_atom']:.4f} J/(mol-atom*K)\n"
        )
        f_out.write(f"# Method Formulation       : Harmonic BZ Density-of-States Quantum Integration\n")
        f_out.write(f"#{'-' * 132}\n")
        f_out.write(header_line + "\n")
        f_out.write(units_line + "\n")
        f_out.write(f"#{'-' * 132}\n")

        for i in range(len(thermo["T"])):
            row = [
                thermo["T"][i],
                thermo["Cv"][i],
                thermo["Cv_per_atom"][i],
                thermo["S_vib"][i],
                thermo["S_vib_per_atom"][i],
                thermo["F_vib"][i],
                thermo["F_vib_per_atom"][i],
                thermo["U_vib"][i],
                thermo["U_vib_per_atom"][i],
            ]
            line_str = " ".join(f"{val:14.6f}" for val in row)
            f_out.write(line_str + "\n")


    def plot_thermal_properties(
        self,
        filename: str = "phonon_thermo.pdf",
        temperatures: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> None:
        from canvas.phonon.plotter import PhononPlotter
        plotter = PhononPlotter(self)
        plotter.plot_thermal_properties(filename=filename, temperatures=temperatures, **kwargs)

    # =========================================================================
    # 2. Interatomic Force Constants (IFC) Serialization (.txt / .npz)
    # =========================================================================
    def save_force_constants(self, filename: str = "force_constants.txt") -> None:
        out_path = Path(filename).expanduser().resolve()
        if out_path.suffix.lower() == ".npz":
            self.fc_data.save_npz(out_path)
        elif out_path.suffix.lower() in (".h5", ".hdf5") or (
            out_path.name.upper() == "FORCE_CONSTANTS"
        ):
            self.fc_data.save_phonopy(out_path)
        else:
            self.fc_data.save_phonopy_format(out_path)

    # =========================================================================
    # 3. Spectral Data Serialization Engines (.dat / .txt)
    # =========================================================================
    def save_band_dat(self, filename: str = "phonon_band.dat") -> None:
        dim = self.bands.shape[1]
        header_cols = [
            "q_dist(1/A)", "q_frac_x", "q_frac_y", "q_frac_z",
            "q_cart_x", "q_cart_y", "q_cart_z",
        ] + [f"Band_{i+1}(THz)" for i in range(dim)]

        header_line = "# " + " ".join(f"{col:>14}" for col in header_cols)
        out_path = Path(filename).expanduser().resolve()
        temp_str = f" | T = {self.temperature_k:.1f} K" if self.temperature_k is not None else " | T = 0 K (Static)"

        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"# CANVAS Phonon Dispersion Band Data: {self.fc_data.primitive.comment}{temp_str}\n")
            f_out.write(header_line + "\n")

            for i in range(len(self.q_path_dist)):
                if np.isnan(self.bands[i, 0]):
                    f_out.write("\n")
                    continue

                row_vals = [
                    self.q_path_dist[i],
                    self.q_coords_frac[i, 0],
                    self.q_coords_frac[i, 1],
                    self.q_coords_frac[i, 2],
                    self.q_coords_cart[i, 0],
                    self.q_coords_cart[i, 1],
                    self.q_coords_cart[i, 2],
                ] + list(self.bands[i])

                line_str = " ".join(f"{val:14.6f}" for val in row_vals)
                f_out.write(line_str + "\n")

        print(f">>> [PhononResult] Band dispersion data saved to: '{out_path}'")

    def save_dos_dat(self, filename: str = "phonon_dos.dat") -> None:
        """
        Exports total DOS, site-resolved atomic PDOS, and optional multi-channel
        AtomGroup PDOS columns to an aligned ASCII table.
        """
        if len(self.dos_omega) == 0:
            print(">>> [PhononResult] Skipping save_dos_dat: DOS was not computed.")
            return

        num_prim = self.fc_data.primitive.num_atoms
        elements = self.fc_data.primitive.elements
        out_path = Path(filename).expanduser().resolve()

        ch_pdos = self.channel_pdos
        ch_labels = self.channel_labels

        header_cols = ["nu(THz)", "wavenumber(cm-1)", "energy(meV)", "Total_DOS"] + [
            f"PDOS_{elements[kp]}_{kp+1}" for kp in range(num_prim)
        ]
        if ch_pdos is not None and ch_labels is not None:
            for lbl in ch_labels:
                clean_lbl = re.sub(r"[^A-Za-z0-9_+.-]", "", lbl) or "Group"
                header_cols.append(f"Ch_{clean_lbl[:12]}")

        header_line = "# " + " ".join(f"{col:>16}" for col in header_cols)

        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"# CANVAS Phonon Density of States: {self.fc_data.primitive.comment}\n")
            if ch_labels:
                f_out.write(f"# Active Projection Channels: {', '.join(ch_labels)}\n")
            f_out.write(header_line + "\n")

            for i in range(len(self.dos_omega)):
                w_thz = self.dos_omega[i]
                w_cm = w_thz * THZ_TO_CM_MINUS_ONE
                w_mev = w_thz * (HBAR_PLANCK_EV_PER_THZ * 1000.0)

                row_vals = [w_thz, w_cm, w_mev, self.total_dos[i]] + list(self.pdos_atoms[i])
                if ch_pdos is not None:
                    row_vals.extend(list(ch_pdos[i]))

                line_str = " ".join(f"{val:16.8e}" for val in row_vals)
                f_out.write(line_str + "\n")

        print(f">>> [PhononResult] Density of states data saved to: '{out_path}'")

    def save_group_velocity_dat(self, filename: str = "phonon_velocity.dat") -> None:
        """
        Exports phonon group velocity magnitudes |v_g| (m/s) along the reciprocal path.
        """
        if self.velocities is None:
            print(">>> [PhononResult] Skipping save_group_velocity_dat: Velocities were not evaluated.")
            return

        dim = self.bands.shape[1]
        out_path = Path(filename).expanduser().resolve()
        header_cols = [
            "q_dist(1/A)", "q_frac_x", "q_frac_y", "q_frac_z",
        ] + [f"|Vg|_{i+1}(m/s)" for i in range(dim)]
        header_line = "# " + " ".join(f"{col:>16}" for col in header_cols)

        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"# CANVAS Phonon Group Velocity Spectra: {self.fc_data.primitive.comment}\n")
            f_out.write(header_line + "\n")

            for i in range(len(self.q_path_dist)):
                if np.isnan(self.bands[i, 0]):
                    f_out.write("\n")
                    continue

                v_mags = [float(np.linalg.norm(self.velocities[i, m])) for m in range(dim)]
                row_vals = [
                    self.q_path_dist[i],
                    self.q_coords_frac[i, 0],
                    self.q_coords_frac[i, 1],
                    self.q_coords_frac[i, 2],
                ] + v_mags

                line_str = " ".join(f"{val:16.6f}" for val in row_vals)
                f_out.write(line_str + "\n")

        print(f">>> [PhononResult] Group velocity spectra saved to: '{out_path}'")

    def save_modes_txt(self, filename: str = "phonon_modes.txt") -> None:
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f_out:
            self._write_modes_txt(f_out)
        print(f">>> [PhononResult] Diagnostic modes report saved to: '{out_path}'")

    def _write_modes_txt(self, f_out):
        """Stream the numerical table to the supplied text sink."""
        num_prim = self.fc_data.primitive.num_atoms
        elements = self.fc_data.primitive.elements
        dim = self.bands.shape[1]

        sep = "=" * 90
        d_sep = "-" * 90

        f_out.write(f"{sep}\n")
        f_out.write(f"{'CANVAS PHONON MODAL EIGENVALUES, PHASES & POLARIZATIONS':^90}\n")
        f_out.write(f"{'System: ' + self.fc_data.primitive.comment:^90}\n")
        f_out.write(f"{sep}\n\n")

        f_out.write("Supercell convergence unverified. Compare matched spectra "
                    "with a larger supercell.\n")
        point_counter = 0
        for i in range(len(self.q_path_dist)):
            if np.isnan(self.bands[i, 0]):
                f_out.write(f"\n{'>>> DISCONTINUOUS BRANCH JUMP / PEN-UP INTERRUPT <<<':^90}\n\n")
                continue

            point_counter += 1
            q_f = self.q_coords_frac[i]
            q_c = self.q_coords_cart[i]
            q_dist = self.q_path_dist[i]

            f_out.write(f"{d_sep}\n")
            f_out.write(
                f"Q-POINT #{point_counter:04d} | Path Dist: {q_dist:10.5f} 1/Angstrom\n"
                f"  Fractional Coordinates : [ {q_f[0]:9.5f}, {q_f[1]:9.5f}, {q_f[2]:9.5f} ]\n"
                f"  Cartesian Coordinates  : [ {q_c[0]:9.5f}, {q_c[1]:9.5f}, {q_c[2]:9.5f} ] 1/Angstrom\n"
            )
            f_out.write(f"{d_sep}\n")

            for m in range(dim):
                freq_thz = self.bands[i, m]
                freq_cm = freq_thz * THZ_TO_CM_MINUS_ONE
                freq_mev = freq_thz * (HBAR_PLANCK_EV_PER_THZ * 1000.0)

                f_out.write(
                    f"\n  Mode #{m+1:02d} | Frequency: {freq_thz:11.4f} THz  | "
                    f"{freq_cm:10.2f} cm^-1  | {freq_mev:10.3f} meV\n"
                )
                f_out.write(
                    f"    {'Atom':<6} {'Elem':<5} {'Dir':<4} {'Re[e]':>11} {'Im[e]':>11} "
                    f"{'Amplitude':>11} {'Phase(rad)':>11} {'Phase(deg)':>11} {'Weight(%)':>10}\n"
                )
                f_out.write(f"    {'-'*82}\n")

                e_vec = self.eigenvectors[i, :, m]
                directions = ["x", "y", "z"]

                for kp in range(num_prim):
                    weight_atom = self.projections[i, m, kp] * 100.0
                    for alpha_idx, alpha_name in enumerate(directions):
                        comp = e_vec[3 * kp + alpha_idx]
                        re_val = float(np.real(comp))
                        im_val = float(np.imag(comp))
                        amp = float(np.abs(comp))
                        phase_rad = float(np.angle(comp))
                        phase_deg = math.degrees(phase_rad)

                        kp_str = f"{kp+1}" if alpha_idx == 0 else ""
                        el_str = elements[kp] if alpha_idx == 0 else ""
                        wt_str = f"{weight_atom:8.2f}" if alpha_idx == 0 else ""

                        f_out.write(
                            f"    {kp_str:<6} {el_str:<5} {alpha_name:<4} "
                            f"{re_val:11.5f} {im_val:11.5f} {amp:11.5f} "
                            f"{phase_rad:11.4f} {phase_deg:11.2f} {wt_str:>10}\n"
                        )
            f_out.write("\n")


    def save_modes_with_irreps(
        self,
        filename: str = "phonon_modes_irreps.txt",
        print_gamma_to_stdout: bool = True,
    ) -> None:
        """
        Exports consolidated physical phonon modes, degeneracies, Mulliken irreducible
        representation labels, and group-theoretical representation decompositions
        (Gamma_acoustic, Gamma_optical, Gamma_total) to file and terminal stdout.
        """
        import sys
        out_path = Path(filename).expanduser().resolve()

        classifier = None
        initialization_error = None
        try:
            from canvas.phonon.classifier import PhononIrrepsClassifier
            classifier = PhononIrrepsClassifier(
                self.fc_data.primitive, symprec=1e-3, q_atol=1e-2
            )
        except Exception as err:
            sys.stderr.write(f">>> [WARNING] PhononIrrepsClassifier init failed: {err}\n")
            initialization_error = str(err)

        sep = "-" * 80
        gamma_stdout_lines: List[str] = []
        gamma_printed = False

        with open(out_path, "w", encoding="utf-8") as f_out:
            point_counter = 0

            for i in range(len(self.q_path_dist)):
                if np.isnan(self.bands[i, 0]):
                    f_out.write(f"\n{sep}\n")
                    f_out.write(f"{'DISCONTINUOUS BRANCH JUMP / PEN-UP':^80}\n")
                    f_out.write(f"{sep}\n\n")
                    continue

                point_counter += 1
                q_f = self.q_coords_frac[i]
                q_c = self.q_coords_cart[i]
                q_dist = self.q_path_dist[i]
                freqs_q = self.bands[i]
                evecs_q = self.eigenvectors[i]

                is_gamma = bool(np.max(np.abs(q_f - np.rint(q_f))) < 1e-7)

                failure = initialization_error
                subspace_res = None
                if classifier is not None:
                    try:
                        if hasattr(classifier, "classify_subspaces"):
                            subspace_res = classifier.classify_subspaces(
                                q_cart=q_c,
                                frequencies=freqs_q,
                                eigenvectors=evecs_q,
                                degenerate_tol=0.05,
                            )
                        else:
                            raw_list = classifier.classify_modes(
                                q_cart=q_c,
                                frequencies=freqs_q,
                                eigenvectors=evecs_q,
                                degenerate_tol=0.05,
                            )
                            subspace_res = {
                                "pointgroup": raw_list[0].get("pointgroup", "N/A") if raw_list else "N/A",
                                "is_gamma": is_gamma,
                                "modes": [
                                    {
                                        "mode_index": idx + 1,
                                        "frequency": item["frequency"],
                                        "degeneracy": item["degeneracy"],
                                        "ir_label": item.get("raw_ir_label", item["ir_label"]),
                                        "nature": item.get("nature", "Acoustic" if idx == 0 else "Optical"),
                                        "irrep_status": item.get("irrep_status", "assigned"),
                                        "irrep_reason": item.get("irrep_reason", ""),
                                        "cluster_modes": item.get("cluster_modes"),
                                        "subspace_residual": item.get("subspace_residual"),
                                        "little_group_order": item.get("little_group_order"),
                                        "irrep_convention": item.get("irrep_convention", ""),
                                    }
                                    for idx, item in enumerate(raw_list)
                                ],
                                "gamma_acoustic": raw_list[0].get("gamma_acoustic", "N/A") if raw_list else "N/A",
                                "gamma_optical": raw_list[0].get("gamma_optical", "N/A") if raw_list else "N/A",
                                "gamma_total": raw_list[0].get("gamma_total", "N/A") if raw_list else "N/A",
                            }
                    except Exception as err:
                        sys.stderr.write(f">>> [WARNING] Irreps classification failed at q #{point_counter}: {err}\n")
                        failure = str(err)
                        subspace_res = None

                pg_str = subspace_res["pointgroup"] if subspace_res else "N/A"
                loc_tag = "Gamma" if is_gamma else f"Q #{point_counter:04d}"

                block_lines: List[str] = []
                f_out.write(
                    f"Q-POINT #{point_counter:04d} | Path Dist: {q_dist:10.5f} 1/Angstrom\n"
                    f"  q_frac = [ {q_f[0]:9.5f}, {q_f[1]:9.5f}, {q_f[2]:9.5f} ]\n"
                    f"  q_cart = [ {q_c[0]:9.5f}, {q_c[1]:9.5f}, {q_c[2]:9.5f} ] 1/Angstrom\n"
                )

                block_lines.append(f"Point Group at {loc_tag}: {pg_str}")
                if failure:
                    block_lines.append(f"Irrep diagnostic: {failure}")
                if subspace_res is not None:
                    modes = subspace_res.get("modes", [])
                    if modes and modes[0].get("little_group_order"):
                        block_lines.append(
                            f"Little-group representatives: {modes[0]['little_group_order']}"
                        )
                    for mode in modes:
                        members = mode.get("cluster_modes")
                        if members and mode["mode_index"] == members[0]:
                            residual = mode["subspace_residual"]
                            block_lines.append(
                                f"Modes {members} subspace residual: {residual:.8e}"
                                + (f" ({mode['irrep_reason']})" if mode["irrep_reason"] else "")
                            )
                    reasons = sorted({m.get("irrep_reason", "")
                                      for m in subspace_res.get("modes", [])
                                      if m.get("irrep_reason")})
                    if reasons:
                        block_lines.append("Irrep diagnostic: " + "; ".join(reasons))
                    if any(m.get("irrep_status") == "unresolved"
                           for m in subspace_res.get("modes", [])):
                        block_lines.append("Degeneracy '?' means unresolved symmetry, not a singlet.")
                    if any(m.get("irrep_status") == "reducible_subspace"
                           for m in subspace_res.get("modes", [])):
                        block_lines.append("Composite labels describe a mixed subspace; degeneracy is its size.")
                if subspace_res is not None and any(
                    m.get("irrep_convention") == "space_group_small_representation"
                    for m in subspace_res.get("modes", [])
                ):
                    block_lines.append("Labels: space-group small representations in the input primitive setting.")
                    block_lines.append("ρ numbers follow dimension and character order of the primitive rotations.")
                elif not is_gamma:
                    block_lines.append("Labels: translation-reduced little co-group (standard setting).")
                block_lines.append(sep)
                if is_gamma:
                    block_lines.append(
                        " Mode | Frequency (THz) | Degeneracy | Irrep Label (Optical/Acoustic)"
                    )
                else:
                    block_lines.append(
                        " Mode | Frequency (THz) | Degeneracy | Irrep Label"
                    )
                block_lines.append(sep)

                if subspace_res is not None and "modes" in subspace_res:
                    for m_info in subspace_res["modes"]:
                        m_idx = m_info["mode_index"]
                        f_val = m_info["frequency"]
                        deg_val = m_info["degeneracy"]
                        deg_display = str(deg_val) if deg_val > 0 else "?"
                        ir_lbl = m_info["ir_label"]
                        nature = m_info["nature"]

                        if is_gamma:
                            lbl_col = f"{ir_lbl:<3} ({nature})"
                        else:
                            lbl_col = f"{ir_lbl}"

                        block_lines.append(
                            f" #{m_idx:02d}  | {f_val:15.4f} | {deg_display:^10} | {lbl_col}"
                        )

                    block_lines.append(sep)
                    if is_gamma:
                        block_lines.append("Acoustic representation:")
                        block_lines.append(f"    Γ_acoustic = {subspace_res['gamma_acoustic']}")
                        block_lines.append("")
                        block_lines.append("Optical representation:")
                        block_lines.append(f"    Γ_optical = {subspace_res['gamma_optical']}")
                        block_lines.append("")
                        block_lines.append("Total representation:")
                        block_lines.append(f"    Γ_total = {subspace_res['gamma_total']}")
                        block_lines.append(sep)
                else:
                    for m in range(len(freqs_q)):
                        block_lines.append(
                            f" #{m+1:02d}  | {freqs_q[m]:15.4f} | {'?':^10} | N/A"
                        )
                    block_lines.append(sep)

                block_text = "\n".join(block_lines) + "\n\n"
                f_out.write(block_text)

                if is_gamma and not gamma_printed:
                    gamma_stdout_lines = block_lines
                    gamma_printed = True

        print(f">>> [PhononResult] Phonon modes and irreps table saved to: '{out_path}'")
        if print_gamma_to_stdout and gamma_stdout_lines:
            sys.stdout.write("\n".join(gamma_stdout_lines) + "\n")
            sys.stdout.flush()

    # =========================================================================
    # 4. Anisotropic Atomic Displacement Parameters (ADP / Debye-Waller)
    # =========================================================================
    def compute_atomic_displacement_parameters(
        self,
        temperatures: Optional[Sequence[float]] = None,
        mesh: Tuple[int, int, int] = (16, 16, 16),
    ) -> Dict[str, Any]:
        """
        Integrates the anisotropic mean-square displacement tensor U_ij (Angstrom^2)
        and isotropic thermal parameter B_iso = (8*pi^2 / 3) * Tr(U) across the BZ
        by delegating to the certified AtomicDisplacementEngine.
        """
        if temperatures is None:
            t_grid = np.array([100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float64)
        else:
            t_grid = np.asarray(temperatures, dtype=np.float64)

        from canvas.phonon.adp import AtomicDisplacementEngine
        from canvas.phonon.solver import StrictPhononSolver

        solver = StrictPhononSolver(
            self.fc_data, quiet=True,
            nac=getattr(self, "nac", None),
            masses=getattr(self, "atomic_masses", None),
        )
        adp_engine = AtomicDisplacementEngine(solver=solver, mesh=mesh)
        adp_res = adp_engine.compute_adp_tensors(temperatures=t_grid)

        return {
            "temperatures": adp_res["T"],
            "T": adp_res["T"],
            "U": adp_res["U_cart"],
            "U_cart": adp_res["U_cart"],
            "msd": adp_res["msd"],
            "u_cif": adp_res["u_cif"],
            "elements": self.fc_data.primitive.elements,
        }

    def save_adp_txt(
        self,
        filename: str = "phonon_adp.txt",
        temperatures: Optional[Sequence[float]] = None,
        mesh: Tuple[int, int, int] = (16, 16, 16),
    ) -> None:
        """
        Emits an aligned 80-column diagnostic report of temperature-dependent ADP tensors.
        """
        adp_data = self.compute_atomic_displacement_parameters(temperatures=temperatures, mesh=mesh)
        t_arr = adp_data["temperatures"]
        u_arr = adp_data["U"]
        elems = adp_data["elements"]
        out_path = Path(filename).expanduser().resolve()

        sep = "=" * 80
        d_sep = "-" * 80

        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"{sep}\n")
            f_out.write(f"{'CANVAS ANISOTROPIC ATOMIC DISPLACEMENT PARAMETERS (ADP)':^80}\n")
            f_out.write(f"{'Units: U_ij in Angstrom^2, B_iso = (8*pi^2/3)*Tr(U) in Angstrom^2':^80}\n")
            f_out.write(f"{sep}\n\n")

            for t_idx, temp in enumerate(t_arr):
                f_out.write(f"TEMPERATURE: {temp:8.2f} K\n")
                f_out.write(f"{d_sep}\n")
                f_out.write(
                    f" {'Atom':<6} {'Elem':<6} {'U_11':>10} {'U_22':>10} {'U_33':>10} "
                    f"{'U_12':>10} {'U_13':>10} {'U_23':>10} {'B_iso':>10}\n"
                )
                f_out.write(f"{d_sep}\n")

                for kp in range(len(elems)):
                    u = u_arr[t_idx, kp]
                    b_iso = (8.0 * math.pi**2 / 3.0) * float(np.trace(u))
                    f_out.write(
                        f" {kp+1:<6d} {elems[kp]:<6} {u[0,0]:10.5f} {u[1,1]:10.5f} {u[2,2]:10.5f} "
                        f"{u[0,1]:10.5f} {u[0,2]:10.5f} {u[1,2]:10.5f} {b_iso:10.4f}\n"
                    )
                f_out.write(f"{d_sep}\n\n")

        print(f">>> [PhononResult] Anisotropic displacement report saved to: '{out_path}'")

    # =========================================================================
    # 5. Visual Mode Animation & 3D Vector Generators (.vesta / .axsf / .extxyz)
    # =========================================================================
    @staticmethod
    def parse_band_selection(val: Any, total_modes: int) -> List[int]:
        """
        Parses band selections supporting integers, comma-separated lists,
        ranges ('1:3', '4-6'), and wildcards ('all', ':').
        """
        if val is None:
            return []
        if isinstance(val, (list, tuple, np.ndarray)):
            res = []
            for item in val:
                res.extend(PhononResult.parse_band_selection(item, total_modes))
            return sorted(list(set(res)))

        val_str = str(val).strip().lower()
        if val_str in ("all", ":", "*"):
            return list(range(1, total_modes + 1))

        selected = set()
        for token in val_str.replace(" ", "").split(","):
            if ":" in token or "-" in token:
                sep = ":" if ":" in token else "-"
                parts = token.split(sep, 1)
                s = int(parts[0]) if parts[0] else 1
                e = int(parts[1]) if parts[1] else total_modes
                selected.update(range(s, e + 1))
            elif token.isdigit():
                selected.add(int(token))

        return sorted([b for b in selected if 1 <= b <= total_modes])

    def parse_qpoint_indices(self, val: Any) -> List[Tuple[int, str, np.ndarray]]:
        """
        Resolves q-point selection into a list of tuples: (q_idx, label, q_cart).
        If 'all' is passed, restricts output strictly to high-symmetry node vertices.
        """
        val_str = str(val).strip()

        if val_str.lower() in ("all", ":", "*"):
            nodes = []
            for tick_idx, tick_dist in enumerate(self.q_ticks):
                closest_idx = int(np.argmin(np.abs(self.q_path_dist - tick_dist)))
                lbl = self.q_labels[tick_idx] if tick_idx < len(self.q_labels) else f"Q{closest_idx+1}"
                clean_lbl = re.sub(r"[\$\\{}]", "", lbl).replace("mathrm", "").replace("|", "_").strip()
                nodes.append((closest_idx, clean_lbl, self.q_coords_cart[closest_idx]))
            return nodes

        def normalized_label(text):
            clean = re.sub(r"[\$\\{}]", "", text)
            return re.sub("mathrm", "", clean, flags=re.IGNORECASE).strip().upper()

        clean_val = normalized_label(val_str)
        gamma_aliases = {"G", "GAMMA", "Γ"}
        for tick_idx, lbl in enumerate(self.q_labels):
            raw_lbl = normalized_label(lbl)
            if clean_val == raw_lbl or (
                clean_val in gamma_aliases and raw_lbl in gamma_aliases
            ):
                tick_dist = self.q_ticks[tick_idx]
                closest_idx = int(np.argmin(np.abs(self.q_path_dist - tick_dist)))
                return [(closest_idx, "G" if clean_val in gamma_aliases else raw_lbl, self.q_coords_cart[closest_idx])]

        if val_str.isdigit():
            idx = int(val_str) - 1
            idx_clamped = max(0, min(idx, len(self.q_path_dist) - 1))
            return [(idx_clamped, f"q{idx_clamped+1}", self.q_coords_cart[idx_clamped])]

        nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", val_str)]
        if len(nums) == 3:
            q_target_cart = np.array(nums) @ self.fc_data.primitive.reciprocal_lattice
            closest_idx = int(np.argmin(np.linalg.norm(self.q_coords_cart - q_target_cart, axis=1)))
            return [(closest_idx, f"q_{nums[0]:.2f}_{nums[1]:.2f}_{nums[2]:.2f}", self.q_coords_cart[closest_idx])]

        return [(0, "G", self.q_coords_cart[0])]

    def export_mode_visualization(
        self,
        band_spec: Any,
        qpoint_spec: Any = "G",
        fmt: str = "vesta",
        scale: float = 1.0,
        prefix: str = "",
    ) -> List[Path]:
        """
        Exports 3D normal-mode visualizer files with polarization displacement vectors.
        """
        dim = self.bands.shape[1]
        bands_to_export = self.parse_band_selection(band_spec, dim)
        qpoints_to_export = self.parse_qpoint_indices(qpoint_spec)
        p = f"{prefix}_" if prefix else ""
        fmt_clean = fmt.strip().lower()

        created_files: List[Path] = []
        prim = self.fc_data.primitive
        lattice = prim.lattice
        elements = prim.elements
        frac_coords = prim.frac_coords
        num_prim = prim.num_atoms

        for q_idx, q_lbl, _ in qpoints_to_export:
            for b_idx in bands_to_export:
                m_zero = b_idx - 1
                freq = self.bands[q_idx, m_zero]
                e_vec = self.eigenvectors[q_idx, :, m_zero]

                displacements = np.zeros((num_prim, 3), dtype=np.float64)
                for kp in range(num_prim):
                    displacements[kp] = np.real(e_vec[3 * kp : 3 * kp + 3]) * scale

                filename = f"{p}phonon_mode_b{b_idx}_{q_lbl}.{fmt_clean}"
                out_path = Path(filename).expanduser().resolve()

                if fmt_clean == "vesta":
                    lines = [
                        "#VESTA_FORMAT_VERSION 3.3.0",
                        "CRYSTAL",
                        "TITLE",
                        f"CANVAS Phonon Mode #{b_idx} at {q_lbl} | Frequency: {freq:.3f} THz",
                        "GROUP",
                        "1 P 1",
                        "CELLP",
                    ]
                    a_len, b_len, c_len = np.linalg.norm(lattice, axis=1)
                    alpha = math.degrees(math.acos(np.dot(lattice[1], lattice[2]) / (b_len * c_len)))
                    beta = math.degrees(math.acos(np.dot(lattice[0], lattice[2]) / (a_len * c_len)))
                    gamma = math.degrees(math.acos(np.dot(lattice[0], lattice[1]) / (a_len * b_len)))

                    lines.append(f"  {a_len:.8f} {b_len:.8f} {c_len:.8f} {alpha:.6f} {beta:.6f} {gamma:.6f}")
                    lines.append("  0.0 0.0 0.0 0.0 0.0 0.0")
                    lines.append("STRUC")

                    for i, (el, f_pos) in enumerate(zip(elements, frac_coords)):
                        lines.append(f" {i+1} {el} {el} 1.0 {f_pos[0]:.8f} {f_pos[1]:.8f} {f_pos[2]:.8f} 1")
                    lines.append(" 0 0 0 0 0 0 0")

                    lines.append("VECTR")
                    for i, d_vec in enumerate(displacements):
                        lines.append(f" {i+1} {d_vec[0]:.6f} {d_vec[1]:.6f} {d_vec[2]:.6f} 0")
                    lines.append(" 0 0 0 0 0")

                    lines.append("VECTT")
                    for i in range(num_prim):
                        lines.append(f" {i+1} {i+1} 0 0 0 220 30 30 0.400")
                    lines.append(" 0 0 0 0 0 0 0 0 0")

                    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

                elif fmt_clean == "axsf":
                    lines = [
                        "ANIMSTEPS 1",
                        "CRYSTAL",
                        "PRIMVEC",
                        f"  {lattice[0,0]:16.8f} {lattice[0,1]:16.8f} {lattice[0,2]:16.8f}",
                        f"  {lattice[1,0]:16.8f} {lattice[1,1]:16.8f} {lattice[1,2]:16.8f}",
                        f"  {lattice[2,0]:16.8f} {lattice[2,1]:16.8f} {lattice[2,2]:16.8f}",
                        "PRIMCOORD 1",
                        f"{num_prim} 1",
                    ]
                    cart_coords = prim.cartesian_coords
                    for el, pos, d in zip(elements, cart_coords, displacements):
                        lines.append(
                            f" {el:<4} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f} "
                            f"{d[0]:14.8f} {d[1]:14.8f} {d[2]:14.8f}"
                        )
                    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

                elif fmt_clean == "extxyz":
                    lat_str = " ".join(f"{x:.8f}" for x in lattice.flatten())
                    pbc_str = " ".join("T" if flag else "F" for flag in prim.pbc)
                    header = (
                        f'Lattice="{lat_str}" pbc="{pbc_str}" '
                        f'Properties=species:S:1:pos:R:3:vector:R:3 '
                        f'Mode={b_idx} QPoint="{q_lbl}" Frequency_THz={freq:.4f}'
                    )
                    lines = [str(num_prim), header]
                    cart_coords = prim.cartesian_coords
                    for el, pos, d in zip(elements, cart_coords, displacements):
                        lines.append(
                            f"{el:<4} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f} "
                            f"{d[0]:14.8f} {d[1]:14.8f} {d[2]:14.8f}"
                        )
                    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

                else:
                    raise ValueError("Unsupported mode visualization format")

                created_files.append(out_path)
                print(f">>> [PhononResult] Exported visual mode: '{out_path}'")

        return created_files

    # =========================================================================
    # 6. Visualization Facades (Decoupled via PhononPlotter)
    # =========================================================================
    def plot_combined(self, filename: str = "phonon_band_dos.pdf", **kwargs: Any) -> None:
        from canvas.phonon.plotter import plot_phonon
        plot_phonon(self, filename=filename, **kwargs)

    def plot_dispersion_only(self, filename: str = "phonon_band.pdf", **kwargs: Any) -> None:
        from canvas.phonon.plotter import PhononPlotter
        plotter = PhononPlotter(self)
        plotter.plot_dispersion_only(filename=filename, **kwargs)

    def plot_projected_bands(
        self,
        filename: str = "phonon_fatband.pdf",
        max_marker_size: float = 35.0,
        **kwargs: Any,
    ) -> None:
        from canvas.phonon.plotter import plot_fatband
        plot_fatband(self, filename=filename, max_marker_size=max_marker_size, **kwargs)

    def plot(self, filename: str = "phonon_band_dos.pdf", **kwargs: Any) -> None:
        self.plot_combined(filename=filename, **kwargs)

    # =========================================================================
    # 7. Quantum Molecular Dynamics Velocity Sampling
    # =========================================================================
    def sample_quantum_velocities(
        self,
        supercell: Structure,
        temperature: float = 300.0,
        random_seed: Optional[int] = None,
    ) -> np.ndarray:
        """Return harmonic quantum velocities of shape (N, 3) in m/s.

        Include zero-point motion and remove mass-weighted center-of-mass
        drift. Only diagonal commensurate supercells are supported.
        """
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        rng = np.random.default_rng(random_seed)
        num_sc_md = supercell.num_atoms
        num_prim = self.fc_data.primitive.num_atoms
        masses_prim = np.asarray(
            getattr(self, "atomic_masses", None)
            if getattr(self, "atomic_masses", None) is not None
            else self.fc_data.primitive.masses, dtype=float,
        )

        fc_num_sc = self.fc_data.supercell.num_atoms
        fc_prim_idx = self.fc_data.prim_indices
        fc_r_shifts = self.fc_data.r_lattice_shifts
        fc_ifc = self.fc_data.ifc

        inv_prim_lat = np.linalg.inv(self.fc_data.primitive.lattice)
        m_mat = np.round(supercell.lattice @ inv_prim_lat).astype(int)

        from canvas.core.builder import StructureBuilder
        _, md_prim_idx, md_r_shifts = StructureBuilder.make_supercell(
            self.fc_data.primitive, m_mat
        )

        if len(md_prim_idx) != num_sc_md:
            raise ValueError(
                f"[PhononResult] Target supercell atom count mismatch: "
                f"Contains {num_sc_md} atoms, but scaling matrix implies {len(md_prim_idx)}."
            )

        # The q-grid below is defined for diagonal repetition matrices only.
        # A general integer supercell requires a Smith/Hermite normal-form
        # reciprocal mesh; silently using diagonal entries is incorrect.
        if not np.array_equal(m_mat, np.diag(np.diag(m_mat))):
            raise NotImplementedError(
                "[PhononResult] Quantum velocity sampling with a non-diagonal "
                "supercell matrix requires a commensurate reciprocal-grid generator."
            )
        if np.any(np.diag(m_mat) <= 0):
            raise ValueError("[PhononResult] Supercell repetitions must be positive.")

        diag_shifts = np.abs(np.diag(m_mat))
        n1, n2, n3 = int(diag_shifts[0]), int(diag_shifts[1]), int(diag_shifts[2])
        n_q = n1 * n2 * n3

        u1 = np.linspace(0.0, 1.0, n1, endpoint=False)
        u2 = np.linspace(0.0, 1.0, n2, endpoint=False)
        u3 = np.linspace(0.0, 1.0, n3, endpoint=False)
        q_frac_grid = np.array(np.meshgrid(u1, u2, u3)).T.reshape(-1, 3)
        q_cart_grid = q_frac_grid @ self.fc_data.primitive.reciprocal_lattice

        velocities = np.zeros((num_sc_md, 3), dtype=np.float64)

        for q_cart in q_cart_grid:
            # Use exactly the same WS-periodic dynamical matrix as the
            # dispersion and scattering pipelines, avoiding a hidden gauge
            # inconsistency between thermal sampling and phonon bands.
            from canvas.phonon.solver import StrictPhononSolver
            if 'phonon_solver' not in locals():
                phonon_solver = StrictPhononSolver(
                    self.fc_data, quiet=True, masses=masses_prim,
                    nac=getattr(self, "nac", None),
                )
            d_mat = phonon_solver.dynamical_matrix(q_cart)
            eigvals, eigvecs = np.linalg.eigh(d_mat)

            for m in range(3 * num_prim):
                val = eigvals[m]
                if val <= 1e-8:
                    continue

                omega_thz = math.sqrt(val) * EV_AMU_ANG2_TO_THZ
                hw_ev = omega_thz * HBAR_PLANCK_EV_PER_THZ

                x = hw_ev / (BOLTZMANN_CONSTANT_EV_K * max(temperature, 1e-3))
                bose_factor = 1.0 / (math.exp(min(x, 100.0)) - 1.0)
                e_modal = hw_ev * (bose_factor + 0.5)

                random_phase = rng.uniform(0.0, 2.0 * math.pi)

                for i_md in range(num_sc_md):
                    kp = md_prim_idx[i_md]
                    r_l = md_r_shifts[i_md]
                    e_vec_atom = eigvecs[3 * kp : 3 * kp + 3, m]
                    spatial_phase = np.exp(1j * (np.dot(q_cart, r_l) + random_phase))
                    prefactor = math.sqrt(2.0 * e_modal * ACCELERATION_FACTOR / (n_q * masses_prim[kp]))
                    velocities[i_md] += prefactor * np.real(e_vec_atom * spatial_phase)

        sc_masses = np.array([masses_prim[md_prim_idx[i]] for i in range(num_sc_md)])
        p_total = np.sum(sc_masses[:, None] * velocities, axis=0)
        velocities -= p_total / np.sum(sc_masses)

        return velocities * 1e5


__all__ = ["PhononResult"]
