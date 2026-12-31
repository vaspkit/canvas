"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.analysis
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Selective Dynamics & AtomSelector Hessian Construction:
   - Reads structure.selective_mask and optional AtomSelector expressions to restrict
     finite-difference displacements strictly to mobile/active degrees of freedom,
     accelerating surface/substrate and point-defect systems by 5x-20x.
   - Enforces exact permutation symmetry: H = 0.5 * (H + H^T).

2. Mass-Weighted Secular Matrix Diagonalization & Acoustic Mode Projection:
   - Converts Cartesian Hessian into mass-weighted dynamical matrix D:
         D_{ia, jb} = H_{ia, jb} / sqrt(M_i * M_j)
   - For fully unpinned periodic cells (where all atoms are mobile), constructs the
     exact 3D center-of-mass translational basis and projects out acoustic drift modes:
         P = I - sum_{alpha=x,y,z} |u_alpha><u_alpha|
         D_internal = P @ D @ P
   - Extracts harmonic vibrational frequencies (THz, cm^-1) and Cartesian eigenvectors.

3. First-Order Saddle Point Auditing:
   - Verifies existence of exactly one genuine internal imaginary mode (nu_1 < -cutoff)
     along the reaction coordinate.

4. Thermochemical Kinetics & Eyring-HTST Rate Evaluation:
   - Computes Zero-Point Vibrational Energy (ZPE) barrier shifts.
   - Evaluates Harmonic TST reaction rate constants in numerically safe logarithmic space:
         k_HTST(T) = (prod nu_IS / prod nu_TS_real) * exp(-E_a / (k_B * T)).

Mathematical & Physical Formulations:
=====================================
1. Central Force Difference Hessian:
   H_{ia, jb} = - [ F_{jb}(R_{ia} + delta) - F_{jb}(R_{ia} - delta) ] / (2 * delta)

2. Secular Eigenvalue Problem:
   D_internal @ e_m = lambda_m * e_m
   nu_m = sqrt(|lambda_m|) / (2 * pi) * sign(lambda_m)

3. Zero-Point Energy (ZPE) Correction:
   E_ZPE = 0.5 * sum_{m in real} h * nu_m
   Delta E_a^ZPE = E_a^elec + E_ZPE(TS) - E_ZPE(IS)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.constants import (
    AMU_TO_KG,
    EV_TO_JOULE,
    KB_EV_PER_KELVIN,
    PLANCK_CONSTANT_EV_S,
    THZ_TO_CM_MINUS_ONE,
)
from canvas.core.selector import AtomSelector
from canvas.core.structure import Structure, write_extxyz, write_poscar
from canvas.neb.result import NEBResult


@dataclass
class TSVibrationalResult:
    """
    Data container for transition-state normal-mode analysis and thermochemical kinetics.
    """

    frequencies_thz: np.ndarray          # Normal mode frequencies (imaginary represented as negative)
    frequencies_cm: np.ndarray           # Frequencies in wavenumbers (cm^-1)
    eigenvectors: np.ndarray             # Normal mode mass-weighted eigenvectors (3*N_act, 3*N_act)
    imaginary_modes: List[int]           # 0-based indices of genuine internal imaginary/unstable modes
    is_true_saddle_point: bool           # True if and only if len(imaginary_modes) == 1
    zpe_correction_ev: float = 0.0       # Net ZPE barrier shift: E_ZPE(TS) - E_ZPE(IS)
    corrected_barrier_ev: float = 0.0    # E_a^ZPE = E_a^elec + zpe_correction_ev
    temperature_grid: np.ndarray = field(default_factory=lambda: np.linspace(200.0, 1200.0, 11))
    rate_constants: np.ndarray = field(default_factory=lambda: np.zeros(11))
    acoustic_modes: List[int] = field(default_factory=list)

    def save_report(self, filename: Union[str, Path] = "ts_vibrational_report.txt") -> None:
        """
        Saves a publication-grade 80-column text diagnostic report containing the
        vibrational spectrum, saddle-point verification status, ZPE corrections,
        and HTST rate constants.
        """
        out_path = Path(filename).expanduser().resolve()
        sep = "=" * 80
        sub_sep = "-" * 80

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{sep}\n")
            f.write(f"{'CANVAS TRANSITION STATE VIBRATIONAL & KINETICS REPORT':^80}\n")
            f.write(f"{sep}\n")
            if getattr(self, "derivative_method", "") == "autodiff":
                f.write("Hessian method: autodiff\n")
            status_str = (
                "CONFIRMED (Strictly 1 Imaginary Mode)"
                if self.is_true_saddle_point
                else "INVALID (Zero or Multiple Imaginary Modes)"
            )
            f.write(f"  First-Order Saddle Point Status : {status_str}\n")
            f.write(f"  Number of Imaginary Frequencies : {len(self.imaginary_modes)}\n")
            if len(self.imaginary_modes) > 0:
                im_idx = self.imaginary_modes[0]
                f.write(
                    f"  Primary Imaginary Frequency     : {self.frequencies_thz[im_idx]:10.4f} THz "
                    f"({self.frequencies_cm[im_idx]:10.2f} cm^-1)\n"
                )
            f.write(f"  ZPE Energy Correction (Delta ZPE): {self.zpe_correction_ev:10.4f} eV\n")
            f.write(f"  ZPE-Corrected Barrier (E_a^ZPE)  : {self.corrected_barrier_ev:10.4f} eV\n")
            f.write(f"{sub_sep}\n")
            f.write(f"{'VIBRATIONAL NORMAL MODES SPECTRUM':^80}\n")
            f.write(f"{sub_sep}\n")
            f.write(f"  {'Mode':>5} | {'Frequency (THz)':^18} | {'Frequency (cm^-1)':^18} | {'Character':^17}\n")
            f.write(f"{sub_sep}\n")

            for m in range(len(self.frequencies_thz)):
                nu_thz = float(self.frequencies_thz[m])
                nu_cm = float(self.frequencies_cm[m])
                if m in self.imaginary_modes:
                    char = "IMAGINARY (TS)"
                elif m in self.acoustic_modes:
                    char = "RIGID OR FROZEN"
                else:
                    char = "REAL"
                f.write(f"  {m + 1:5d} | {nu_thz:18.4f} | {nu_cm:18.2f} | {char:^17}\n")

            f.write(f"{sub_sep}\n")
            f.write(f"{'HARMONIC TST RATE CONSTANTS k(T)':^80}\n")
            f.write(f"{sub_sep}\n")
            f.write(f"  {'Temperature (K)':^18} | {'k_HTST (s^-1)':^25} | {'log10(k)':^15}\n")
            f.write(f"{sub_sep}\n")

            for t_val, k_val in zip(self.temperature_grid, self.rate_constants):
                if not np.isfinite(k_val):
                    f.write(f"  {float(t_val):18.1f} | {'unavailable':>25} | {'N/A':>15}\n")
                    continue
                log_k = math.log10(k_val) if k_val > 0 else -math.inf
                f.write(f"  {float(t_val):18.1f} | {float(k_val):25.6e} | {log_k:15.3f}\n")
            f.write(f"{sep}\n")

        print(f">>> [TSAnalyzer] Vibrational and HTST report saved to: '{out_path}'")


class TSVibrationalAnalyzer:
    """
    Constructs mass-weighted energy Hessian matrices supporting selective
    dynamics masks, declarative AtomSelector filters, and acoustic translation projection.
    """

    def __init__(
        self,
        potential: Any,
        step_size: float = 0.005,
        freq_cutoff_thz: float = 0.15,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.potential = potential
        self.delta = float(step_size)
        self.cutoff = float(freq_cutoff_thz)
        self.params = params or {}

    @staticmethod
    def _has_active_selector_params(params: Optional[Dict[str, Any]]) -> bool:
        """Checks whether any declarative AtomSelector criterion is explicitly configured."""
        if not params:
            return False
        selector_keys = (
            "select_atoms",
            "select_species",
            "select_x_range",
            "select_y_range",
            "select_z_range",
        )
        return any(
            params.get(k) is not None
            and str(params.get(k)).strip().lower() not in ("", "none", "null", "all", "*")
            for k in selector_keys
        )

    def _resolve_active_atoms(
        self,
        structure: Structure,
        active_atoms: Optional[List[int]] = None,
    ) -> List[int]:
        """
        Resolves active atomic indices taking explicit lists, AtomSelector params,
        and structure.selective_mask into account.
        """
        if active_atoms is not None and len(active_atoms) > 0:
            return sorted(set(int(i) for i in active_atoms))

        if self._has_active_selector_params(self.params):
            selected = AtomSelector.from_params(structure, self.params)
            if len(selected) > 0:
                return sorted(int(i) for i in selected)

        if structure.selective_mask is not None:
            is_mobile = np.any(structure.selective_mask, axis=1)
            active = np.where(is_mobile)[0].tolist()
            if len(active) > 0:
                return [int(i) for i in active]

        return list(range(structure.num_atoms))

    def _evaluate_forces(self, structure: Structure) -> np.ndarray:
        """Evaluates Cartesian atomic forces (eV/Å) from the potential calculator."""
        if hasattr(self.potential, "compute"):
            res = self.potential.compute(structure)
            if isinstance(res, (tuple, list)):
                return np.asarray(res[1], dtype=np.float64)
            return np.asarray(res.forces, dtype=np.float64)
        if hasattr(self.potential, "calculate"):
            res = self.potential.calculate(structure)
            if isinstance(res, (tuple, list)):
                return np.asarray(res[1], dtype=np.float64)
            return np.asarray(res.forces, dtype=np.float64)
        if hasattr(self.potential, "get_forces"):
            return np.asarray(self.potential.get_forces(structure), dtype=np.float64)
        raise AttributeError("[TSAnalyzer] Potential must implement 'compute', 'calculate', or 'get_forces'.")

    def _compute_hessian(
        self,
        structure: Structure,
        active_atoms: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Evaluate only the mobile Cartesian block of the local Hessian.
        """
        work_struct = structure.copy()
        active = self._resolve_active_atoms(work_struct, active_atoms)
        n_act = len(active)
        dim = 3 * n_act
        hessian = np.zeros((dim, dim), dtype=np.float64)

        from canvas.potentials.derivatives import hessian_rows, select_method

        self.actual_method = select_method(self.potential, self.params)
        base_coords = work_struct.cartesian_coords.copy()
        mask = work_struct.selective_mask
        if self.actual_method == "autodiff":
            mobile = (np.ones(dim, bool) if mask is None
                      else np.asarray(mask)[active].ravel())
            rows = (3 * np.asarray(active)[:, None] + np.arange(3)).ravel()[mobile]
            if rows.size:
                for i, row in zip(np.flatnonzero(mobile), hessian_rows(
                    self.potential, work_struct, rows
                )):
                    hessian[i, mobile] = row[rows]
            return 0.5 * (hessian + hessian.T), active

        for a_idx, atom_i in enumerate(active):
            for alpha in range(3):
                if mask is not None and not bool(mask[atom_i, alpha]):
                    continue

                col = 3 * a_idx + alpha

                # Positive displacement +delta
                coords_pos = base_coords.copy()
                coords_pos[atom_i, alpha] += self.delta
                work_struct.cartesian_coords = coords_pos
                f_pos = self._evaluate_forces(work_struct)

                # Negative displacement -delta
                coords_neg = base_coords.copy()
                coords_neg[atom_i, alpha] -= self.delta
                work_struct.cartesian_coords = coords_neg
                f_neg = self._evaluate_forces(work_struct)

                # Central finite difference: H_{jb, ia} = -dF_{jb} / (2 * delta)
                df = (f_pos - f_neg) / (2.0 * self.delta)
                for b_idx, atom_j in enumerate(active):
                    row_slice = slice(3 * b_idx, 3 * b_idx + 3)
                    row_vals = -df[atom_j, :].copy()
                    if mask is not None:
                        row_vals = np.where(mask[atom_j, :], row_vals, 0.0)
                    hessian[row_slice, col] = row_vals

        # Enforce exact permutation symmetry: H = 0.5 * (H + H^T)
        hessian = 0.5 * (hessian + hessian.T)
        return hessian, active

    @staticmethod
    def _project_out_translations(
        d_mat: np.ndarray,
        masses_active: np.ndarray,
    ) -> np.ndarray:
        """
        Projects out the 3 rigid-body center-of-mass translational modes from the
        mass-weighted dynamical matrix D when all atoms in a periodic cell are mobile:
            P = I - sum_{alpha=0}^2 |u_alpha><u_alpha|
            D_proj = P @ D @ P
        """
        n_act = len(masses_active)
        dim = 3 * n_act
        sqrt_m = np.sqrt(np.maximum(masses_active, 1e-8))
        total_m = float(np.sum(masses_active))
        if total_m <= 1e-12:
            return d_mat

        u_trans = np.zeros((3, dim), dtype=np.float64)
        for alpha in range(3):
            for a_idx in range(n_act):
                u_trans[alpha, 3 * a_idx + alpha] = sqrt_m[a_idx] / math.sqrt(total_m)

        proj = np.eye(dim, dtype=np.float64) - (u_trans.T @ u_trans)
        d_proj = proj @ d_mat @ proj
        return 0.5 * (d_proj + d_proj.T)

    @staticmethod
    def _mode_spaces(structure, active):
        """Split mass-weighted coordinates into excluded and dynamic columns."""
        from .rigid import spaces

        mask = structure.selective_mask
        mobile = np.ones((len(active), 3), dtype=bool)
        if mask is not None:
            mobile = np.asarray(mask, bool)[active]
        if mobile.all() and len(active) == structure.num_atoms:
            return spaces(structure.cartesian_coords[active],
                          np.asarray(structure.masses)[active],
                          not np.any(structure.pbc))
        axes = np.eye(mobile.size)
        return axes[:, ~mobile.ravel()], axes[:, mobile.ravel()]

    def compute_normal_modes(
        self,
        structure: Structure,
        active_atoms: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return signed frequencies and mass-weighted modes. Free molecules
        exclude rotations as well as translations. Keep the original 3N shape.
        """
        hessian, active = self._compute_hessian(structure, active_atoms)
        masses = np.asarray(structure.masses, dtype=np.float64)
        n_act = len(active)

        masses_active = np.array([masses[i] for i in active], dtype=np.float64)
        if not np.isfinite(masses_active).all() or np.any(masses_active <= 0):
            raise ValueError("Expected positive finite masses in amu")
        m_vec = np.repeat(masses_active, 3)

        inv_sqrt_m = 1.0 / np.sqrt(m_vec)
        # Mass-weighted dynamical matrix: D_{ia, jb} = H_{ia, jb} / sqrt(M_i * M_j)
        d_mat = hessian * np.outer(inv_sqrt_m, inv_sqrt_m)

        excluded, internal = self._mode_spaces(structure, active)
        values, vectors = np.linalg.eigh(internal.T @ d_mat @ internal)
        evals = np.r_[np.zeros(excluded.shape[1]), values]
        evecs = np.column_stack((excluded, internal @ vectors))
        order = np.argsort(evals, kind="stable")
        evals, evecs = evals[order], evecs[:, order]

        # Conversion factor from (eV / (Angstrom^2 * amu)) to (rad * THz)^2
        unit_factor = (EV_TO_JOULE / (1e-20 * AMU_TO_KG)) * 1e-24
        freqs_thz = []

        for val in evals:
            val_si = float(val) * unit_factor
            if val_si < 0.0:
                freq = -math.sqrt(-val_si) / (2.0 * math.pi)
            else:
                freq = math.sqrt(val_si) / (2.0 * math.pi)
            freqs_thz.append(freq)

        freqs_thz_arr = np.array(freqs_thz, dtype=np.float64)
        freqs_cm_arr = freqs_thz_arr * THZ_TO_CM_MINUS_ONE

        return freqs_thz_arr, freqs_cm_arr, evecs

    def analyze_transition_state(
        self,
        neb_result: NEBResult,
        active_atoms: Optional[List[int]] = None,
        temperatures: Optional[np.ndarray] = None,
        output_prefix: Optional[str] = None,
    ) -> TSVibrationalResult:
        """
        Executes vibrational and Eyring-HTST kinetics calculations on the identified
        saddle point and initial ground state.
        """
        ts_struct = neb_result.transition_state
        is_struct = neb_result.path_structures[0]
        resolved_active = self._resolve_active_atoms(ts_struct, active_atoms)

        print(
            f">>> [TSAnalyzer] Calculating Transition State (TS) normal modes "
            f"({len(resolved_active)} active atoms)..."
        )
        ts_nu_thz, ts_nu_cm, ts_evecs = self.compute_normal_modes(ts_struct, resolved_active)

        print(
            f">>> [TSAnalyzer] Calculating Initial State (IS) normal modes for ZPE & partition functions..."
        )
        is_nu_thz, is_nu_cm, is_vecs = self.compute_normal_modes(is_struct, resolved_active)

        def excluded_indices(frame, modes):
            # Even an exactly soft internal mode must remain distinguishable.
            excluded, _ = self._mode_spaces(frame, resolved_active)
            overlap = np.linalg.norm(excluded.T @ modes, axis=0)
            return np.flatnonzero(overlap > 0.5).tolist()

        ts_acoustic_indices = excluded_indices(ts_struct, ts_evecs)
        is_acoustic_indices = excluded_indices(is_struct, is_vecs)

        # Identify genuine internal imaginary modes (below -self.cutoff and not acoustic)
        im_modes = [
            idx
            for idx, nu in enumerate(ts_nu_thz)
            if nu < -self.cutoff and idx not in ts_acoustic_indices
        ]
        is_saddle = (len(im_modes) == 1)

        # Calculate ZPE: E_ZPE = 0.5 * sum_{real} h * nu
        h_thz_ev = PLANCK_CONSTANT_EV_S * 1e12  # eV / THz
        real_ts_thz = [
            float(nu)
            for idx, nu in enumerate(ts_nu_thz)
            if nu > self.cutoff and idx not in ts_acoustic_indices
        ]
        real_is_thz = [
            float(nu)
            for idx, nu in enumerate(is_nu_thz)
            if nu > self.cutoff and idx not in is_acoustic_indices
        ]

        zpe_ts = 0.5 * float(np.sum([h_thz_ev * nu for nu in real_ts_thz]))
        zpe_is = 0.5 * float(np.sum([h_thz_ev * nu for nu in real_is_thz]))
        delta_zpe = float(zpe_ts - zpe_is)
        e_a_zpe = float(neb_result.forward_barrier + delta_zpe)

        if temperatures is None:
            temperatures = np.linspace(200.0, 1200.0, 11)

        # Harmonic pre-exponential factor: A_HTST = prod(nu_IS) / prod(nu_TS_real)
        real_ts_hz = [nu * 1e12 for nu in real_ts_thz]
        real_is_hz = [nu * 1e12 for nu in real_is_thz]

        log_prod_is = float(np.sum(np.log(real_is_hz))) if len(real_is_hz) > 0 else 0.0
        log_prod_ts = float(np.sum(np.log(real_ts_hz))) if len(real_ts_hz) > 0 else 0.0
        # The Vineyard ratio has units s^-1 only for one missing TS mode.
        complete = (is_saddle and len(real_is_hz) == len(real_ts_hz) + 1
                    and len(real_is_hz) + len(is_acoustic_indices) == len(is_nu_thz)
                    and len(real_is_hz) + len(ts_acoustic_indices) == len(ts_nu_thz))
        temperatures = np.asarray(temperatures, dtype=float)
        if not np.isfinite(temperatures).all() or np.any(temperatures <= 0):
            raise ValueError("Expected finite positive temperatures in K")
        k_rates_arr = np.full(temperatures.shape, np.nan)
        if complete:
            activation = neb_result.forward_barrier / (KB_EV_PER_KELVIN * temperatures)
            k_rates_arr = np.exp(log_prod_is - log_prod_ts - activation)

        result = TSVibrationalResult(
            frequencies_thz=ts_nu_thz,
            frequencies_cm=ts_nu_cm,
            eigenvectors=ts_evecs,
            imaginary_modes=im_modes,
            is_true_saddle_point=is_saddle,
            zpe_correction_ev=delta_zpe,
            corrected_barrier_ev=e_a_zpe,
            temperature_grid=temperatures,
            rate_constants=k_rates_arr,
            acoustic_modes=ts_acoustic_indices,
        )

        result.derivative_method = self.actual_method
        rep_name = (
            f"{output_prefix}_ts_vibrational_report.txt"
            if output_prefix
            else "ts_vibrational_report.txt"
        )
        result.save_report(rep_name)

        if len(im_modes) >= 1:
            self._export_mode_displacements(
                ts_struct=ts_struct,
                im_eigenvector=ts_evecs[:, im_modes[0]],
                active_atoms=resolved_active,
                output_prefix=output_prefix,
            )

        return result

    def _export_mode_displacements(
        self,
        ts_struct: Structure,
        im_eigenvector: np.ndarray,
        active_atoms: List[int],
        amplitude: float = 0.05,
        output_prefix: Optional[str] = None,
    ) -> None:
        """
        Exports structures displaced along positive and negative imaginary mode vectors
        (+/- amplitude in Angstroms, converted from mass-weighted to Cartesian coordinates)
        for IRC path verification and bonding/breaking visualization.
        """
        masses = np.asarray(ts_struct.masses, dtype=np.float64)
        selected = masses[active_atoms]
        if not np.isfinite(selected).all() or np.any(selected <= 0):
            raise ValueError("Displacements require positive finite masses")
        inv_sqrt_m = 1 / np.sqrt(selected)

        disp = im_eigenvector.reshape((len(active_atoms), 3)) * inv_sqrt_m[:, np.newaxis]
        norm = float(np.linalg.norm(disp))
        if norm > 1e-12:
            disp = disp / norm

        pos_struct = ts_struct.copy()
        neg_struct = ts_struct.copy()

        c_pos = pos_struct.cartesian_coords.copy()
        c_neg = neg_struct.cartesian_coords.copy()

        for a_idx, atom_i in enumerate(active_atoms):
            c_pos[atom_i] += amplitude * disp[a_idx]
            c_neg[atom_i] -= amplitude * disp[a_idx]

        pos_struct.cartesian_coords = c_pos
        neg_struct.cartesian_coords = c_neg

        pos_name = f"{output_prefix}_POSCAR_TS_DISP_POS" if output_prefix else "POSCAR_TS_DISP_POS"
        neg_name = f"{output_prefix}_POSCAR_TS_DISP_NEG" if output_prefix else "POSCAR_TS_DISP_NEG"

        if not all(ts_struct.pbc):
            # POSCAR cannot carry boundary flags. Keep the legacy geometry
            # names and supply an authoritative ordered pair with actual PBC.
            name = "TS_DISP.extxyz"
            if output_prefix:
                name = f"{output_prefix}_{name}"
            write_extxyz(name, [pos_struct, neg_struct])
            write_poscar(pos_struct, pos_name)
            write_poscar(neg_struct, neg_name)
            print(f">>> [TSAnalyzer] Use {name} to retain nonperiodic axes.")
        else:
            pos_struct.to_file(pos_name, fmt="vasp")
            neg_struct.to_file(neg_name, fmt="vasp")

        print(
            f">>> [TSAnalyzer] Displaced saddle-point geometries written to: "
            f"'{pos_name}' and '{neg_name}'"
        )


__all__ = ["TSVibrationalResult", "TSVibrationalAnalyzer"]