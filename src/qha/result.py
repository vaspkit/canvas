"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.qha.result
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Comprehensive Quasi-Harmonic Data Encapsulation:
   - Stores finite-temperature equilibrium volume trajectories V_0(T).
   - Stores volumetric alpha_V(T) and linear alpha_L(T) thermal expansion curves.
   - Stores isochoric C_v(T) and isobaric C_p(T) lattice heat capacities.
   - Stores isothermal B_T(T) and adiabatic B_S(T) bulk moduli softening trajectories.
   - Stores thermodynamic Grüneisen parameters gamma(T) and Helmholtz free energies F_0(T).

2. Multi-Channel Structured Numerical Serialization (.dat):
   - save_thermal_expansion_dat: Temperature vs. V_0, V/V(0), alpha_V, alpha_L.
   - save_thermo_properties_dat: Temperature vs. C_v, C_p, C_p - C_v, B_T, B_S, gamma.
   - save_fv_curves_dat: Volume vs. F(V, T) isotherms across temperature sweeps.

3. Formatted Diagnostic Reporting & Visualizations (.txt / .pdf):
   - save_report_txt: 80-column ASCII report summarizing room-temperature properties.
   - plot(): Visualization entry point delegating directly to QHAPlotter.

Mathematical & Theoretical Formulations:
========================================
1. Volumetric and Linear Thermal Expansion:
   alpha_V(T) = (1 / V_0(T)) * ( dV_0(T) / dT )_P
   alpha_L(T) = (1 / 3) * alpha_V(T)

2. Isobaric Heat Capacity Anharmonicity:
   C_p(T) = C_v(T) + V_0(T) * T * [alpha_V(T)]^2 * B_T(T)

3. Dimensionless Grüneisen Parameter:
   gamma(T) = ( V_0(T) * alpha_V(T) * B_T(T) ) / C_v(T)

4. Adiabatic Bulk Modulus:
   B_S(T) = B_T(T) * [ 1 + alpha_V(T) * gamma(T) * T ]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np

from canvas.io.plot_runtime import configured_plot

# Universal Thermodynamic Constants (CODATA 2018)
GAS_CONSTANT_R: float = 8.31446261815324          # J / (mol * K)
EV_TO_KJ_PER_MOL: float = 96.48533212331          # 1 eV/cell = 96.485332 kJ/mol
ANG3_GPA_TO_J_PER_MOL: float = 602.214076         # 1 Ang^3 * GPa = 602.214076 J/mol


@dataclass
class QHAResult:
    """
    Immutable data contract encapsulating all thermodynamic, mechanical,
    and thermal expansion observables derived from the Quasi-Harmonic Approximation.
    """

    temperatures: np.ndarray             # Temperature grid T (K)
    v0_t: np.ndarray                     # Equilibrium volume V_0(T) in Angstroms^3
    alpha_v: np.ndarray                  # Volumetric thermal expansion alpha_V(T) in 1/K
    alpha_l: np.ndarray                  # Equivalent isotropic linear expansion in 1/K
    b_t: np.ndarray                      # Isothermal bulk modulus B_T(T) in GPa
    b_s: np.ndarray                      # Adiabatic bulk modulus B_S(T) in GPa
    cv: np.ndarray                       # Isochoric heat capacity C_v(T) in J/(mol-cell*K)
    cp: np.ndarray                       # Isobaric heat capacity C_p(T) in J/(mol-cell*K)
    gamma: np.ndarray                    # Thermodynamic Grüneisen parameter gamma(T)
    helmholtz_f: np.ndarray              # Minimum Helmholtz free energy F_0(T) in eV/cell
    gibbs_g: np.ndarray                  # Gibbs free energy G_0(T) = F_0 + P*V in eV/cell (P=0)
    raw_volumes: np.ndarray              # Sampled volumetric grid states V_i in Angstroms^3
    raw_e_cold: np.ndarray               # Static 0 K cold potential energy E_cold(V_i) in eV
    fv_surface: np.ndarray               # 2D Free energy grid F(V_i, T_j) of shape (N_vol, N_temp)
    num_prim: int                        # Atoms in the input reference cell (legacy field name)
    eos_model: str                       # Analytical EOS equation identifier used for inversion

    volume_window: Dict[str, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    eos_sensitivity: Dict[str, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    # Additional pressure results. Legacy attributes represent zero pressure.
    pressure_series: Dict[float, Dict[str, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    def save_thermal_expansion_dat(self, filename: str = "qha_thermal_expansion.dat") -> None:
        """
        Exports temperature-dependent volume and expansion coefficients to an Origin-ready ASCII table.

        Args:
            filename (str): Destination file path.
        """
        out_path = Path(filename).expanduser().resolve()
        header = (
            f"# CANVAS Quasi-Harmonic Approximation: Thermal Expansion\n"
            f"# Reference Cell Atoms: {self.num_prim}\n"
            f"# Analytical Inversion: {self.eos_model.upper()} EOS\n"
            f"# {'T(K)':>10}  {'V_0(Ang^3)':>16}  {'V(T)/V(T_min)':>14}  "
            f"{'alpha_V(1/K)':>16}  {'alpha_L(1/K)':>16}\n"
            f"#{'-'*78}"
        )

        v_ratio = self.v0_t / max(self.v0_t[0], 1e-12)
        data_mat = np.column_stack([self.temperatures, self.v0_t, v_ratio, self.alpha_v, self.alpha_l])
        np.savetxt(out_path, data_mat, fmt="  %10.2f  %16.6f  %14.6f  %16.8e  %16.8e", header=header, comments="")
        print(f">>> [QHAResult] Thermal expansion data saved to: '{out_path}'")

    def save_thermo_properties_dat(self, filename: str = "qha_thermo_properties.dat") -> None:
        """
        Exports finite-temperature heat capacities, bulk moduli, and Grüneisen parameter.

        Args:
            filename (str): Destination file path.
        """
        out_path = Path(filename).expanduser().resolve()
        header = (
            f"# CANVAS Quasi-Harmonic Approximation: Thermodynamic Properties\n"
            f"# Reference Cell Atoms: {self.num_prim}\n"
            f"# Units: Heat Capacities in J/(mol-cell*K), Bulk Moduli in GPa\n"
            f"# {'T(K)':>8}  {'Cv':>13}  {'Cp':>13}  {'Cp-Cv':>13}  "
            f"{'B_T(GPa)':>13}  {'B_S(GPa)':>13}  {'gamma':>11}  {'F_0(eV/cell)':>16}\n"
            f"#{'-'*108}"
        )

        cp_minus_cv = self.cp - self.cv
        data_mat = np.column_stack([
            self.temperatures, self.cv, self.cp, cp_minus_cv,
            self.b_t, self.b_s, self.gamma, self.helmholtz_f,
        ])
        np.savetxt(
            out_path, data_mat,
            fmt="  %8.2f  %13.5f  %13.5f  %13.5f  %13.4f  %13.4f  %11.4f  %16.6f",
            header=header, comments="",
        )
        print(f">>> [QHAResult] Thermodynamic constitutive properties saved to: '{out_path}'")

    def save_fv_curves_dat(self, filename: str = "qha_fv_curves.dat") -> None:
        """
        Exports the discrete Helmholtz free energy surface F(V_i, T_j) for all volumes and isotherms.

        Args:
            filename (str): Destination file path.
        """
        out_path = Path(filename).expanduser().resolve()
        header_cols = ["# Volume(Ang^3)", "E_cold(eV)"] + [f"F_{T:g}K(eV)" for T in self.temperatures[::10]]
        header = "  ".join(f"{col:>16}" for col in header_cols)

        t_indices = list(range(0, len(self.temperatures), 10))
        data_cols = [self.raw_volumes, self.raw_e_cold]
        for t_idx in t_indices:
            data_cols.append(self.fv_surface[:, t_idx])

        data_mat = np.column_stack(data_cols)
        np.savetxt(out_path, data_mat, fmt="  %16.6f", header=header, comments="")
        print(f">>> [QHAResult] F(V, T) isotherm grid saved to: '{out_path}'")

    def save_report_txt(
        self,
        filename: str = "qha_report.txt",
        ref_anchors: Optional[Dict[str, float]] = None,
        verbose: bool = True,
    ) -> None:
        """
        Emits an aligned 80-column comprehensive diagnostic report summarizing
        room-temperature properties, zero-point volume shifts, thermodynamic
        invariants, and thermal expansion anomalies.

        Parameters
        ----------
        filename : str
            Destination filesystem path for the ASCII report (default: 'qha_report.txt').
        ref_anchors : Optional[Dict[str, float]]
            Optional external/experimental reference values for benchmark audits.
            Supported keys:
              - 'v0_300': Room-temperature cell volume in A^3.
              - 'alpha_l_300': Room-temperature linear thermal expansion coefficient in 1/K.
              - 'bt_300': Room-temperature isothermal bulk modulus in GPa.
              - 'cp_300_atom': Room-temperature isobaric heat capacity in J/(mol-atom*K).
        verbose : bool
            If True, mirrors the generated report directly to standard stdout.
        """
        import sys

        out_path = Path(filename).expanduser().resolve()
        t = self.temperatures
        nat = self.num_prim
        # Label actual sampled temperatures; only interpolate 300 K in range.
        room_available = bool(t[0] <= 300.0 <= t[-1])
        right_t = 300.0 if room_available else float(t[-1])
        left_t = float(t[0])

        def value(array: np.ndarray, temperature: float) -> float:
            return float(np.interp(temperature, t, array))

        rows = [
            ("V_0 (Ang^3/cell)", self.v0_t),
            ("a_equiv (Ang)", self.v0_t ** (1.0 / 3.0)),
            ("alpha_V (1/K)", self.alpha_v),
            ("alpha_L equiv (1/K)", self.alpha_l),
            ("B_T (GPa)", self.b_t),
            ("B_S (GPa)", self.b_s),
            ("Cv (J/mol-atom/K)", self.cv / nat),
            ("Cp (J/mol-atom/K)", self.cp / nat),
            ("Cp-Cv (J/mol-atom/K)", (self.cp - self.cv) / nat),
            ("Gruneisen gamma", self.gamma),
            ("F_0 (eV/cell)", self.helmholtz_f),
        ]
        lines = [
            "=" * 80,
            "CANVAS QUASI-HARMONIC APPROXIMATION (QHA) REPORT".center(80),
            f"Reference cell: {nat} atoms | EOS: {self.eos_model.upper()} | "
            f"Volumes: {len(self.raw_volumes)}",
            f" {'Observable':<30} | {f'T = {left_t:g} K':>18} | {f'T = {right_t:g} K':>18}",
            "-" * 80,
        ]
        for label, array in rows:
            lines.append(f" {label:<30} | {value(array, left_t):18.8g} | {value(array, right_t):18.8g}")
        if not room_available:
            lines.append("300 K is outside the computed interval; no room-temperature values inferred.")
        elif not np.any(np.isclose(t, 300.0, rtol=0, atol=1e-8)):
            lines.append("300 K values are linearly interpolated within the sampled temperature grid.")
        lines.extend([
            "alpha_L = alpha_V/3 is equivalent isotropic expansion, not directional expansion.",
            "All extensive energies and mol-cell quantities use the unchanged input reference cell.",
            "gamma is NaN where Cv is zero; its zero-temperature limit is not inferred.",
            "B_S equals B_T at T=0 by the zero-temperature limit.",
            f"Minimum alpha_L: {np.min(self.alpha_l):.6g} 1/K at "
            f"T={t[np.argmin(self.alpha_l)]:g} K.",
            f"Cv at {t[-1]:g} K: {self.cv[-1] / nat:.6g} J/mol-atom/K; "
            f"Dulong-Petit limit: {3 * GAS_CONSTANT_R:.6g}.",
            f"Cp >= Cv: {bool(np.all(self.cp >= self.cv - 1e-6))}.",
        ])
        if ref_anchors:
            if not room_available:
                lines.append("300 K reference comparisons skipped: temperature outside computed interval.")
            else:
                observables = {
                    "v0_300": self.v0_t, "bt_300": self.b_t,
                    "alpha_l_300": self.alpha_l, "cp_300_atom": self.cp / nat,
                }
                lines.append("Reference comparison at 300 K:")
                for key, array in observables.items():
                    if key not in ref_anchors:
                        continue
                    reference = float(ref_anchors[key])
                    calculated = value(array, 300.0)
                    error = (calculated - reference) / reference * 100 if reference != 0 else np.nan
                    lines.append(f"  {key}: calculated={calculated:.8g}, reference={reference:.8g}, "
                                 f"relative error={error:+.4g}%")
        lines.append("=" * 80)
        if self.volume_window:
            lines.insert(-1, "Zero-pressure volume check (drop both ends): "
                         + self.volume_window["status"])
            lines.insert(-1, self.volume_window["message"])
            if self.volume_window["status"] != "within_tolerance":
                lines.insert(-1, "Check volume coverage before using thermal expansion.")
        if self.eos_sensitivity:
            check = self.eos_sensitivity
            lines.insert(-1, f"EOS sensitivity ({self.eos_model} vs "
                         f"{check['alternative']}): {check['status']}")
            lines.insert(-1, check["message"])
            lines.insert(-1, "Check temperature spacing at one-sided endpoints.")
        report_text = "\n".join(lines) + "\n"
        out_path.write_text(report_text, encoding="utf-8")
        if verbose:
            sys.stdout.write("\n" + report_text + "\n")
            sys.stdout.flush()

    @configured_plot
    def plot_summary(self, filename: str = "qha_summary.pdf", dpi: int = 300, **kwargs: Any) -> None:
        """Compatibility facade for the engine and previous result API."""
        from canvas.qha.plotter import QHAPlotter
        QHAPlotter(self, dpi=dpi).plot_summary(filename=filename, **kwargs)

    def plot(self, filename: str = "qha_summary.pdf", **kwargs: Any) -> None:
        """Visualization facade delegating directly to QHAPlotter."""
        from canvas.qha.plotter import QHAPlotter
        plotter = QHAPlotter(self)
        plotter.plot_summary(filename=filename, **kwargs)


__all__ = ["QHAResult"]
