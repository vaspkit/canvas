"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.soec.result
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. Dimensional Mechanical Data Encapsulation:
   - 3D Bulk: Complete 6x6 stiffness C_ij and compliance S_ij tensors, Voigt-Reuss-Hill (VRH)
     homogenization, universal elastic anisotropy (A_U), Cauchy pressure, and Pugh ratio.
   - 2D Monolayers: 3x3 plane-stress tensor (N/m), area bulk modulus B_2D, directional
     Young's moduli (E_x, E_y), Poisson's ratios, and confined layer stiffness.
   - 1D Nanowires/Nanotubes: Intrinsic axial tensile stiffness C_1D (in nN and eV/Å),
     transverse radial Poisson's ratio, and 1D Born stability auditing.

2. Born Mechanical Stability Diagnostics:
   - 3D: Evaluates positive definiteness of the 6x6 stiffness tensor (all eigenvalues > 0).
   - 2D: Positive definiteness of the full in-plane stiffness.
   - 1D: C_1D > 0 (resistance against unconstrained axial buckling / collapse).

3. Theoretical Hardness & Thermomechanics:
   - Vickers hardness estimations using Chen's, Tian's, and Teter's semi-empirical models.
   - Acoustic sound velocities (longitudinal v_l, transverse v_t, average v_m).
   - Debye temperature (Theta_D), minimum thermal conductivity (Cahill-Pohl limit),
     and long-wavelength acoustic Grüneisen parameter.

4. Rigorous Reporting & Data Serialization:
   - Formats comprehensive 90-column ASCII auditing reports (save_txt).
   - Exports raw numerical tensors and compliances (save_dat).
   - Direct integration with SOECPlotter for publication-grade diagnostic plots (plot).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from canvas.constants import AMU_TO_KG
from canvas.core.structure import Structure
from canvas.soec.directional import DirectionalElasticity

# Physical & Universal Constants (CODATA 2018 / SI Derived)
HBAR_SI = 1.054571817e-34       # Reduced Planck constant (J * s)
KB_SI = 1.380649e-23           # Boltzmann constant (J / K)
AVOGADRO = 6.02214076e23        # Avogadro constant (1 / mol)


@dataclass
class SOECResult:
    """
    Data contract encapsulating elastic stiffness, compliance tensors,
    Born mechanical stability audits, statistical regression telemetry,
    hardness indices, thermomechanical acoustic properties, and 1D/2D/3D metrics.
    """

    # Primary Solver Identification & Tensors
    method: str
    relaxed: bool
    stiffness_matrix: np.ndarray
    compliance_matrix: np.ndarray
    eigenvalues: np.ndarray
    is_stable: bool
    input_crystal_system: Optional[str] = field(default=None, init=False, repr=False, compare=False)

    # 3D Polycrystalline Elastic Moduli (Voigt-Reuss-Hill Homogenization)
    bulk_modulus_vrh: Tuple[float, float, float] = (0.0, 0.0, 0.0)    # (B_V, B_R, B_H) in GPa
    shear_modulus_vrh: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # (G_V, G_R, G_H) in GPa
    youngs_modulus: float = 0.0                                        # E_H in GPa
    poisson_ratio: float = 0.0                                         # nu_H (dimensionless)
    universal_anisotropy: float = 0.0                                  # A_U index
    cauchy_pressure: float = 0.0                                       # P_Cauchy in GPa
    pugh_ratio: float = 0.0                                            # B / G ratio

    # 2D Monolayer / Nanomembrane Mechanics
    is_2d: bool = False
    c_vac_length: float = 0.0                                          # Supercell vacuum height (Å)
    stiffness_2d: Optional[np.ndarray] = None                          # 3x3 plane-stress tensor (N/m)
    compliance_2d: Optional[np.ndarray] = None                         # 3x3 plane-stress compliance (m/N)
    youngs_2d: Tuple[float, float] = (0.0, 0.0)                        # (E_x, E_y) in N/m
    poisson_2d: Tuple[float, float] = (0.0, 0.0)                       # (nu_xy, nu_yx)
    shear_2d: float = 0.0                                              # G_xy in N/m
    bulk_modulus_2d: float = 0.0                                       # B_2D = (C11 + C22 + 2*C12)/4 in N/m
    confined_modulus_2d: Tuple[float, float] = (0.0, 0.0)              # (M_x, M_y) in N/m

    # 1D Nanowire / Nanotube Mechanics
    is_1d: bool = False
    periodic_axis_1d: int = 2                                          # 0: x, 1: y, 2: z
    cross_section_area: float = 0.0                                    # Vacuum box transverse area A_box (Å²)
    initial_length_1d: float = 0.0                                     # Undeformed axial cell length L_0 (Å)
    stiffness_1d_nn: float = 0.0                                       # Axial stiffness C_1D (nN)
    stiffness_1d_ev_ang: float = 0.0                                   # Axial stiffness C_1D (eV/Å)
    poisson_1d: float = 0.0                                            # Transverse radial Poisson's ratio

    # Comprehensive Ductility vs. Brittleness Assessment (3D)
    frantsevich_ratio: float = 0.0                                     # G / B ratio
    ductility_verdict: str = "Unknown"                                 # "DUCTILE" or "BRITTLE"
    ductile_criteria_votes: Dict[str, Tuple[float, float, str]] = field(default_factory=dict)

    # Theoretical Polycrystalline Vickers Hardness Models (3D, in GPa)
    hardness_chen: float = 0.0                                         # Chen's model
    hardness_tian: float = 0.0                                         # Tian's model
    hardness_teter: float = 0.0                                        # Teter's model

    # Acoustic, Thermal & Dynamic Mechanical Properties (3D)
    mass_density: Optional[float] = None                               # Material density in g/cm³
    cell_volume: Optional[float] = None                                # Reference cell volume in Å³
    num_atoms: Optional[int] = None                                    # Number of atoms in unit cell
    sound_velocity_longitudinal: Optional[float] = None                # v_l in m/s
    sound_velocity_transverse: Optional[float] = None                  # v_t in m/s
    sound_velocity_average: Optional[float] = None                     # v_m in m/s
    debye_temperature: Optional[float] = None                          # Theta_D in K
    min_thermal_conductivity: Optional[float] = None                   # kappa_min in W/(m*K) (Cahill-Pohl)
    grueneisen_acoustic: Optional[float] = None                        # Acoustic Grüneisen parameter

    # Statistical Regression Metrology & Diagnostic Telemetry
    fit_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    raw_curve_data: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    reference_lattice: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    area_density_si: Optional[float] = field(default=None, init=False)
    directional_extrema: Dict[str, Any] = field(default_factory=dict, init=False)
    directional_files: List[Path] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        """Evaluates derived mechanical, hardness, ductility, and low-dimensional properties."""
        if self.is_1d:
            # 1D Born mechanical stability: C_1D must be strictly positive
            self.is_stable = bool(self.stiffness_1d_nn > 1e-6)
            return

        if not self.is_stable:
            if self.is_2d:
                self.bulk_modulus_2d = np.nan
                self.confined_modulus_2d = (np.nan, np.nan)
            return

        if self.is_2d:
            self._evaluate_2d_derived_properties()
            return

        # 3D Bulk evaluations
        self._evaluate_ductility_card()
        self._evaluate_hardness_models()
        self._evaluate_anharmonic_grueneisen()

        if (
            self.mass_density is not None
            and self.cell_volume is not None
            and self.num_atoms is not None
        ):
            self.compute_acoustic_and_thermal(
                density_g_cm3=self.mass_density,
                cell_volume_ang3=self.cell_volume,
                num_atoms=self.num_atoms,
            )

    def _evaluate_ductility_card(self) -> None:
        """Executes multi-criterion vote on physical ductility vs. brittleness for 3D bulk."""
        b_h = self.bulk_modulus_vrh[2]
        g_h = self.shear_modulus_vrh[2]

        if b_h <= 1e-6 or g_h <= 1e-6:
            return

        pugh = b_h / g_h
        self.pugh_ratio = pugh
        pugh_verdict = "DUCTILE" if pugh > 1.75 else "BRITTLE"
        self.ductile_criteria_votes["Pugh Ratio (B/G)"] = (pugh, 1.75, pugh_verdict)

        frantsevich = g_h / b_h
        self.frantsevich_ratio = frantsevich
        frant_verdict = "DUCTILE" if frantsevich < 0.571 else "BRITTLE"
        self.ductile_criteria_votes["Frantsevich Ratio (G/B)"] = (frantsevich, 0.571, frant_verdict)

        nu = self.poisson_ratio
        nu_verdict = "DUCTILE" if nu > 0.260 else "BRITTLE"
        self.ductile_criteria_votes["Poisson's Ratio (nu)"] = (nu, 0.260, nu_verdict)

        p_c = self.cauchy_pressure
        pc_verdict = "DUCTILE" if p_c > 0.0 else "BRITTLE"
        self.ductile_criteria_votes["Cauchy Pressure (GPa)"] = (p_c, 0.0, pc_verdict)

        ductile_count = sum(
            1 for _, _, v in self.ductile_criteria_votes.values() if v == "DUCTILE"
        )
        total_votes = len(self.ductile_criteria_votes)
        self.ductility_verdict = "DUCTILE" if ductile_count >= (total_votes / 2.0) else "BRITTLE"

    def _evaluate_hardness_models(self) -> None:
        """Evaluates semi-empirical theoretical Vickers hardness models for 3D bulk."""
        b_h = self.bulk_modulus_vrh[2]
        g_h = self.shear_modulus_vrh[2]

        if b_h <= 1e-6 or g_h <= 1e-6:
            return

        try:
            val_chen = 2.0 * ((g_h**3) / (b_h**2)) ** 0.585 - 3.0
            self.hardness_chen = float(max(0.0, val_chen))
        except (ValueError, OverflowError):
            self.hardness_chen = 0.0

        try:
            k = g_h / b_h
            val_tian = 0.92 * (k**1.137) * (g_h**0.708)
            self.hardness_tian = float(max(0.0, val_tian))
        except (ValueError, OverflowError):
            self.hardness_tian = 0.0

        val_teter = 0.1769 * g_h - 2.899
        self.hardness_teter = float(max(0.0, val_teter))

    def _evaluate_2d_derived_properties(self) -> None:
        """Evaluates 2D area compressibility bulk modulus and confined layer stiffness."""
        if not self.is_2d or self.stiffness_2d is None:
            return

        c11 = float(self.stiffness_2d[0, 0])
        c22 = float(self.stiffness_2d[1, 1])
        c12 = float(self.stiffness_2d[0, 1])

        self.bulk_modulus_2d = float(0.25 * (c11 + c22 + 2.0 * c12))
        m_x = c11 - (c12**2) / max(c22, 1e-12)
        m_y = c22 - (c12**2) / max(c11, 1e-12)
        self.confined_modulus_2d = (float(m_x), float(m_y))

    def _evaluate_anharmonic_grueneisen(self) -> None:
        """Evaluates acoustic Grüneisen parameter in the long-wavelength elastic limit."""
        nu = self.poisson_ratio
        if nu < (2.0 / 3.0) and (2.0 - 3.0 * nu) > 1e-6:
            self.grueneisen_acoustic = float(1.5 * (1.0 + nu) / (2.0 - 3.0 * nu))
        else:
            self.grueneisen_acoustic = None

    def compute_acoustic_and_thermal(
        self,
        density_g_cm3: float,
        cell_volume_ang3: float,
        num_atoms: int,
    ) -> None:
        """Evaluates sound velocities, Debye temperature, and minimum thermal conductivity."""
        if self.is_1d or self.is_2d or not self.is_stable:
            return
        if not (
            math.isfinite(density_g_cm3) and density_g_cm3 > 0
            and math.isfinite(cell_volume_ang3) and cell_volume_ang3 > 0
            and math.isfinite(num_atoms) and num_atoms > 0
            and int(num_atoms) == num_atoms
        ):
            raise ValueError("Expected positive density, volume and integer atom count")
        if self.mass_density != density_g_cm3:
            self.directional_extrema.clear()
        self.mass_density = float(density_g_cm3)
        self.cell_volume = float(cell_volume_ang3)
        self.num_atoms = int(num_atoms)

        b_h = self.bulk_modulus_vrh[2]
        g_h = self.shear_modulus_vrh[2]

        if not all(math.isfinite(x) and x > 0 for x in (b_h, g_h)):
            return

        v_l = math.sqrt((b_h + (4.0 / 3.0) * g_h) / density_g_cm3) * 1000.0
        v_t = math.sqrt(g_h / density_g_cm3) * 1000.0
        v_m = ((1.0 / 3.0) * (2.0 / (v_t**3) + 1.0 / (v_l**3))) ** (-1.0 / 3.0)

        self.sound_velocity_longitudinal = float(v_l)
        self.sound_velocity_transverse = float(v_t)
        self.sound_velocity_average = float(v_m)

        vol_m3 = cell_volume_ang3 * 1e-30
        n_density = num_atoms / vol_m3
        theta_d = (HBAR_SI / KB_SI) * ((6.0 * (math.pi**2) * n_density) ** (1.0 / 3.0)) * v_m
        self.debye_temperature = float(theta_d)

        prefactor = 0.5 * ((math.pi / 6.0) ** (1.0 / 3.0)) * KB_SI
        kappa_min = prefactor * (n_density ** (2.0 / 3.0)) * (v_l + 2.0 * v_t)
        self.min_thermal_conductivity = float(kappa_min)

    @property
    def directional(self) -> DirectionalElasticity:
        """Return a fresh analyzer of the fitted tensor without force calls."""
        if self.is_1d or not self.is_stable:
            raise ValueError("Directional analysis needs a stable sheet or bulk cell")
        density = getattr(self, "area_density_si", None)
        if not self.is_2d and self.mass_density is not None:
            density = self.mass_density * 1000
        return DirectionalElasticity(
            self.stiffness_2d if self.is_2d else self.stiffness_matrix,
            density_si=density, lattice=getattr(self, "reference_lattice", None),
        )

    def _prepare_directional(self, reference, params):
        """Attach physical properties before any output is attempted."""
        self.reference_lattice = reference.lattice.copy()
        if self.is_2d:
            area = np.linalg.norm(np.cross(*reference.lattice[:2]))
            self.area_density_si = reference.masses.sum() * AMU_TO_KG * 1e20 / area
        analysis = None
        if params["directional_analysis"] and self.is_stable and not self.is_1d:
            analysis = self.directional
            self.directional_extrema = analysis.extrema()
        return analysis

    def _export(self, analysis, params, prefix, report, tensors, fits):
        """Write the same static and thermal outputs with one plot snapshot."""
        from canvas.io.plot_config import load_plot_config
        from canvas.io.plot_runtime import plot_config_context
        from canvas.soec.plotter import SOECPlotter

        self.save_txt(report)
        self.save_dat(tensors)
        config = load_plot_config(params, launch_dir=params.get("__config_directory__"))
        with plot_config_context(config):
            if analysis is not None:
                self.directional_files = analysis.export(
                    prefix, plane=params.get("section_plane"),
                    plotter=SOECPlotter(self) if config["auto_plot"] else None,
                )
                print(f">>> [SOEC] Directional results: {prefix}_directional/")
            if config["auto_plot"] and self.raw_curve_data:
                self.plot(fits)

    def summary(self) -> str:
        """
        Renders an exhaustive diagnostic ASCII report aligned within 90 columns.

        Returns:
            str: Formatted multi-section text report.
        """
        w = 90
        sep = "=" * w
        d_sep = "-" * w

        lines: List[str] = [sep]

        if self.is_1d:
            title = "1D NANOWIRE / NANOTUBE AXIAL CONSTITUTIVE REPORT"
        elif self.is_2d:
            title = "2D MONOLAYER IN-PLANE SOEC ACCURACY REPORT"
        else:
            title = "3D SECOND-ORDER ELASTIC CONSTANTS (SOEC) & CONSTITUTIVE REPORT"

        lines.append(f"{title:^{w}}")
        lines.append(sep)
        if getattr(self, "derivative_method", "") == "autodiff":
            lines.append("Derivatives            : automatic differentiation")
        lines.append(f"Methodology            : {self.method.upper()}-STRAIN FORMULATION")
        lines.append(
            f"Internal Relaxations   : {'ENABLED (Relaxed-ion)' if self.relaxed else 'DISABLED (Clamped-ion)'}"
        )

        # ---------------------------------------------------------------------
        # 1. 1D Nanowire / Nanotube Specialized Section
        # ---------------------------------------------------------------------
        if self.is_1d:
            axis_name = {0: "x (a-axis)", 1: "y (b-axis)", 2: "z (c-axis)"}.get(
                self.periodic_axis_1d, "z"
            )
            lines.append(f"Periodic Wire Axis     : {axis_name}")
            lines.append(f"Undeformed Length L_0  : {self.initial_length_1d:12.4f} Å")
            lines.append(f"Transverse Vacuum Area : {self.cross_section_area:12.4f} Å²")
            born_status = (
                "STABLE (C_1D > 1e-6 nN)"
                if self.is_stable
                else "UNSTABLE (C_1D <= 1e-6 nN)"
            )
            lines.append(f"Born Stability Status  : {born_status}")

            lines.append(d_sep)
            lines.append(f"{'1D AXIAL TENSILE CONSTITUTIVE PROPERTIES':^{w}}")
            lines.append(d_sep)
            lines.append(f"  Axial Stiffness C_1D (nN)   : {self.stiffness_1d_nn:16.4f} nN")
            lines.append(f"  Axial Stiffness C_1D (eV/Å) : {self.stiffness_1d_ev_ang:16.4f} eV/Å")
            if abs(self.poisson_1d) > 1e-6:
                lines.append(f"  Radial Poisson's Ratio nu   : {self.poisson_1d:16.4f}")

        # ---------------------------------------------------------------------
        # 2. 2D Monolayer Specialized Section
        # ---------------------------------------------------------------------
        elif self.is_2d:
            lines.append(f"Normal Cell Height V/A : {self.c_vac_length:12.4f} Å")
            born_status = (
                "STABLE (Full in-plane stiffness positive definite)"
                if self.is_stable
                else "UNSTABLE (Violation detected)"
            )
            lines.append(f"Born Stability Status  : {born_status}")
            lines.append(
                "2D Stiffness Eigenvalues: "
                + ", ".join(f"{float(ev):10.4f}" for ev in self.eigenvalues)
                + " N/m"
            )

            lines.append(d_sep)
            lines.append(f"{'2D IN-PLANE STIFFNESS TENSOR C_ij (N/m)':^{w}}")
            lines.append(d_sep)
            voigt_2d = ["1 (xx)", "2 (yy)", "6 (xy)"]
            header_row = f"{'':>8} | " + " ".join(f"{lbl:>16}" for lbl in voigt_2d)
            lines.append(header_row)
            lines.append("-" * len(header_row))
            if self.stiffness_2d is not None:
                for idx, row in enumerate(self.stiffness_2d):
                    lines.append(f"{voigt_2d[idx]:>8} | " + " ".join(f"{val:16.4f}" for val in row))

            lines.append(d_sep)
            lines.append(f"{'2D IN-PLANE CONSTITUTIVE MODULI':^{w}}")
            lines.append(d_sep)
            lines.append(f"  Young's Modulus E_x     : {self.youngs_2d[0]:14.4f} N/m")
            lines.append(f"  Young's Modulus E_y     : {self.youngs_2d[1]:14.4f} N/m")
            lines.append(f"  Poisson's Ratio nu_xy   : {self.poisson_2d[0]:14.4f}")
            lines.append(f"  Poisson's Ratio nu_yx   : {self.poisson_2d[1]:14.4f}")
            lines.append(f"  In-plane Shear G_xy     : {self.shear_2d:14.4f} N/m")
            lines.append(f"  2D Area Bulk Modulus B  : {self.bulk_modulus_2d:14.4f} N/m")
            lines.append(f"  Confined Modulus M_x    : {self.confined_modulus_2d[0]:14.4f} N/m")
            lines.append(f"  Confined Modulus M_y    : {self.confined_modulus_2d[1]:14.4f} N/m")

        # ---------------------------------------------------------------------
        # 3. 3D Bulk Continuum Section
        # ---------------------------------------------------------------------
        else:
            born_status = (
                "STABLE (All 6 eigenvalues > 1e-4 GPa)"
                if self.is_stable
                else "UNSTABLE (Minimum eigenvalue <= 1e-4 GPa)"
            )
            lines.append(f"Born Stability Status  : {born_status}")
            lines.append(f"Universal Anisotropy A : {self.universal_anisotropy:12.4f}")
            lines.append(
                "Stiffness Eigenvalues  : "
                + ", ".join(f"{float(ev):8.2f}" for ev in self.eigenvalues)
                + " GPa"
            )

            lines.append(d_sep)
            lines.append(f"{'3D ELASTIC STIFFNESS TENSOR C_ij (GPa)':^{w}}")
            lines.append(d_sep)
            voigt_labels = ["1 (xx)", "2 (yy)", "3 (zz)", "4 (yz)", "5 (xz)", "6 (xy)"]
            header_row = f"{'':>8} | " + " ".join(f"{lbl:>11}" for lbl in voigt_labels)
            lines.append(header_row)
            lines.append("-" * len(header_row))
            for idx, row in enumerate(self.stiffness_matrix):
                lines.append(f"{voigt_labels[idx]:>8} | " + " ".join(f"{val:11.3f}" for val in row))

            lines.append(d_sep)
            lines.append(f"{'POLYCRYSTALLINE ISOTROPIC HOMOGENIZATION (VRH)':^{w}}")
            lines.append(d_sep)
            lines.append(
                f"  Bulk Modulus  : Voigt = {self.bulk_modulus_vrh[0]:8.3f} | "
                f"Reuss = {self.bulk_modulus_vrh[1]:8.3f} | Hill = {self.bulk_modulus_vrh[2]:8.3f} GPa"
            )
            lines.append(
                f"  Shear Modulus : Voigt = {self.shear_modulus_vrh[0]:8.3f} | "
                f"Reuss = {self.shear_modulus_vrh[1]:8.3f} | Hill = {self.shear_modulus_vrh[2]:8.3f} GPa"
            )
            lines.append(f"  Young's Modulus (E)     : {self.youngs_modulus:10.3f} GPa")
            lines.append(f"  Poisson's Ratio (nu)    : {self.poisson_ratio:10.4f}")

            # 3D Ductility Diagnostics
            lines.append(d_sep)
            lines.append(f"{'DUCTILITY VS. BRITTLENESS MULTI-CRITERION DIAGNOSTIC':^{w}}")
            lines.append(d_sep)
            lines.append(
                f"{'Criterion Index':<28} | {'Measured Value':^16} | "
                f"{'Threshold':^16} | {'Diagnosis':^16}"
            )
            lines.append("-" * 84)
            for crit_name, (val, thresh, verdict) in self.ductile_criteria_votes.items():
                lines.append(f"{crit_name:<28} | {val:16.4f} | {thresh:16.4f} | {verdict:^16}")
            lines.append("-" * 84)
            lines.append(f"  Consensus Ductility Assessment: [ {self.ductility_verdict} ]")

            # 3D Hardness Models
            lines.append(d_sep)
            lines.append(f"{'THEORETICAL POLYCRYSTALLINE VICKERS HARDNESS MODELS':^{w}}")
            lines.append(d_sep)
            lines.append(f"  Chen's Model Hardness (H_v)   : {self.hardness_chen:10.3f} GPa")
            lines.append(f"  Tian's Model Hardness (H_v)   : {self.hardness_tian:10.3f} GPa")
            lines.append(f"  Teter's Model Hardness (H_v)  : {self.hardness_teter:10.3f} GPa")

            # 3D Acoustic Properties
            if self.sound_velocity_average is not None:
                lines.append(d_sep)
                lines.append(f"{'ACOUSTIC SOUND VELOCITIES & DEBYE THERMOMECHANICS':^{w}}")
                lines.append(d_sep)
                if self.method.startswith("thermal_"):
                    lines.append("  Isothermal VRH estimates without adiabatic correction")
                else:
                    lines.append("  Isotropic VRH estimates from static elastic moduli")
                if self.cell_volume is not None and self.num_atoms is not None:
                    lines.append(
                        f"  Reference cell: {self.num_atoms} atoms, "
                        f"{self.cell_volume:.6f} Å³"
                    )
                if self.mass_density is not None:
                    lines.append(f"  Mass Density (rho)            : {self.mass_density:10.4f} g/cm³")
                lines.append(
                    f"  Longitudinal Velocity (v_l)   : "
                    f"{self.sound_velocity_longitudinal:10.2f} m/s"
                )
                lines.append(
                    f"  Transverse Velocity (v_t)     : "
                    f"{self.sound_velocity_transverse:10.2f} m/s"
                )
                lines.append(
                    f"  Average Velocity (v_m)        : "
                    f"{self.sound_velocity_average:10.2f} m/s"
                )
                if self.debye_temperature is not None:
                    lines.append(f"  Elastic Debye Temp (Theta_D)  : {self.debye_temperature:10.2f} K")
                if self.min_thermal_conductivity is not None:
                    lines.append(
                        f"  Min Thermal Conductivity (k)  : {self.min_thermal_conductivity:10.4f} W/(m*K) "
                        f"[Cahill-Pohl limit]"
                    )
                if self.grueneisen_acoustic is not None:
                    lines.append(f"  Acoustic Grüneisen Param (g)  : {self.grueneisen_acoustic:10.4f}")

        # ---------------------------------------------------------------------
        # 4. Statistical Regression & Harmonic Fidelity Metrology
        # ---------------------------------------------------------------------
        if not self.is_stable and not self.is_1d:
            lines.append("  Stability check failed. Derived moduli are unavailable (nan).")
        if getattr(self, "directional_extrema", None):
            lines.extend([d_sep, "DIRECTIONAL EXTREMA (numerical estimates)", d_sep])
            if self.is_2d:
                lines.append(f"  Sheet mass density: {self.area_density_si:.7g} kg/m²")
            lines.append("  Cartesian n = loading or propagation, m = transverse")
            lines.append("  v1, v2, ... in ascending phase speed. p = polarization.")
            lines.append("  Degenerate modes have non-unique polarizations.")
            lines.append("  Equivalent symmetry directions may share an extremum.")
            if self.method.startswith("thermal_"):
                lines.append("  Isothermal estimates without adiabatic correction.")
            units = self.directional.units
            for name, limits in self.directional_extrema.items():
                unit = units.get(name, units.get(name + "_min"))
                for bound, row in limits.items():
                    line = f"  {name:16} {bound} {row['value']:12.6g} {unit:6}"
                    for key, symbol in (("direction", "n"), ("transverse", "m"),
                                        ("polarization", "p")):
                        if key in row:
                            coords = " ".join(f"{x:.5f}" for x in row[key])
                            line += f" {symbol}=({coords})"
                    lines.append(line)
        if self.fit_metrics:
            lines.append(d_sep)
            lines.append(f"{'STATISTICAL REGRESSION & HARMONIC FIDELITY AUDIT':^{w}}")
            lines.append(d_sep)
            col_hdr = (
                f"{'Mode / Component':<18} | {'Order':^8} | {'R^2 Score':^12} | "
                f"{'RMSE':^14} | {'Max Residual':^14} | {'Intercept / Offset':^16}"
            )
            lines.append(col_hdr)
            lines.append("-" * len(col_hdr))
            for mode, met in self.fit_metrics.items():
                order_str = "Quadratic" if self.method == "energy" else "Linear"
                r2_val = met.get("r_squared", 0.0)
                rmse_val = met.get("rmse", 0.0)
                max_res = met.get("max_res", 0.0)
                offset = met.get("intercept", 0.0)
                lines.append(
                    f"{mode:<18} | {order_str:^8} | {r2_val:12.6f} | "
                    f"{rmse_val:14.6e} | {max_res:14.6e} | {offset:16.6e}"
                )

        lines.append(sep)
        return "\n".join(lines)

    def save_txt(self, filename: str = "soec_report.txt") -> None:
        """Serializes full SOEC report and compliance matrix to disk."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(self.summary() + "\n\n")
            if self.is_1d:
                compliance = 1.0 / self.stiffness_1d_nn if self.is_stable else np.nan
                f_out.write(f"# 1D Axial Compliance S_1D = {compliance:.8e} 1/nN\n")
            elif self.is_2d and self.compliance_2d is not None:
                f_out.write("# 2D In-plane Compliance Matrix S_ij (m/N):\n")
                np.savetxt(f_out, self.compliance_2d, fmt="%18.10e")
            else:
                f_out.write("# 3D Generalized Compliance Tensor S_ij (1/GPa):\n")
                np.savetxt(f_out, self.compliance_matrix, fmt="%18.10e")
        print(f">>> [SOECResult] Report written to: '{out_path}'")

    def save_dat(self, filename: str = "soec_tensors.dat") -> None:
        """Serializes stiffness and compliance matrices in clean ASCII format."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f_out:
            if self.is_1d:
                f_out.write("# CANVAS 1D Axial Tensile Stiffness C_1D (nN):\n")
                f_out.write(f"{self.stiffness_1d_nn:18.10e}\n")
                f_out.write("\n# CANVAS 1D Axial Tensile Stiffness C_1D (eV/Å):\n")
                f_out.write(f"{self.stiffness_1d_ev_ang:18.10e}\n")
            elif self.is_2d and self.stiffness_2d is not None:
                f_out.write("# CANVAS 2D In-plane Stiffness Matrix C_ij (N/m):\n")
                np.savetxt(f_out, self.stiffness_2d, fmt="%18.10e")
                if self.compliance_2d is not None:
                    f_out.write("\n# CANVAS 2D In-plane Compliance Matrix S_ij (m/N):\n")
                    np.savetxt(f_out, self.compliance_2d, fmt="%18.10e")
            else:
                f_out.write("# CANVAS 3D Stiffness Tensor C_ij (GPa):\n")
                np.savetxt(f_out, self.stiffness_matrix, fmt="%18.10e")
                f_out.write("\n# CANVAS 3D Compliance Tensor S_ij (1/GPa):\n")
                np.savetxt(f_out, self.compliance_matrix, fmt="%18.10e")
            if not self.is_1d:
                # Append comments to preserve the existing numeric blocks.
                if self.is_2d:
                    density = self.area_density_si
                else:
                    density = self.mass_density
                    if density is not None:
                        density *= 1000
                if density is not None:
                    f_out.write(f"# density_si {density:.17g}\n")
                if self.reference_lattice is not None:
                    values = " ".join(map(str, self.reference_lattice.ravel()))
                    f_out.write(f"# lattice_angstrom {values}\n")
        print(f">>> [SOECResult] Tensors saved to: '{out_path}'")

    def plot(self, filename: str = "soec_fits.pdf", **kwargs: Any) -> None:
        """Standard visualization facade delegating directly to SOECPlotter."""
        from canvas.soec.plotter import plot_soec
        plot_soec(self, filename=filename, **kwargs)


# Backward-compatibility class alias
ElasticResult = SOECResult

__all__ = ["SOECResult", "ElasticResult"]


def _bulk_result(
    c_sym: np.ndarray,
    reference: Structure,
    method: str,
    relaxed: bool,
    fit_metrics: Dict[str, Dict[str, float]],
    raw_curves: Dict[str, Dict[str, Any]],
) -> SOECResult:
    """Use the same reference cell for stiffness, mass and number density."""
    if not np.isfinite(c_sym).all():
        raise ValueError("Non-finite bulk stiffness")
    volume = reference.volume
    masses = reference.masses
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Reference volume must be finite and positive")
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Atomic masses must be finite and positive")

    eigenvalues = np.linalg.eigvalsh(c_sym)
    stable = bool(eigenvalues[0] > 1e-4)
    common = dict(
        method=method,
        relaxed=relaxed,
        stiffness_matrix=c_sym,
        eigenvalues=eigenvalues,
        is_stable=stable,
        mass_density=float(masses.sum()) * AMU_TO_KG * 1e27 / volume,
        cell_volume=volume,
        num_atoms=reference.num_atoms,
        fit_metrics=fit_metrics,
        raw_curve_data=raw_curves,
    )
    if not stable:
        return SOECResult(
            **common,
            compliance_matrix=np.full_like(c_sym, np.nan),
            bulk_modulus_vrh=(np.nan,) * 3,
            shear_modulus_vrh=(np.nan,) * 3,
            youngs_modulus=np.nan,
            poisson_ratio=np.nan,
            universal_anisotropy=np.nan,
            cauchy_pressure=np.nan,
            pugh_ratio=np.nan,
            frantsevich_ratio=np.nan,
            hardness_chen=np.nan,
            hardness_tian=np.nan,
            hardness_teter=np.nan,
        )

    s_matrix = np.linalg.inv(c_sym)
    b_v = float(np.sum(c_sym[:3, :3]) / 9.0)
    g_v = float(
        (
            np.trace(c_sym[:3, :3])
            - np.sum(np.triu(c_sym[:3, :3], k=1))
            + 3.0 * np.trace(c_sym[3:, 3:])
        )
        / 15.0
    )

    b_r = float(1.0 / np.sum(s_matrix[:3, :3]))
    g_r = float(
        15.0
        / (
            4.0 * np.trace(s_matrix[:3, :3])
            - 4.0 * np.sum(np.triu(s_matrix[:3, :3], k=1))
            + 3.0 * np.trace(s_matrix[3:, 3:])
        )
    )

    b_h = 0.5 * (b_v + b_r)
    g_h = 0.5 * (g_v + g_r)
    youngs = 9.0 * b_h * g_h / max(3.0 * b_h + g_h, 1e-6)
    nu = (3.0 * b_h - 2.0 * g_h) / max(2.0 * (3.0 * b_h + g_h), 1e-6)
    a_u = float(5.0 * (g_v / g_r) + (b_v / b_r) - 6.0)
    cauchy_p = float(
        (c_sym[0, 1] + c_sym[0, 2] + c_sym[1, 2]) / 3.0
        - (c_sym[3, 3] + c_sym[4, 4] + c_sym[5, 5]) / 3.0
    )
    pugh = float(b_h / g_h)

    return SOECResult(
        **common,
        compliance_matrix=s_matrix,
        bulk_modulus_vrh=(b_v, b_r, b_h),
        shear_modulus_vrh=(g_v, g_r, g_h),
        youngs_modulus=youngs,
        poisson_ratio=nu,
        universal_anisotropy=a_u,
        cauchy_pressure=cauchy_p,
        pugh_ratio=pugh,
    )
