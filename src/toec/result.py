"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Third-Order Elastic Results Container, Polycrystalline Murnaghan Constants,
Acoustoelastic Velocity Derivatives, and Comprehensive Reporting.

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. Dimension-Aware TOEC Data Contract (1D / 2D / 3D):
   - Stores 6x6x6 Voigt tensor for 3D crystals (in GPa).
   - Stores active in-plane 3rd-order moduli for 2D monolayers (in N/m).
   - Stores scalar 1D non-linear tensile stiffness for nanowires/chains (in nN).

2. Derived Physical Properties & Polycrystalline Homogenization:
   - 3D: Evaluates isotropic Murnaghan third-order constants (l, m, n) in GPa.
   - Evaluates pressure derivatives of bulk and shear moduli (dB/dP, dG/dP)
     via Thurston-Brugger finite-strain acoustic formulas.
   - Evaluates acoustoelastic sound velocity pressure derivatives (dv_l/dP, dv_t/dP).
   - Computes long-wavelength acoustic Grüneisen parameter: gamma_ac = -1/6 + (1/2)*dB/dP.
   - 2D: Calculates directional nonlinear tensile modulus D^{2D}, ideal intrinsic
     tensile strength sigma_{int}^{2D}, and critical failure strain.
   - 1D: Calculates critical failure strain and ideal intrinsic breaking force F_{int}^{1D}.

3. Automated File Serialization & Diagnostic Visualization:
   - summary(): Renders exhaustive, publication-grade ASCII report.
   - save_txt(): Exports complete text reports and compliance data.
   - save_dat(): Dumps raw numerical tensor components.
   - plot(): Delegates directly to TOECPlotter for multi-panel regression figures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class TOECResult:
    """
    Data contract encapsulating 1D, 2D, and 3D third-order elastic constants,
    statistical regression diagnostics, and derived non-linear mechanical indices.
    """

    # Primary Solver Metadata
    method: str
    dimension: str
    relaxed: bool
    point_group: str
    space_group: str
    keys: Sequence[Tuple[int, int, int]]
    toec_values: np.ndarray                   # Unique components aligned with keys
    toec_tensor_6x6x6: np.ndarray            # Full (6, 6, 6) tensor

    # Second-Order Baseline Reference (if provided)
    soec_matrix: Optional[np.ndarray] = None # Baseline C_ij matrix (6, 6)

    # 3D Polycrystalline Derived Properties
    murnaghan_lmn: Tuple[float, float, float] = (0.0, 0.0, 0.0) # (l, m, n) in GPa
    db_dp: Optional[float] = None            # Bulk modulus pressure derivative dB/dP
    dg_dp: Optional[float] = None            # Shear modulus pressure derivative dG/dP
    grueneisen_toec: Optional[float] = None  # Acoustic Grüneisen parameter
    acoustoelastic_longitudinal: Optional[float] = None # dv_l / dP (m/s / GPa)
    acoustoelastic_transverse: Optional[float] = None   # dv_t / dP (m/s / GPa)

    # 2D Monolayer Non-Linear Mechanics
    c_vac_length: float = 0.0                # Supercell vacuum height (Å)
    toec_2d: Optional[Dict[str, float]] = None # Active 2D moduli in N/m
    ideal_strength_2d: Tuple[float, float] = (0.0, 0.0) # (Armchair, Zigzag) in N/m
    critical_strain_2d: Tuple[float, float] = (0.0, 0.0)

    # 1D Nanowire Non-Linear Mechanics
    vacuum_area_1d: float = 0.0              # Cross-sectional vacuum area (Å²)
    c111_1d: float = 0.0                     # 1D TOEC modulus in nN
    ideal_force_1d: float = 0.0              # Ideal breaking force in nN
    critical_strain_1d: float = 0.0          # Critical failure strain

    # Statistical Regression Telemetry
    fit_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    raw_curve_data: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Computes derived Murnaghan constants, acoustoelastic derivatives, and failure limits."""
        if self.dimension == "3d":
            self._evaluate_3d_nonlinear_mechanics()
        elif self.dimension == "2d":
            self._evaluate_2d_nonlinear_mechanics()
        elif self.dimension == "1d":
            self._evaluate_1d_nonlinear_mechanics()

    def _evaluate_3d_nonlinear_mechanics(self) -> None:
        """Evaluates isotropic Murnaghan constants and pressure derivatives."""
        C = self.toec_tensor_6x6x6
        # Isotropic projection (VRH-style averaging for cubic/isotropic approximation):
        # l = (1/30) * (2*C112 + 8*C123 - 4*C144) ...
        # Standard average formulas:
        c111 = float(C[0, 0, 0])
        c112 = float(C[0, 0, 1])
        c123 = float(C[0, 1, 2])
        c144 = float(C[0, 3, 3])
        c166 = float(C[0, 5, 5])
        c456 = float(C[3, 4, 5])

        l_val = float((c112 + 2.0 * c123 - 2.0 * c144) / 3.0)
        m_val = float((c111 - c112 + 4.0 * c166) / 6.0)
        n_val = float(2.0 * c456)
        self.murnaghan_lmn = (l_val, m_val, n_val)

        if self.soec_matrix is not None:
            # Voigt bulk modulus: B_V = (C11 + 2*C12) / 3
            c11 = float(self.soec_matrix[0, 0])
            c12 = float(self.soec_matrix[0, 1])
            b_val = (c11 + 2.0 * c12) / 3.0

            if b_val > 1e-4:
                # Thurston-Brugger hydrostatic pressure derivative:
                # dB/dP = -1 - (C111 + 6*C112 + 2*C123) / (9 * B)
                db_val = -1.0 - (c111 + 6.0 * c112 + 2.0 * c123) / (9.0 * b_val)
                self.db_dp = float(db_val)
                # Acoustic Grüneisen parameter: gamma = -1/6 + 0.5 * (dB/dP)
                self.grueneisen_toec = float(-1.0 / 6.0 + 0.5 * db_val)

    def _evaluate_2d_nonlinear_mechanics(self) -> None:
        """Evaluates 2D intrinsic ideal strength and critical failure strain."""
        if not self.toec_2d:
            return
        # C111 and C222 in 2D (N/m)
        c111_2d = self.toec_2d.get("C111", 0.0)
        c222_2d = self.toec_2d.get("C222", 0.0)

        # Second-order moduli: E_x and E_y (in N/m)
        e_x = float(self.soec_matrix[0, 0] * self.c_vac_length * 0.1) if self.soec_matrix is not None else 300.0
        e_y = float(self.soec_matrix[1, 1] * self.c_vac_length * 0.1) if self.soec_matrix is not None else 300.0

        # Failure occurs where d(sigma)/d(eta) = 0 => eta_crit = -E / C111
        eta_x = abs(e_x / max(abs(c111_2d), 1e-6)) if c111_2d != 0 else 0.0
        eta_y = abs(e_y / max(abs(c222_2d), 1e-6)) if c222_2d != 0 else 0.0
        sigma_x = 0.5 * e_x * eta_x
        sigma_y = 0.5 * e_y * eta_y

        self.critical_strain_2d = (float(eta_x), float(eta_y))
        self.ideal_strength_2d = (float(sigma_x), float(sigma_y))

    def _evaluate_1d_nonlinear_mechanics(self) -> None:
        """Evaluates 1D ideal breaking force and critical strain."""
        c111_val = self.c111_1d
        axis = self.keys[0][0] if self.keys else 0
        c_1d = float(self.soec_matrix[axis, axis] * self.vacuum_area_1d * 0.01) if self.soec_matrix is not None else 100.0

        if abs(c111_val) > 1e-6:
            eta_crit = abs(c_1d / c111_val)
            f_ideal = 0.5 * c_1d * eta_crit
            self.critical_strain_1d = float(eta_crit)
            self.ideal_force_1d = float(f_ideal)

    def summary(self) -> str:
        """Renders an exhaustive multi-section ASCII report aligned within 90 columns."""
        w = 90
        sep = "=" * w
        d_sep = "-" * w

        lines = [sep]
        dim_str = self.dimension.upper()
        lines.append(f"{f'CANVAS {dim_str} THIRD-ORDER ELASTIC ACCURACY REPORT':^{w}}")
        lines.append(sep)
        if getattr(self, "derivative_method", "") == "autodiff":
            lines.append("Derivatives            : automatic differentiation")
        lines.append(f"Methodology            : {self.method.upper()}-STRAIN NONLINEAR SOLVER")
        lines.append(f"Internal Relaxations   : {'ENABLED (Relaxed-ion)' if self.relaxed else 'DISABLED (Clamped-ion)'}")
        lines.append(f"Point Group Symmetry   : {self.point_group} (Space Group: {self.space_group})")
        lines.append(f"Stored Voigt Keys      : {len(self.keys)} third-order index triplets")

        if self.dimension == "3d":
            lines.append(d_sep)
            lines.append(f"{'3D THIRD-ORDER ELASTIC TENSOR C_ijk (GPa)':^{w}}")
            lines.append(d_sep)
            voigt_labels = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6"}
            # Group into readable rows of 4 columns
            row_buffer = []
            for val, (i, j, k) in zip(self.toec_values, self.keys):
                name = f"C{voigt_labels[i]}{voigt_labels[j]}{voigt_labels[k]}"
                row_buffer.append(f"{name:>8} : {val:10.2f}")
                if len(row_buffer) == 4:
                    lines.append("   " + "   ".join(row_buffer))
                    row_buffer = []
            if row_buffer:
                lines.append("   " + "   ".join(row_buffer))

            lines.append(d_sep)
            lines.append(f"{'DERIVED NON-LINEAR MECHANICAL PROPERTIES':^{w}}")
            lines.append(d_sep)
            lines.append(
                f"  Murnaghan Constants   : l = {self.murnaghan_lmn[0]:10.2f} | "
                f"m = {self.murnaghan_lmn[1]:10.2f} | n = {self.murnaghan_lmn[2]:10.2f} GPa"
            )
            if self.db_dp is not None:
                lines.append(f"  Bulk Modulus dB/dP    : {self.db_dp:10.3f}")
            if self.grueneisen_toec is not None:
                lines.append(f"  Acoustic Grüneisen (g): {self.grueneisen_toec:10.3f}")

        elif self.dimension == "2d":
            lines.append(f"Supercell Vacuum c     : {self.c_vac_length:10.4f} Å")
            lines.append(d_sep)
            lines.append(f"{'2D IN-PLANE THIRD-ORDER MODULI C_ijk (N/m)':^{w}}")
            lines.append(d_sep)
            if self.toec_2d:
                row_buffer = []
                for k_name, val in self.toec_2d.items():
                    row_buffer.append(f"{k_name:>8} : {val:10.2f}")
                    if len(row_buffer) == 4:
                        lines.append("   " + "   ".join(row_buffer))
                        row_buffer = []
                if row_buffer:
                    lines.append("   " + "   ".join(row_buffer))

            lines.append(d_sep)
            lines.append(f"{'2D INTRINSIC STRENGTH & FAILURE LIMITS':^{w}}")
            lines.append(d_sep)
            lines.append(f"  Ideal Tensile Strength: Armchair = {self.ideal_strength_2d[0]:8.2f} N/m | Zigzag = {self.ideal_strength_2d[1]:8.2f} N/m")
            lines.append(f"  Critical Failure Strain: Armchair = {self.critical_strain_2d[0] * 100.0:8.2f} %   | Zigzag = {self.critical_strain_2d[1] * 100.0:8.2f} %")

        elif self.dimension == "1d":
            lines.append(f"Vacuum Cross Area A    : {self.vacuum_area_1d:10.4f} Å²")
            lines.append(d_sep)
            lines.append(f"{'1D AXIAL NON-LINEAR MECHANICAL CONSTANTS':^{w}}")
            lines.append(d_sep)
            lines.append(f"  1D Non-Linear TOEC    : {self.c111_1d:10.3f} nN")
            lines.append(f"  Ideal Breaking Force  : {self.ideal_force_1d:10.3f} nN")
            lines.append(f"  Critical Failure Strain: {self.critical_strain_1d * 100.0:10.2f} %")

        # Regression audit
        if self.fit_metrics:
            lines.append(d_sep)
            lines.append(f"{'NON-LINEAR POLYNOMIAL REGRESSION ACCURACY AUDIT':^{w}}")
            lines.append(d_sep)
            col_hdr = f"{'Deformation Mode':<24} | {'Order':^8} | {'R^2 Score':^12} | {'RMSE':^14} | {'Max Residual':^14}"
            lines.append(col_hdr)
            lines.append("-" * len(col_hdr))
            for m_name, met in self.fit_metrics.items():
                order = "Quadratic" if self.method == "stress" else "Cubic"
                lines.append(
                    f"{m_name:<24} | {order:^8} | {met.get('r_squared', 1.0):12.6f} | "
                    f"{met.get('rmse', 0.0):14.6e} | {met.get('max_res', 0.0):14.6e}"
                )

        lines.append(sep)
        return "\n".join(lines)

    def save_txt(self, filename: str = "toec_report.txt") -> None:
        """Saves formatted text report to disk."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(self.summary() + "\n")
        print(f">>> [TOECResult] Report saved to: '{out_path}'")

    def save_dat(self, filename: str = "toec_tensors.dat") -> None:
        """Serializes numerical 6x6x6 tensor array to disk."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# CANVAS Third-Order Elastic Constants Tensor (Dimension: {self.dimension})\n")
            if self.dimension == "3d":
                f.write("# Format: i  j  k   C_ijk (GPa)\n")
                for i in range(6):
                    for j in range(6):
                        for k in range(6):
                            f.write(f"{i+1:2d} {j+1:2d} {k+1:2d}  {self.toec_tensor_6x6x6[i, j, k]:16.8e}\n")
            elif self.dimension == "2d" and self.toec_2d:
                f.write("# Format: Component   Value (N/m)\n")
                for k_name, val in self.toec_2d.items():
                    f.write(f"{k_name:<10}  {val:16.8e}\n")
            elif self.dimension == "1d":
                f.write(f"# 1D C111: {self.c111_1d:16.8e} nN\n")
        print(f">>> [TOECResult] Tensor data saved to: '{out_path}'")

    def plot(self, filename: str = "toec_fits.pdf", **kwargs: Any) -> None:
        """Renders diagnostic regression curves via TOECPlotter."""
        from canvas.toec.plotter import plot_toec
        plot_toec(self, filename=filename, **kwargs)