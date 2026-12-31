"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.toec.engine
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & THEORETICAL FORMULATION:
================================================================================
1. Adaptive Dimensionality Resolution (1D / 2D / 3D):
   Audits vacuum gaps along lattice dimensions to determine whether the target
   is a 1D nanowire, 2D monolayer, or 3D bulk crystal.

2. Clamped-Cell Internal Atomic Relaxation:
   Evaluates strained configurations with cell metrics clamped to L_def = L_0 @ F^T,
   while thoroughly relaxing internal coordinates (relax_mode='positions') to
   guarantee relaxed-ion non-linear elastic constants.

3. Strict 80-Column Universal Terminal Evaluation Logger:
   Synchronously logs both the primary conjugate force/stress metric and the
   scalar strain energy across both stress-strain and energy-strain workflows,
   completely eliminating terminal line-wrapping and interface discrepancies.

4. Exact Tensor Contraction Solvers:
   - Stress-Strain Solver:
     Fits quadratic curves to 2nd PK stresses: S_alpha(delta) = S_0 + A*delta + 0.5*B*delta^2.
     Relates curvature B_alpha directly to C_ijk via exact full-rank tensor contraction:
         B_alpha = sum_{beta, gamma} C_{alpha, beta, gamma} * u_beta * u_gamma
   - Energy-Strain Solver:
     Fits cubic polynomials to energy: Delta U(delta) = U_0 + sig*delta + 0.5*K2*delta^2 + (1/6)*K3*delta^3.
     Relates K3 / V_0 to C_ijk via rank-3 tensor contraction:
         K3 / V_0 = sum_{a, b, c} C_{a, b, c} * u_a * u_b * u_c

5. Checkpoint & Fault-Tolerance Engine:
   Atomically dumps step evaluations (both stress and Delta U) into checkpoint.json
   to guarantee seamless crash recovery without loss of diagnostic state.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure
from canvas.core.geometry import axial_periodic_direction
from canvas.io.plot_config import cast_plot_value
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint, sanitize_for_json
from canvas.potentials.base import BasePotential
from canvas.potentials.capabilities import check_applicability
from canvas.relax.optimizer import StructureOptimizer
from canvas.relax.sampling import fixed_cell_samples, sample_resources, strain_grid
from canvas.toec.deformations import (
    apply_finite_strain,
    get_toec_energy_modes,
    get_toec_stress_modes,
    stress_tensor_to_voigt_2nd_pk,
)
from canvas.toec.result import TOECResult
from canvas.toec.schema import resolve_toec_params
from canvas.toec.symmetry import CrystalTOECSymmetry, toec_vector_to_tensor_6x6x6


class TOECEngine:
    """
    Automated execution engine for determining 1D, 2D, and 3D third-order
    elastic stiffness tensors via finite-strain polynomial fitting.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initializes the TOEC execution engine.

        Args:
            struct (Structure): Undeformed primitive reference structure.
            potential (BasePotential): Interatomic potential or neural network calculator.
            params (Optional[Dict[str, Any]]): TOEC configuration parameters.
        """
        self.primitive: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        check_applicability(potential, "toec")
        self._auto_plot = cast_plot_value("auto_plot", (params or {}).get("auto_plot", True))
        self.params: Dict[str, Any] = resolve_toec_params(params)
        self._resources = sample_resources(self.params, potential, "toec")

        self.method: Literal["stress", "energy"] = str(self.params["toec_method"]).lower()
        self.relax_atoms: bool = bool(self.params["relax_atoms"])
        self.auto_relax: bool = bool(self.params["auto_relax"])
        self.fmax: float = float(self.params["force_tol"])

        self.strain_range: float = float(self.params["strain_range"])
        self.num_points: int = int(self.params["num_points"])
        if not np.isfinite(self.strain_range) or self.strain_range <= 0:
            raise ValueError("Elastic strain_range must be finite and positive")
        if self.method == "energy" and self.num_points < 4:
            raise ValueError("TOEC energy fitting requires at least two strain pairs")
        self.output_prefix: str = str(self.params.get("output_prefix", "CANVAS"))
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.checkpoint_file: Path = Path(self.params.get("checkpoint_file", "checkpoint.json"))
        self.periodic_axis_1d: int = int(self.params["periodic_axis_1d"])

        # Dimensionality analysis
        self.dimension, self.c_vac_length, self.vacuum_area_1d = self._resolve_dimensionality()

        if self.dimension == "1d":
            self.periodic_axis_1d = axial_periodic_direction(
                self.primitive.lattice, self.primitive.pbc, self.periodic_axis_1d
            )
            self.vacuum_area_1d = self.primitive.volume / np.linalg.norm(
                self.primitive.lattice[self.periodic_axis_1d]
            )
        elif self.dimension == "2d" and self.primitive.pbc_dimension == 2:
            if self.primitive.pbc != (True, True, False):
                raise ValueError("2D elasticity currently requires xy periodicity")

        # Build symmetric strain sampling grid (e.g., symmetric about 0.0)
        half_pts = max(1, self.num_points // 2)
        pos_strains = np.linspace(self.strain_range / half_pts, self.strain_range, half_pts)
        self.strains: np.ndarray = np.concatenate([-pos_strains[::-1], [0.0], pos_strains])

        # Symmetry projection setup
        self.symmetry = CrystalTOECSymmetry(
            structure=self.primitive,
            dimension=self.dimension,
            symprec=float(self.params["symprec"]),
        )
        if self.dimension == "1d":
            axis = self.periodic_axis_1d
            self.symmetry.keys = [(axis, axis, axis)]

    def _identity(self):
        """Return the identity of the reference calculation and strain protocol."""
        if not hasattr(self, "_native_identity"):
            self._native_identity = calculation_identity(
                self.primitive, self.potential, self.params, type(self).__name__
            )
        return self._native_identity

    def _resolve_dimensionality(self) -> Tuple[Literal["1d", "2d", "3d"], float, float]:
        """Audits structure vacuum gaps to establish 1D, 2D, or 3D character."""
        dim_cfg = str(self.params.get("dimension", "auto")).strip().lower()
        c_len = float(np.linalg.norm(self.primitive.lattice[2]))
        a_cross_b = float(np.linalg.norm(np.cross(self.primitive.lattice[1], self.primitive.lattice[2])))

        if self.primitive.pbc_dimension in (1, 2):
            return f"{self.primitive.pbc_dimension}d", c_len, a_cross_b
        if dim_cfg in ("1d", "2d", "3d"):
            return dim_cfg, c_len, a_cross_b

        lengths = [np.linalg.norm(v) for v in self.primitive.lattice]
        coords = self.primitive.cartesian_coords
        spans = [
            float(np.max(coords[:, i]) - np.min(coords[:, i])) if len(coords) > 0 else 0.0
            for i in range(3)
        ]
        vacuum_gaps = [lengths[i] - spans[i] for i in range(3)]
        num_vacuum = sum(1 for gap in vacuum_gaps if gap > 8.0)

        if num_vacuum == 2:
            return "1d", c_len, a_cross_b
        elif num_vacuum == 1:
            return "2d", c_len, a_cross_b
        return "3d", c_len, a_cross_b

    def _pre_relax(self) -> Tuple[Structure, float]:
        """Pre-relaxes reference structure to guarantee strict ground-state equilibrium."""
        if not self.auto_relax:
            e0, _, _ = self.potential.compute(self.primitive)
            return self.primitive.copy(), float(e0)

        sys.stdout.write(">>> [TOECEngine] Pre-relaxing undeformed ground state...\n")
        sys.stdout.flush()

        opt_params = self.params.copy()
        opt_params["relax_mode"] = "positions" if self.dimension in ("1d", "2d") else "both"
        opt_params["force_tol"] = self.fmax
        opt_params["grad_tol"] = 1e-6
        opt_params["max_iters"] = int(self.params.get("max_iters", 200))
        opt_params["print_interval"] = 0
        opt_params["nprint"] = 0
        opt_params["verbose"] = False
        opt_params["traj_interval"] = 0

        optimizer = StructureOptimizer(self.primitive, self.potential, opt_params)
        eq_struct = optimizer.run()
        if optimizer.result is None or not optimizer.result.converged:
            raise RuntimeError("Elastic reference relaxation did not converge")
        e0, _, _ = self.potential.compute(eq_struct)
        sys.stdout.write(">>> [TOECEngine] Pre-relaxation completed.\n")
        sys.stdout.flush()
        return eq_struct, float(e0)

    def _strain_samples(self, reference, modes, cached):
        """Pull each Cauchy stress back with its own deformation gradient."""
        patterns = ((i, mode[2]) for i, mode in enumerate(modes))
        points = strain_grid(self, reference, patterns, cached, apply_finite_strain)
        samples = fixed_cell_samples(self, points, elastic=True)
        for energy, stress, _, gradient in samples:
            yield energy, stress_tensor_to_voigt_2nd_pk(stress, gradient)

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_fit: np.ndarray) -> Dict[str, float]:
        """Calculates regression quality metrics for polynomial fits."""
        residuals = y_true - y_fit
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-14 else 1.0
        rmse = float(np.sqrt(np.mean(residuals**2)))
        max_res = float(np.max(np.abs(residuals)))
        return {"r_squared": float(r2), "rmse": rmse, "max_res": max_res}

    def _print_evaluation_header(self) -> None:
        """
        Renders a standardized, strictly calibrated 80-column ASCII table header.
        Total characters sum exactly to 80:
        Fields: Eval(6) + Mode(16) + Strain(14) + Mech(16) + Delta_U(16) = 68
        Separators: " | " x 4 = 12
        Total width: 68 + 12 = 80 chars.
        """
        if self.dimension == "1d":
            mech_title = "Tension (nN)"
        elif self.dimension == "2d":
            mech_title = "Force (N/m)"
        else:
            mech_title = "Stress (GPa)"

        sep_double = "=" * 80
        sep_single = f"{'-' * 7}+{'-' * 18}+{'-' * 16}+{'-' * 18}+{'-' * 17}"

        header = (
            f"{'Eval':^6} | {'Mode':^16} | {'Strain (%)':^14} | "
            f"{mech_title:^16} | {'Delta U (eV)':^16}"
        )

        sys.stdout.write(f"\n{sep_double}\n")
        sys.stdout.write(f"{header}\n")
        sys.stdout.write(f"{sep_single}\n")
        sys.stdout.flush()

    @staticmethod
    def _log_deformation_step(
        eval_idx: int,
        mode_label: str,
        strain_val: float,
        mech_val: float,
        delta_u: float,
    ) -> None:
        """
        Prints an evaluation row strictly formatted to 80 ASCII characters.
        Perfectly aligns with the static boundaries defined in _print_evaluation_header.
        """
        strain_pct = strain_val * 100.0
        line = (
            f"{eval_idx:6d} | {mode_label:^16} | {strain_pct:12.3f} % | "
            f"{mech_val:16.4f} | {delta_u:16.6f}"
        )
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    def _scale_mechanical_response(self, s_voigt: np.ndarray, target_col: int) -> float:
        """Converts 3D 2nd PK stress into dimension-appropriate conjugate mechanical scalar."""
        if self.dimension == "1d":
            return float(s_voigt[target_col] * self.vacuum_area_1d * 0.1)
        elif self.dimension == "2d":
            return float(s_voigt[target_col] * self.c_vac_length * 0.1)
        return float(s_voigt[target_col])

    def _print_solver_banner(self, solver_name: str, num_modes: int, total_evals: int) -> None:
        """
        Renders a standardized execution banner with space group, point group,
        and explicit independent SOEC and TOEC components.
        """
        w = 80
        sep = "=" * w
        sym = self.symmetry

        # Assemble independent SOEC representation
        soec_labels = sym.independent_soec_labels
        soec_count = len(soec_labels) if soec_labels else 21
        soec_str = f" ({', '.join(soec_labels)})" if soec_labels else ""

        # Assemble independent TOEC representation
        toec_labels = sym.independent_toec_labels
        toec_count = sym.num_independent
        toec_str = f" ({', '.join(toec_labels)})" if toec_labels else ""

        # Format space group and point group
        if self.dimension == "3d":
            spg_text = f"{sym.space_group} (No. {sym.space_group_number})"
            ptg_text = f"{sym.point_group} ({sym.crystal_system})"
        else:
            spg_text = f"{sym.space_group}"
            ptg_text = f"{sym.point_group}"

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(f"  CANVAS TOEC ENGINE : {solver_name}\n")
        sys.stdout.write(f"  Dimensionality      : {self.dimension.upper()}\n")
        sys.stdout.write(f"  Canonical Modes     : {num_modes} deformation patterns ({total_evals} evaluations)\n")
        sys.stdout.write(f"  Strain Amplitude    : +/-{self.strain_range * 100.0:.2f} %\n")
        sys.stdout.write(f"  Crystal Space Group : {spg_text}\n")
        sys.stdout.write(f"  Point Group Symmetry: {ptg_text}\n")
        if self.dimension == "3d":
            sys.stdout.write(f"  Independent SOEC    : {soec_count}{soec_str}\n")
            sys.stdout.write(f"  Independent TOEC    : {toec_count}{toec_str}\n")
        else:
            sys.stdout.write(f"  Independent TOEC    : {toec_count}\n")
        sys.stdout.write(f"{sep}\n")
        sys.stdout.flush()

    def _solve_stress_strain(
        self, eq_struct: Structure, e0: float
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
        """Executes the quadratic stress-strain non-linear solver."""
        modes = get_toec_stress_modes(self.dimension, self.periodic_axis_1d)
        total_evals = len(modes) * len(self.strains)

        # Print standardized banner with symmetry breakdown
        self._print_solver_banner(
            solver_name="QUADRATIC STRESS-STRAIN SOLVER",
            num_modes=len(modes),
            total_evals=total_evals,
        )

        # Display standardized 80-column header
        self._print_evaluation_header()

        cached_evals: Dict[str, Dict[str, Any]] = {}
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT_TOEC.json", "CHECKPOINT.json")
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt:
                validate_checkpoint_identity(ckpt, self._identity())
            if ckpt and ckpt.get("task_type") == "toec_stress":
                cached_evals = ckpt.get("engine_state", {}).get("completed_evaluations", {})

        eval_count = 0
        curvatures: Dict[str, np.ndarray] = {}
        slopes: Dict[str, np.ndarray] = {}
        fit_metrics: Dict[str, Dict[str, float]] = {}
        raw_curve_data: Dict[str, Dict[str, Any]] = {}

        samples = self._strain_samples(eq_struct, modes, cached_evals)
        for mode_idx, (m_label, indices, _) in enumerate(modes):
            stress_points: List[np.ndarray] = []
            target_col = indices[0]

            for delta_idx, delta in enumerate(self.strains):
                eval_count += 1
                key_str = f"mode_{mode_idx}_pt_{delta_idx}"

                if key_str in cached_evals:
                    entry = cached_evals[key_str]
                    s_v = np.array(entry["stress"], dtype=np.float64)
                    du_val = float(entry.get("delta_u", 0.0))
                    stress_points.append(s_v)

                    disp_val = self._scale_mechanical_response(s_v, target_col)
                    self._log_deformation_step(
                        eval_idx=eval_count,
                        mode_label=f"*{m_label}",
                        strain_val=delta,
                        mech_val=disp_val,
                        delta_u=du_val,
                    )
                    continue

                energy, s_v = next(samples)
                du_val = float(energy - e0)
                stress_points.append(s_v)

                cached_evals[key_str] = {
                    "stress": s_v.tolist(),
                    "delta_u": du_val,
                }

                # Save atomic checkpoint with both stress and Delta U
                ckpt_payload = {
                    "calculation_identity": self._identity(),
                    "canvas_version": "0.1.0",
                    "task_type": "toec_stress",
                    "completed_step": eval_count,
                    "total_steps": total_evals,
                    "structure": sanitize_for_json(eq_struct),
                    "engine_state": {"completed_evaluations": cached_evals},
                }
                atomic_dump_json(ckpt_payload, self.checkpoint_file)

                disp_val = self._scale_mechanical_response(s_v, target_col)
                self._log_deformation_step(
                    eval_idx=eval_count,
                    mode_label=m_label,
                    strain_val=delta,
                    mech_val=disp_val,
                    delta_u=du_val,
                )

            stresses_arr = np.array(stress_points)  # Shape: (num_points, 6)

            # Quadratic polynomial regression for each stress component:
            # S_alpha(delta) = p[2] + p[1]*delta + p[0]*delta^2
            # Curvature B_alpha = d^2(S_alpha)/d(delta)^2 = 2.0 * p[0]
            mode_curv = np.zeros(6, dtype=np.float64)
            mode_slope = np.zeros(6, dtype=np.float64)
            for alpha in range(6):
                poly = np.polyfit(self.strains, stresses_arr[:, alpha], deg=2)
                mode_curv[alpha] = 2.0 * poly[0]
                mode_slope[alpha] = poly[1]

            curvatures[m_label] = mode_curv
            slopes[m_label] = mode_slope

            primary_col = indices[0]
            fitted_y = np.polyval(np.polyfit(self.strains, stresses_arr[:, primary_col], deg=2), self.strains)
            fit_metrics[m_label] = self._compute_metrics(stresses_arr[:, primary_col], fitted_y)
            raw_curve_data[m_label] = {
                "strains": self.strains,
                "responses": stresses_arr[:, primary_col],
                "fits": fitted_y,
                "unit": "GPa",
            }

        samples.close()
        sys.stdout.write(f"{'=' * 80}\n\n")
        sys.stdout.flush()

        # =====================================================================
        # Exact Design Matrix Assembly (Stress Method)
        # Exact relation: B_alpha = sum_{beta, gamma} C_{alpha, beta, gamma} * u_beta * u_gamma
        # =====================================================================
        n_unique = self.symmetry.num_unique
        eq_rows = []
        rhs_b = []

        active_alphas = (
            [0, 1, 5]
            if self.dimension == "2d"
            else ([self.periodic_axis_1d] if self.dimension == "1d" else list(range(6)))
        )

        basis_tensors = []
        for col_idx in range(n_unique):
            e_vec = np.zeros(n_unique, dtype=np.float64)
            e_vec[col_idx] = 1.0
            t_col = toec_vector_to_tensor_6x6x6(e_vec, self.symmetry.keys)
            basis_tensors.append(t_col)

        for m_label, indices, unit_pattern in modes:
            b_measured = curvatures[m_label]
            u_dyadic = np.outer(unit_pattern, unit_pattern)

            for alpha in active_alphas:
                row = np.zeros(n_unique, dtype=np.float64)
                for col_idx in range(n_unique):
                    row[col_idx] = np.sum(basis_tensors[col_idx][alpha, :, :] * u_dyadic)

                eq_rows.append(row)
                rhs_b.append(b_measured[alpha])

        A_mat = np.array(eq_rows, dtype=np.float64)
        b_vec = np.array(rhs_b, dtype=np.float64)

        v_sym = self.symmetry.basis
        a_proj = A_mat @ v_sym
        if (
            np.linalg.matrix_rank(
                a_proj, tol=1e-8 * max(1.0, np.linalg.norm(a_proj, 2))
            )
            < a_proj.shape[1]
        ):
            raise ValueError("TOEC strain design cannot resolve this symmetry class")
        y_sol, _, _, _ = np.linalg.lstsq(a_proj, b_vec, rcond=1e-8)
        toec_unique = v_sym @ y_sol

        # Construct SOEC baseline matrix from linear slopes
        soec_mat = np.zeros((6, 6), dtype=np.float64)
        for m_label, indices, _ in modes:
            if len(indices) == 1:
                col = indices[0]
                soec_mat[:, col] = slopes[m_label]
        soec_sym = 0.5 * (soec_mat + soec_mat.T)

        return toec_unique, soec_sym, fit_metrics, raw_curve_data

    def _solve_energy_strain(
        self, eq_struct: Structure, e0: float
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
        """
        Executes the cubic polynomial energy-strain non-linear solver.
        Synchronously monitors companion PK2 stress to maintain the unified 80-column diagnostic log.
        """
        modes = get_toec_energy_modes(self.dimension, self.periodic_axis_1d)
        total_evals = len(modes) * len(self.strains)
        vol_0 = eq_struct.volume

        # Print standardized banner with symmetry breakdown
        self._print_solver_banner(
            solver_name="CUBIC ENERGY-STRAIN SOLVER",
            num_modes=len(modes),
            total_evals=total_evals,
        )

        # Standardized 80-column header
        self._print_evaluation_header()

        cached_evals: Dict[str, Dict[str, Any]] = {}
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT_TOEC.json", "CHECKPOINT.json")
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt:
                validate_checkpoint_identity(ckpt, self._identity())
            if ckpt and ckpt.get("task_type") == "toec_energy":
                cached_evals = ckpt.get("engine_state", {}).get("completed_evaluations", {})

        eval_count = 0
        k3_values: Dict[str, float] = {}
        k2_values: Dict[str, float] = {}
        fit_metrics: Dict[str, Dict[str, float]] = {}
        raw_curve_data: Dict[str, Dict[str, Any]] = {}

        samples = self._strain_samples(eq_struct, modes, cached_evals)
        for mode_idx, (m_label, indices, _) in enumerate(modes):
            delta_energies: List[float] = []
            target_col = indices[0]

            for delta_idx, delta in enumerate(self.strains):
                eval_count += 1
                key_str = f"mode_{mode_idx}_pt_{delta_idx}"

                if key_str in cached_evals:
                    entry = cached_evals[key_str]
                    du = float(entry["delta_u"])
                    s_primary = float(entry.get("primary_stress", 0.0))
                    delta_energies.append(du)

                    dummy_s = np.zeros(6, dtype=np.float64)
                    dummy_s[target_col] = s_primary
                    disp_val = self._scale_mechanical_response(dummy_s, target_col)

                    self._log_deformation_step(
                        eval_idx=eval_count,
                        mode_label=f"*{m_label}",
                        strain_val=delta,
                        mech_val=disp_val,
                        delta_u=du,
                    )
                    continue

                energy, s_v = next(samples)
                du = float(energy - e0)
                delta_energies.append(du)

                s_primary = float(s_v[target_col])
                cached_evals[key_str] = {
                    "delta_u": du,
                    "primary_stress": s_primary,
                }

                ckpt_payload = {
                    "calculation_identity": self._identity(),
                    "canvas_version": "0.1.0",
                    "task_type": "toec_energy",
                    "completed_step": eval_count,
                    "total_steps": total_evals,
                    "structure": sanitize_for_json(eq_struct),
                    "engine_state": {"completed_evaluations": cached_evals},
                }
                atomic_dump_json(ckpt_payload, self.checkpoint_file)

                disp_val = self._scale_mechanical_response(s_v, target_col)
                self._log_deformation_step(
                    eval_idx=eval_count,
                    mode_label=m_label,
                    strain_val=delta,
                    mech_val=disp_val,
                    delta_u=du,
                )

            d_arr = np.array(delta_energies)
            poly = np.polyfit(self.strains, d_arr, deg=3)
            k3_val = 6.0 * poly[0]
            k2_val = 2.0 * poly[1]

            k3_values[m_label] = k3_val
            k2_values[m_label] = k2_val

            fitted_y = np.polyval(poly, self.strains)
            fit_metrics[m_label] = self._compute_metrics(d_arr, fitted_y)
            raw_curve_data[m_label] = {
                "strains": self.strains,
                "responses": d_arr,
                "fits": fitted_y,
                "unit": "eV",
            }

        samples.close()
        sys.stdout.write(f"{'=' * 80}\n\n")
        sys.stdout.flush()

        # =====================================================================
        # Exact Design Matrix Assembly (Energy Method)
        # Exact relation: K3 / V_0 = sum_{a, b, c} C_{a, b, c} * u_a * u_b * u_c
        # =====================================================================
        n_unique = self.symmetry.num_unique
        eq_rows = []
        rhs_k = []

        basis_tensors = []
        for col_idx in range(n_unique):
            e_vec = np.zeros(n_unique, dtype=np.float64)
            e_vec[col_idx] = 1.0
            t_col = toec_vector_to_tensor_6x6x6(e_vec, self.symmetry.keys)
            basis_tensors.append(t_col)

        for m_label, indices, unit_pattern in modes:
            u_triadic = np.einsum("i,j,k->ijk", unit_pattern, unit_pattern, unit_pattern)
            row = np.zeros(n_unique, dtype=np.float64)
            for col_idx in range(n_unique):
                row[col_idx] = np.sum(basis_tensors[col_idx] * u_triadic)

            eq_rows.append(row)
            rhs_k.append((k3_values[m_label] / vol_0) * EV_PER_ANGSTROM_CUBED_TO_GPA)

        A_mat = np.array(eq_rows, dtype=np.float64)
        b_vec = np.array(rhs_k, dtype=np.float64)

        v_sym = self.symmetry.basis
        a_proj = A_mat @ v_sym
        if (
            np.linalg.matrix_rank(
                a_proj, tol=1e-8 * max(1.0, np.linalg.norm(a_proj, 2))
            )
            < a_proj.shape[1]
        ):
            raise ValueError("TOEC strain design cannot resolve this symmetry class")
        y_sol, _, _, _ = np.linalg.lstsq(a_proj, b_vec, rcond=1e-8)
        toec_unique = v_sym @ y_sol

        soec_mat = np.zeros((6, 6), dtype=np.float64)
        return toec_unique, soec_mat, fit_metrics, raw_curve_data

    def run(self) -> TOECResult:
        """Executes full automated TOEC workflow, metrics tracking, and output formatting."""
        from canvas.potentials.derivatives import select_method, strain_response

        self.actual_method = select_method(self.potential, self.params)
        if self.actual_method == "autodiff" and (
            self._resources["num_workers"] > 1 or self._resources["inference_batch"] > 1
            or self._resources["parallel_backend"] == "mpi"
        ):
            raise ValueError("Autodiff has no independent strain samples")
        self._identity()
        eq_struct, e0 = self._pre_relax()

        if self.actual_method == "autodiff":
            response = strain_response(
                self.potential, eq_struct, relaxed=self.relax_atoms,
                force_tol=self.fmax, third=True,
            )
            scale = EV_PER_ANGSTROM_CUBED_TO_GPA / eq_struct.volume
            soec_mat = scale * response["stiffness"]
            toec_vec = scale * np.array([
                response["third"][key] for key in self.symmetry.keys
            ])
            fit_metrics, raw_curves = {}, {}
        elif self.method == "stress":
            toec_vec, soec_mat, fit_metrics, raw_curves = self._solve_stress_strain(eq_struct, e0)
        elif self.method == "energy":
            toec_vec, soec_mat, fit_metrics, raw_curves = self._solve_energy_strain(eq_struct, e0)
        else:
            raise ValueError(f"Unsupported TOEC solver method: '{self.method}'")

        full_tensor = toec_vector_to_tensor_6x6x6(toec_vec, self.symmetry.keys)

        # Dimensional conversions
        toec_2d_dict = None
        c111_1d = 0.0

        if self.dimension == "2d":
            toec_2d_dict = {}
            voigt_labels = {0: "1", 1: "2", 5: "6"}
            for val, (i, j, k) in zip(toec_vec, self.symmetry.keys):
                lbl = f"C{voigt_labels[i]}{voigt_labels[j]}{voigt_labels[k]}"
                toec_2d_dict[lbl] = float(val * self.c_vac_length * 0.1)
        elif self.dimension == "1d":
            c111_1d = float(toec_vec[0] * self.vacuum_area_1d * 0.01)

        result = TOECResult(
            method=self.method,
            dimension=self.dimension,
            relaxed=self.relax_atoms,
            point_group=self.symmetry.point_group,
            space_group=self.symmetry.space_group,
            keys=self.symmetry.keys,
            toec_values=toec_vec,
            toec_tensor_6x6x6=full_tensor,
            soec_matrix=soec_mat,
            c_vac_length=self.c_vac_length,
            toec_2d=toec_2d_dict,
            vacuum_area_1d=self.vacuum_area_1d,
            c111_1d=c111_1d,
            fit_metrics=fit_metrics,
            raw_curve_data=raw_curves,
        )

        prefix = self.output_prefix
        out_txt = self.params.get("output_report") or f"{prefix}_toec_report.txt"
        out_dat = f"{prefix}_toec_tensors.dat"
        out_plot = self.params.get("output_plot") or f"{prefix}_toec_fits.pdf"

        result.derivative_method = self.actual_method
        result.save_txt(out_txt)
        result.save_dat(out_dat)
        if self._auto_plot and raw_curves:
            result.plot(out_plot)

        sys.stdout.write(
            f">>> [TOECEngine] Workflow finished successfully:\n"
            f"    - Numerical Report : {out_txt}\n"
            f"    - Tensor Data      : {out_dat}\n"
            + ("    - Property Figures: see individual saved paths above\n"
               if self._auto_plot and raw_curves else "")
        )
        sys.stdout.flush()
        return result
