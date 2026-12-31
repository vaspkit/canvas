"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Master Generalized, Dimension-Adaptive (1D / 2D / 3D) Elastic Execution Engine.

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. Dimension-Adaptive Kinematic Resolution:
   - Evaluates vacuum separation distances and user parameters to resolve
     material class: 1D Nanowire/Chain, 2D Monolayer/Slab, or 3D Bulk.
   - Evaluates transverse vacuum box cross-section area A_box = |a x b| for 1D systems
     to eliminate vacuum-volume dependencies.

2. True Physical Axial Tension & Dimension Scaling:
   - Converts 3D Cauchy stresses to conjugate low-dimensional mechanical metrics:
     * 1D Axial Tension: T = sigma_axial * A_box (Units: nN or eV/Å).
     * 2D In-plane Force: F_2D = sigma_inplane * c_vac * 0.1 (Units: N/m).
     * 3D Cauchy Stress: sigma_3D (Units: GPa).
   - Solves linear stiffness parameters via both Stress-Strain (Hookean derivatives)
     and Energy-Strain (quadratic curvature) formulations.

3. Strict 80-Column Terminal Evaluation Formatter:
   - Enforces a unified, console-safe 80-character tabular layout across 1D, 2D,
     and 3D systems, simultaneously logging conjugate forces/stresses and strain energies
     without line-wrapping artifacts.

4. Checkpoint Resumption & Crash Fault-Tolerance:
   - Serializes step-by-step stress and energy evaluations to checkpoint.json,
     enabling uninterrupted recovery from premature job terminations.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.geometry import axial_periodic_direction
from canvas.core.structure import Structure
from canvas.soec.deformations import (
    apply_affine_strain,
    get_energy_strain_modes,
    stress_tensor_to_voigt,
)
from canvas.soec.result import SOECResult, _bulk_result
from canvas.soec.schema import resolve_soec_params
from canvas.soec.symmetry import CrystalSOECSymmetry
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import (
    atomic_dump_json,
    load_checkpoint,
    sanitize_for_json,
)
from canvas.potentials.base import BasePotential
from canvas.potentials.capabilities import check_applicability
from canvas.relax.optimizer import StructureOptimizer
from canvas.relax.sampling import fixed_cell_samples, sample_resources, strain_grid


class SOECEngine:
    """
    Automated execution engine for determining 1D nanowire, 2D monolayer,
    and 3D bulk continuum elastic constants.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.primitive: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        check_applicability(potential, "soec")
        self.params: Dict[str, Any] = resolve_soec_params(params)
        self._resources = sample_resources(self.params, potential, "soec")

        self.method: Literal["stress", "energy"] = str(self.params["soec_method"]).lower()
        self.relax_atoms: bool = bool(self.params["relax_atoms"])
        self.auto_relax: bool = bool(self.params["auto_relax"])
        self.fmax: float = float(self.params["force_tol"])

        self.strain_range: float = float(self.params["strain_range"])
        self.num_points: int = int(self.params["num_points"])
        if not np.isfinite(self.strain_range) or self.strain_range <= 0:
            raise ValueError("Elastic strain_range must be finite and positive")
        if self.method == "energy" and self.num_points < 4:
            raise ValueError("SOEC energy fitting requires at least two strain pairs")
        self.output_prefix: str = str(self.params.get("output_prefix", "CANVAS"))
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.checkpoint_file: Path = Path(self.params.get("checkpoint_file", "checkpoint.json"))

        # Resolve system dimensionality (1D, 2D, or 3D)
        self.is_1d, self.is_2d, self.dim_meta = self._resolve_material_dimension()

        if self.params.get("section_plane") and (self.is_1d or self.is_2d):
            raise ValueError("section_plane requires a bulk cell. Sheets use xy.")

        # Dimension string representation
        if self.is_1d:
            self.dimension: Literal["1d", "2d", "3d"] = "1d"
        elif self.is_2d:
            self.dimension = "2d"
        else:
            self.dimension = "3d"

        # Initialize group-theoretical crystallographic symmetry auditor
        self.symmetry = CrystalSOECSymmetry(
            structure=self.primitive,
            dimension=self.dimension,
            symprec=float(self.params.get("symprec", 1e-5)),
        )

        # Generate symmetric strain sampling grid
        half_pts = max(1, self.num_points // 2)
        pos_strains = np.linspace(
            self.strain_range / half_pts, self.strain_range, half_pts
        )
        self.strains: np.ndarray = np.concatenate([-pos_strains[::-1], pos_strains])

    def _identity(self):
        """Return the identity of the reference calculation and strain protocol."""
        if not hasattr(self, "_native_identity"):
            self._native_identity = calculation_identity(
                self.primitive, self.potential, self.params, type(self).__name__
            )
        return self._native_identity

    def _resolve_material_dimension(self) -> Tuple[bool, bool, Dict[str, float]]:
        """
        Detects or assigns 1D / 2D / 3D characteristics, periodic axial directions,
        vacuum buffer spans, and transverse boundary cross-sectional areas.
        """
        dim_cfg = str(self.params.get("dimension", "")).strip().lower()
        axis_cfg = str(self.params.get("periodic_axis", "z")).strip().lower()
        axis_map = {"x": 0, "y": 1, "z": 2}
        p_axis = axis_map.get(axis_cfg, 2)

        meta: Dict[str, float] = {"p_axis": float(p_axis)}

        # Explicit or detected 1D Nanowire / Nanotube
        if "1" in dim_cfg or getattr(self.primitive, "pbc_dimension", 3) == 1:
            lat = self.primitive.lattice
            p_axis = axial_periodic_direction(lat, self.primitive.pbc, p_axis)
            meta["p_axis"] = float(p_axis)
            a_box = self.primitive.volume / np.linalg.norm(lat[p_axis])
            l_0 = float(np.linalg.norm(lat[p_axis]))           # Undeformed wire length in Å
            meta["a_box"] = a_box
            meta["l_0"] = l_0
            return True, False, meta

        # 2D Monolayer detection
        lattice = self.primitive.lattice
        area = float(np.linalg.norm(np.cross(lattice[0], lattice[1])))
        if not np.isfinite(area) or area <= 0:
            raise ValueError("Invalid reference cell area")
        height = self.primitive.volume / area
        cart_z = self.primitive.cartesian_coords[:, 2]
        z_span = float(np.max(cart_z) - np.min(cart_z)) if len(cart_z) > 0 else 0.0
        if (
            "2" in dim_cfg
            or getattr(self.primitive, "pbc_dimension", 3) == 2
            or (dim_cfg == "auto" and (height - z_span) > 8.0)
        ):
            if self.primitive.pbc_dimension == 2 and self.primitive.pbc != (
                True,
                True,
                False,
            ):
                raise ValueError("2D elasticity currently requires xy periodicity")
            if not np.allclose(lattice[:2, 2], 0.0, atol=1e-10):
                raise ValueError("2D elasticity requires lattice a and b in the xy plane")
            if not np.isfinite(height) or height <= 0:
                raise ValueError("Invalid reference cell height")
            meta["c_vac_length"] = height
            return False, True, meta

        # 3D Bulk Continuum
        return False, False, meta

    def _pre_relax(self) -> Tuple[Structure, float]:
        """Equilibrates the initial unit cell before applying finite deformations."""
        if not self.auto_relax:
            e0, _, _ = self.potential.compute(self.primitive)
            return self.primitive.copy(), float(e0)

        sys.stdout.write(">>> [SOECEngine] Auditing reference structure equilibrium...\n")
        sys.stdout.flush()

        opt_params = self.params.copy()
        opt_params["relax_mode"] = "positions" if (self.is_1d or self.is_2d) else "both"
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

        sys.stdout.write(">>> [SOECEngine] Ground-state pre-relaxation completed.\n")
        sys.stdout.flush()

        e0, _, _ = self.potential.compute(eq_struct)
        return eq_struct, float(e0)

    def _strain_samples(self, reference, patterns, cached, prefix="mode"):
        """Apply infinitesimal strain, preserving sample order and masks."""
        points = strain_grid(
            self, reference, patterns, cached, apply_affine_strain, prefix=prefix
        )
        for energy, stress, cell, _ in fixed_cell_samples(self, points, elastic=True):
            yield energy, stress_tensor_to_voigt(stress), cell

    @staticmethod
    def _compute_metrics(
        y_true: np.ndarray, y_fit: np.ndarray, intercept: float = 0.0
    ) -> Dict[str, float]:
        """Calculates regression performance indices (R^2, RMSE, max residual)."""
        residuals = y_true - y_fit
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-14 else 1.0
        rmse = float(np.sqrt(np.mean(residuals**2)))
        max_res = float(np.max(np.abs(residuals)))
        return {
            "r_squared": float(r2),
            "rmse": rmse,
            "max_res": max_res,
            "intercept": float(intercept),
        }

    def _print_evaluation_header(self) -> None:
        """Renders a standardized 80-column ASCII table header to sys.stdout."""
        if self.is_1d:
            mech_title = "Tension (nN)"
        elif self.is_2d:
            mech_title = "Force (N/m)"
        else:
            mech_title = "Stress (GPa)"

        width = 80
        sep_double = "=" * width
        sep_single = "-" * width

        header = (
            f"{'Eval':^6} | {'Mode':^14} | {'Strain (%)':^12} | "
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
        """Formats and prints a single deformation evaluation row."""
        strain_pct = strain_val * 100.0
        line = (
            f"{eval_idx:6d} | {mode_label:^14} | {strain_pct:9.3f} %  | "
            f"{mech_val:14.4f}   | {delta_u:14.6f}  "
        )
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    def _print_solver_banner(self, solver_name: str, num_modes: int, total_evals: int) -> None:
        """
        Renders a standardized 80-column execution banner with crystal space group,
        point group symmetry, and explicit independent SOEC components.
        """
        w = 80
        sep = "=" * w
        sym = self.symmetry

        soec_labels = sym.independent_soec_labels
        soec_count = sym.num_independent
        soec_str = f" ({', '.join(soec_labels)})" if soec_labels else ""

        if not self.is_1d and not self.is_2d:
            spg_text = f"{sym.space_group} (No. {sym.space_group_number})"
            ptg_text = f"{sym.point_group} ({sym.crystal_system})"
            mat_class = "3D Bulk Continuum"
        elif self.is_2d:
            spg_text = f"{sym.space_group}"
            ptg_text = f"{sym.point_group}"
            mat_class = "2D Plane Stress (In-plane)"
        else:
            spg_text = "1D-Chain"
            ptg_text = "1D-Axial"
            mat_class = "1D Nanowire / Chain"

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(f"  CANVAS ELASTIC ENGINE : {solver_name}\n")
        sys.stdout.write(f"  Material Class        : {mat_class}\n")
        sys.stdout.write(f"  Canonical Modes       : {num_modes} deformation patterns ({total_evals} evaluations)\n")
        sys.stdout.write(f"  Strain Amplitude      : +/-{self.strain_range * 100.0:.2f} %\n")
        sys.stdout.write(f"  Crystal Space Group   : {spg_text}\n")
        sys.stdout.write(f"  Point Group Symmetry  : {ptg_text}\n")
        if not self.is_1d and not self.is_2d:
            sys.stdout.write(f"  Independent SOEC      : {soec_count}{soec_str}\n")
        else:
            sys.stdout.write(f"  Independent Modes     : {soec_count}\n")
        sys.stdout.write(f"{sep}\n")
        sys.stdout.flush()

    def _axial_response(self, structure, response):
        """Return axial rigidity in eV/Å and minus d ln(mean radius)/d eta."""
        axis = int(self.dim_meta["p_axis"])
        stiffness = response["stiffness"][axis, axis] / self.dim_meta["l_0"]
        transverse = [i for i in range(3) if i != axis]
        r = structure.cartesian_coords[:, transverse]
        r = r - r.mean(axis=0)
        radii = np.linalg.norm(r, axis=1)
        if radii.mean() <= 1e-4:
            return stiffness, 0.0
        dr = response["du"][:, axis].reshape(-1, 3)[:, transverse]
        dr = dr - dr.mean(axis=0)
        if np.any((radii == 0) & (np.linalg.norm(dr, axis=1) > 1e-12)):
            raise ValueError("Mean radius is not differentiable at an axial site")
        active = radii > 0
        slopes = np.sum(r[active] * dr[active], axis=1) / radii[active]
        return stiffness, -slopes.sum() / radii.sum()

    def _solve_1d_axial(
        self, eq_struct: Structure, e0: float
    ) -> Tuple[float, float, float, Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
        """Executes dedicated 1D tensile evaluations."""
        p_axis = int(self.dim_meta["p_axis"])
        voigt_axis_map = {0: 0, 1: 1, 2: 2}
        col = voigt_axis_map[p_axis]
        a_box = self.dim_meta["a_box"]
        l_0 = self.dim_meta["l_0"]

        unit_pattern = np.zeros(6, dtype=np.float64)
        unit_pattern[col] = 1.0

        w = 80
        sep = "=" * w
        axis_name = {0: "x", 1: "y", 2: "z"}[p_axis]

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(
            f"  CANVAS ELASTIC ENGINE : 1D NANOWIRE AXIAL STIFFNESS\n"
            f"  Periodic Wire Axis    : {axis_name}-axis (Length L_0 = {l_0:.4f} Å)\n"
            f"  Transverse Vacuum Area: {a_box:.4f} Å²\n"
            f"  Methodology           : {self.method.upper()}-STRAIN FORMULATION\n"
            f"  Strain Amplitude      : +/-{self.strain_range * 100.0:.2f} %\n"
            f"  Internal Relaxation   : {'Enabled (Relaxed-ion)' if self.relax_atoms else 'Disabled (Clamped)'}\n"
        )
        sys.stdout.write(f"{sep}\n")

        self._print_evaluation_header()

        trans_axes = [i for i in range(3) if i != p_axis]
        coords_0 = eq_struct.cartesian_coords
        centroid_0 = np.mean(coords_0[:, trans_axes], axis=0)
        r0 = float(np.mean(np.linalg.norm(coords_0[:, trans_axes] - centroid_0, axis=1)))

        tensions_nn: List[float] = []
        delta_energies: List[float] = []
        radial_strains: List[float] = []

        samples = self._strain_samples(eq_struct, [(col, unit_pattern)], {})
        for eval_idx, delta in enumerate(self.strains):
            energy, s_voigt, relaxed_struct = next(samples)

            stress_gpa = s_voigt[col]
            t_nn = stress_gpa * a_box * 0.01
            du_ev = energy - e0

            tensions_nn.append(t_nn)
            delta_energies.append(du_ev)

            if r0 > 1e-4:
                coords_rel = relaxed_struct.cartesian_coords
                centroid_rel = np.mean(coords_rel[:, trans_axes], axis=0)
                r_current = float(np.mean(np.linalg.norm(coords_rel[:, trans_axes] - centroid_rel, axis=1)))
                eps_r = (r_current - r0) / r0
                radial_strains.append(eps_r)
            else:
                radial_strains.append(0.0)

            self._log_deformation_step(
                eval_idx=eval_idx + 1,
                mode_label=f"1D-{axis_name}",
                strain_val=delta,
                mech_val=t_nn,
                delta_u=du_ev,
            )

        samples.close()
        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        t_arr = np.array(tensions_nn, dtype=np.float64)
        du_arr = np.array(delta_energies, dtype=np.float64)

        if self.method == "stress":
            slope, intercept = np.polyfit(self.strains, t_arr, deg=1)
            c_1d_nn = float(slope)
            fitted = slope * self.strains + intercept
            fit_metrics = {"C_1D_Axial": self._compute_metrics(t_arr, fitted, intercept=intercept)}
            raw_curves = {"C_1D_Axial": {
                "strains": self.strains,
                "responses": t_arr,
                "fits": fitted,
                "unit": "nN",
            }}
        else:
            poly = np.polyfit(self.strains, du_arr, deg=2)
            c_1d_ev = float(2.0 * poly[0] / l_0)
            c_1d_nn = c_1d_ev * 1.602176634
            fitted = np.polyval(poly, self.strains)
            fit_metrics = {"C_1D_Energy": self._compute_metrics(du_arr, fitted, intercept=poly[2])}
            raw_curves = {"C_1D_Energy": {
                "strains": self.strains,
                "responses": du_arr,
                "fits": fitted,
                "unit": "eV",
            }}

        c_1d_ev_ang = c_1d_nn / 1.602176634

        if r0 > 1e-4:
            poiss_slope, _ = np.polyfit(self.strains, np.array(radial_strains), deg=1)
            nu_1d = float(-poiss_slope)
        else:
            nu_1d = 0.0

        return c_1d_nn, c_1d_ev_ang, nu_1d, fit_metrics, raw_curves

    def _solve_stress_strain(
        self, eq_struct: Structure, e0: float
    ) -> Tuple[np.ndarray, Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
        """Solves 2D and 3D stiffness matrices via the linear stress-strain formulation."""
        c_matrix = np.zeros((6, 6), dtype=np.float64)
        fit_metrics: Dict[str, Dict[str, float]] = {}
        raw_curve_data: Dict[str, Dict[str, Any]] = {}

        voigt_names = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6"}
        mode_labels = {
            0: "Mode 1 (xx)",
            1: "Mode 2 (yy)",
            2: "Mode 3 (zz)",
            3: "Mode 4 (yz)",
            4: "Mode 5 (xz)",
            5: "Mode 6 (xy)",
        }
        active_cols = [0, 1, 5] if self.is_2d else list(range(6))
        total_evals = len(active_cols) * len(self.strains)

        # Print standardized banner with symmetry breakdown
        self._print_solver_banner(
            solver_name="STRESS-STRAIN FORMULATION",
            num_modes=len(active_cols),
            total_evals=total_evals,
        )

        # Standardized 80-column header
        self._print_evaluation_header()

        cached_evals: Dict[str, Dict[str, Any]] = {}
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt:
                validate_checkpoint_identity(ckpt, self._identity())
            if ckpt and ckpt.get("task_type") == "soec_stress":
                st_state = ckpt.get("engine_state", {})
                cached_evals = st_state.get("completed_evaluations", {})

        cached_stresses: Dict[int, np.ndarray] = {}
        eval_count = 0

        patterns = ((col, np.eye(6)[col]) for col in active_cols)
        samples = self._strain_samples(eq_struct, patterns, cached_evals, "col")
        for col in active_cols:
            col_lbl = mode_labels.get(col, f"Col {col}")

            stress_responses: List[np.ndarray] = []
            for delta_idx, delta in enumerate(self.strains):
                eval_count += 1
                key_str = f"col_{col}_pt_{delta_idx}"

                if key_str in cached_evals:
                    entry = cached_evals[key_str]
                    s_voigt = np.array(entry["stress"], dtype=np.float64)
                    du_ev = float(entry.get("delta_u", 0.0))
                    stress_responses.append(s_voigt)

                    disp_val = s_voigt[col] * self.dim_meta["c_vac_length"] * 0.1 if self.is_2d else s_voigt[col]
                    self._log_deformation_step(
                        eval_idx=eval_count,
                        mode_label=col_lbl,
                        strain_val=delta,
                        mech_val=disp_val,
                        delta_u=du_ev,
                    )
                    continue

                energy, s_voigt, _ = next(samples)
                du_ev = float(energy - e0)
                stress_responses.append(s_voigt)
                cached_evals[key_str] = {
                    "stress": s_voigt.tolist(),
                    "delta_u": du_ev,
                }

                is_all_finished = eval_count == total_evals
                ckpt_payload = {
                    "calculation_identity": self._identity(),
                    "canvas_version": "0.1.0",
                    "task_type": "soec_stress",
                    "status": "completed" if is_all_finished else "running",
                    "completed_step": eval_count,
                    "total_steps": total_evals,
                    "structure": sanitize_for_json(eq_struct),
                    "engine_state": {"completed_evaluations": cached_evals},
                }
                atomic_dump_json(ckpt_payload, self.checkpoint_file)

                disp_val = s_voigt[col] * self.dim_meta["c_vac_length"] * 0.1 if self.is_2d else s_voigt[col]
                self._log_deformation_step(
                    eval_idx=eval_count,
                    mode_label=col_lbl,
                    strain_val=delta,
                    mech_val=disp_val,
                    delta_u=du_ev,
                )

            cached_stresses[col] = np.array(stress_responses)
            for row in range(6):
                slope, _ = np.polyfit(self.strains, cached_stresses[col][:, row], deg=1)
                c_matrix[row, col] = slope

        samples.close()
        sys.stdout.write(f"{'=' * 80}\n\n")
        sys.stdout.flush()

        for i_idx, i in enumerate(active_cols):
            for j in active_cols[i_idx:]:
                stress_pts = cached_stresses[j][:, i]
                slope, intercept = np.polyfit(self.strains, stress_pts, deg=1)
                fitted_pts = slope * self.strains + intercept

                if (i == j) or (np.max(np.abs(stress_pts)) > 1e-3):
                    key_name = f"C{voigt_names[i]}{voigt_names[j]}"
                    fit_metrics[key_name] = self._compute_metrics(
                        stress_pts, fitted_pts, intercept=intercept
                    )
                    raw_curve_data[key_name] = {
                        "strains": self.strains,
                        "responses": stress_pts,
                        "fits": fitted_pts,
                        "unit": "GPa",
                    }

        return c_matrix, fit_metrics, raw_curve_data

    def _solve_energy_strain(
        self, eq_struct: Structure, e0: float
    ) -> Tuple[np.ndarray, Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
        """
        Solves 2D and 3D stiffness matrices via quadratic strain-energy fitting.
        Synchronously monitors conjugate stress to provide unified 80-column diagnostic logging.
        """
        c_matrix = np.zeros((6, 6), dtype=np.float64)
        fit_metrics: Dict[str, Dict[str, float]] = {}
        raw_curve_data: Dict[str, Dict[str, Any]] = {}
        vol_0 = eq_struct.volume
        modes = get_energy_strain_modes()

        if self.is_2d:
            inplane_set = {0, 1, 5}
            modes = [m for m in modes if set(m[1]).issubset(inplane_set)]

        total_evals = len(modes) * len(self.strains)

        # Print standardized banner with symmetry breakdown
        self._print_solver_banner(
            solver_name="ENERGY-STRAIN FORMULATION",
            num_modes=len(modes),
            total_evals=total_evals,
        )

        # Standardized 80-column header
        self._print_evaluation_header()

        cached_evals: Dict[str, Dict[str, Any]] = {}
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt:
                validate_checkpoint_identity(ckpt, self._identity())
            if ckpt and ckpt.get("task_type") == "soec_energy":
                st_state = ckpt.get("engine_state", {})
                cached_evals = st_state.get("completed_evaluations", {})

        curvatures: Dict[Tuple[int, ...], float] = {}
        eval_count = 0

        patterns = ((i, mode[2]) for i, mode in enumerate(modes))
        samples = self._strain_samples(eq_struct, patterns, cached_evals)
        for mode_idx, (mode_name, indices, _) in enumerate(modes):
            # Pattern types repeat; index-qualified keys preserve every curve.
            mode_label = f"{mode_name}_{''.join(str(i + 1) for i in indices)}"
            delta_energies: List[float] = []
            target_col = indices[0]

            for delta_idx, delta in enumerate(self.strains):
                eval_count += 1
                key_str = f"mode_{mode_idx}_pt_{delta_idx}"

                if key_str in cached_evals:
                    entry = cached_evals[key_str]
                    du_val = float(entry["delta_u"])
                    stress_val = float(entry.get("primary_stress", 0.0))
                    delta_energies.append(du_val)

                    disp_val = stress_val * self.dim_meta["c_vac_length"] * 0.1 if self.is_2d else stress_val
                    self._log_deformation_step(
                        eval_idx=eval_count,
                        mode_label=mode_label,
                        strain_val=delta,
                        mech_val=disp_val,
                        delta_u=du_val,
                    )
                    continue

                energy, s_voigt, _ = next(samples)
                du_val = float(energy - e0)
                delta_energies.append(du_val)

                stress_val = float(s_voigt[target_col])
                cached_evals[key_str] = {
                    "delta_u": du_val,
                    "primary_stress": stress_val,
                }

                is_all_finished = eval_count == total_evals
                ckpt_payload = {
                    "calculation_identity": self._identity(),
                    "canvas_version": "0.1.0",
                    "task_type": "soec_energy",
                    "status": "completed" if is_all_finished else "running",
                    "completed_step": eval_count,
                    "total_steps": total_evals,
                    "structure": sanitize_for_json(eq_struct),
                    "engine_state": {"completed_evaluations": cached_evals},
                }
                atomic_dump_json(ckpt_payload, self.checkpoint_file)

                disp_val = stress_val * self.dim_meta["c_vac_length"] * 0.1 if self.is_2d else stress_val
                self._log_deformation_step(
                    eval_idx=eval_count,
                    mode_label=mode_label,
                    strain_val=delta,
                    mech_val=disp_val,
                    delta_u=du_val,
                )

            d_energy_arr = np.array(delta_energies, dtype=np.float64)
            poly = np.polyfit(self.strains, d_energy_arr, deg=2)
            curv_a = poly[0]
            fitted_energies = np.polyval(poly, self.strains)

            c_val_gpa = (2.0 * curv_a / vol_0) * EV_PER_ANGSTROM_CUBED_TO_GPA
            curvatures[indices] = c_val_gpa

            fit_metrics[mode_label] = self._compute_metrics(
                d_energy_arr, fitted_energies, intercept=poly[2]
            )
            raw_curve_data[mode_label] = {
                "strains": self.strains,
                "responses": d_energy_arr,
                "fits": fitted_energies,
                "unit": "eV",
            }

        samples.close()
        sys.stdout.write(f"{'=' * 80}\n\n")
        sys.stdout.flush()

        active_indices = [0, 1, 5] if self.is_2d else list(range(6))
        for i in active_indices:
            c_matrix[i, i] = curvatures.get((i,), 0.0)

        for idx_a, i in enumerate(active_indices):
            for j in active_indices[idx_a + 1 :]:
                key = (min(i, j), max(i, j))
                if key in curvatures:
                    c_ij = 0.5 * (curvatures[key] - c_matrix[i, i] - c_matrix[j, j])
                    c_matrix[i, j] = c_ij
                    c_matrix[j, i] = c_ij

        return c_matrix, fit_metrics, raw_curve_data

    def run(self) -> SOECResult:
        """Executes full automated workflow across 1D, 2D, or 3D regimes."""
        temperature = float(self.params.get("temperature_k") or 0.0)
        temperatures = self.params.get("thermal_temperatures")
        from canvas.potentials.derivatives import select_method, strain_response

        unsupported = ""
        if temperature > 0.0 or temperatures:
            unsupported = "Thermal SOEC requires statistical sampling"
        self.actual_method = select_method(
            self.potential, self.params, unsupported=unsupported
        )
        if temperature > 0.0 or temperatures:
            from canvas.soec.thermal import ThermalSOECEngine, run_series

            if self.is_1d or self.is_2d:
                raise ValueError("Thermal SOEC requires a 3D periodic crystal")
            if temperatures:
                return run_series(self.primitive, self.potential, self.params)
            return ThermalSOECEngine(
                self.primitive, self.potential, temperature_k=temperature, params=self.params,
            ).run()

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
                force_tol=self.fmax, stress=self.method == "stress",
            )

        # 1D Nanowire / Nanotube
        if self.is_1d:
            if self.actual_method == "autodiff":
                c_1d_ev, nu_1d = self._axial_response(eq_struct, response)
                c_1d_nn = c_1d_ev * 1.602176634
                fit_metrics, raw_curves = {}, {}
            else:
                c_1d_nn, c_1d_ev, nu_1d, fit_metrics, raw_curves = self._solve_1d_axial(
                    eq_struct, e0
                )

            result = SOECResult(
                method=self.method,
                relaxed=self.relax_atoms,
                stiffness_matrix=np.zeros((6, 6), dtype=np.float64),
                compliance_matrix=np.full((6, 6), np.nan),
                eigenvalues=np.array([c_1d_nn], dtype=np.float64),
                is_stable=bool(c_1d_nn > 1e-6),
                is_1d=True,
                periodic_axis_1d=int(self.dim_meta["p_axis"]),
                cross_section_area=self.dim_meta["a_box"],
                initial_length_1d=self.dim_meta["l_0"],
                stiffness_1d_nn=c_1d_nn,
                stiffness_1d_ev_ang=c_1d_ev,
                poisson_1d=nu_1d,
                fit_metrics=fit_metrics,
                raw_curve_data=raw_curves,
            )

        # 2D Monolayer or 3D Bulk
        else:
            if self.actual_method == "autodiff":
                raw_c = response["stiffness"] * (
                    EV_PER_ANGSTROM_CUBED_TO_GPA / eq_struct.volume
                )
                if self.is_2d:
                    keep = np.array([True, True, False, False, False, True])
                    raw_c[~keep, :] = raw_c[:, ~keep] = 0.0
                fit_metrics, raw_curves = {}, {}
            elif self.method == "stress":
                raw_c, fit_metrics, raw_curves = self._solve_stress_strain(eq_struct, e0)
            elif self.method == "energy":
                raw_c, fit_metrics, raw_curves = self._solve_energy_strain(eq_struct, e0)
            else:
                raise ValueError(f"Unsupported soec evaluation method: '{self.method}'")

            c_sym = 0.5 * (raw_c + raw_c.T)

            if not self.is_2d:
                result = _bulk_result(
                    c_sym, eq_struct, self.method, self.relax_atoms,
                    fit_metrics, raw_curves,
                )
            else:
                idx_2d = [0, 1, 5]
                c_vac = self.dim_meta["c_vac_length"]
                scale_2d = c_vac * 0.1
                c_2d = c_sym[np.ix_(idx_2d, idx_2d)] * scale_2d

                if not np.isfinite(c_2d).all():
                    raise ValueError("Non-finite in-plane stiffness")
                eigenvalues = np.linalg.eigvalsh(c_2d)
                tolerance = 3 * np.finfo(float).eps * np.max(np.abs(eigenvalues))
                is_stable_2d = bool(eigenvalues[0] > tolerance)
                if is_stable_2d:
                    s_2d = np.linalg.inv(c_2d)
                    ex_2d = float(1.0 / s_2d[0, 0])
                    ey_2d = float(1.0 / s_2d[1, 1])
                    nu_xy = float(-s_2d[0, 1] / s_2d[0, 0])
                    nu_yx = float(-s_2d[0, 1] / s_2d[1, 1])
                    g_xy = float(1.0 / s_2d[2, 2])
                else:
                    s_2d = np.full_like(c_2d, np.nan)
                    ex_2d, ey_2d, nu_xy, nu_yx, g_xy = (np.nan,) * 5

                result = SOECResult(
                    method=self.method,
                    relaxed=self.relax_atoms,
                    stiffness_matrix=c_sym,
                    compliance_matrix=np.full_like(c_sym, np.nan),
                    eigenvalues=eigenvalues,
                    is_stable=is_stable_2d,
                    is_2d=True,
                    c_vac_length=c_vac,
                    stiffness_2d=c_2d,
                    compliance_2d=s_2d,
                    youngs_2d=(ex_2d, ey_2d),
                    poisson_2d=(nu_xy, nu_yx),
                    shear_2d=g_xy,
                    fit_metrics=fit_metrics,
                    raw_curve_data=raw_curves,
                )

        result.derivative_method = self.actual_method
        result.input_crystal_system = getattr(self.symmetry, "crystal_system", None)
        # Standardized serialization
        prefix = self.output_prefix
        output_txt = self.params.get("output_report") or f"{prefix}_soec_report.txt"
        output_dat = f"{prefix}_soec_tensors.dat"
        output_plot = self.params.get("output_plot") or f"{prefix}_soec_fits.pdf"

        analysis = result._prepare_directional(eq_struct, self.params)
        result._export(
            analysis, self.params, prefix, output_txt, output_dat, output_plot
        )

        sys.stdout.write(
            f">>> [SOECEngine] Workflow completed successfully:\n"
            f"    - Numerical Report : {output_txt}\n"
            f"    - Raw Tensor Data  : {output_dat}\n"
        )
        sys.stdout.flush()
        return result
