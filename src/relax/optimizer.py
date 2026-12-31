"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.relax.optimizer
Author: CANVAS Core Development Team

Theoretical Foundations & Computational Mechanics:
===================================================
1. Dimensionally Balanced Parameterization:
   To prevent quasi-Newton line-search overshoots where fractional coordinates
   take unphysically large steps (causing interatomic core overlap and MLIP negative
   energy extrapolation catastrophes), both cell and atomic degrees of freedom are
   consistently scaled to real-space Cartesian units (Angstroms):
       x_cell  = Logarithmic Frechet strain scaled by L_scale = V_0^(1/3)
       x_atoms = S * L_scale for joint relaxation. Fixed-cell L-BFGS
       uses each row length to scale its fractional component. The resulting
       gradient projects Cartesian forces onto the corresponding unit vectors.

2. Feasible Geometry and Backtracking:
   Trial cells are checked for degeneracy, pair overlap, and periodic self-image
   overlap using the actual PBC axes. Invalid trials shorten the proposed step;
   they never supply an artificial zero gradient. No initial-volume ratio wall
   restricts physically admissible cell contraction or expansion.
"""

from __future__ import annotations

from pathlib import Path
import sys
import itertools
from collections import OrderedDict
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.progress import report_progress
from canvas.core.structure import Structure
from canvas.exceptions import ConvergenceReached
from canvas.io.logger import OutputManager
from canvas.potentials.base import BasePotential
from canvas.relax.gradients import (
    SymmetryProjector,
    mandel_voigt_to_symmetric_tensor,
    _normalize_stress_tensor,
    _pack_frechet_strain,
    get_analytical_gradients,
    low_dimensional_cell_residual,
    pack_frechet_strain,
    resolve_target_stress_au,
    unpack_frechet_strain,
)
from canvas.relax.precon import ExpPrecon, compute_mic_displacement_matrix
from canvas.relax.result import RelaxResult
from canvas.relax.schema import resolve_relax_params
from canvas.relax.solvers import FireSolver, QuickMinSolver, InvalidGeometry, guarded_lbfgs
from canvas.settings import DEFAULT_RELAXED_STRUCTURE


class _StageStalled(Exception):
    """Internal control flow for bounded hybrid recovery."""


class StructureOptimizer:
    """
    Unified structural optimizer supporting quasi-Newton (guarded L-BFGS), CG, gradient descent (SD),
    and damped dynamical relaxation schemes (FIRE 2.0, QuickMin) with Frechet logarithmic
    strain filtering, steric clash protection, and space-group symmetry preservation.
    """

    def __init__(
        self,
        init_struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_relax_params(merged_params)

        self.struct: Structure = init_struct.copy()
        self.init_struct: Structure = init_struct.copy()
        self.potential: BasePotential = potential
        self._journal = None
        self._risk = None
        if "risk_action" in self.params:
            from canvas.validation.monitor import RiskMonitor

            self._risk = RiskMonitor(potential, self.params, "relax")

        self.mode: str = str(self.params["relax_mode"]).lower()
        self.relax_cell: bool = bool(self.params["relax_cell"])
        self.relax_atoms: bool = bool(self.params["relax_atoms"])
        self.relax_axes: str = str(self.params.get("relax_axes", "xyz")).strip().lower()
        self.fix_volume: bool = bool(self.params.get("fix_volume", False))
        self.cell_filter: str = str(self.params.get("cell_filter", "frechet")).strip().lower()
        self.cell_dof_count: int = (6 if self.cell_filter == "frechet" else 9) if self.relax_cell else 0

        # Characteristic real-space scaling factor L_scale = V_0^(1/3) in Angstroms
        self.lat_scale: float = float(np.cbrt(self.init_struct.volume))
        self._ionic_history = None

        # Space-group symmetry preservation setup
        self.preserve_symmetry: bool = bool(self.params.get("preserve_symmetry", False))
        self.symmetry_tol: float = float(self.params.get("symmetry_tol", 1e-3))
        self.sym_projector: Optional[SymmetryProjector] = None
        if self.preserve_symmetry and self.struct.num_atoms >= 1:
            self.sym_projector = SymmetryProjector(self.init_struct, symmetry_tol=self.symmetry_tol)

        # 3x3 boolean directional relaxation mask
        self.lat_mask: np.ndarray = np.zeros((3, 3), dtype=bool)
        axis_map = {"x": 0, "y": 1, "z": 2}
        active_dims = [axis_map[ax] for ax in self.relax_axes if ax in axis_map]
        for i in active_dims:
            for j in active_dims:
                self.lat_mask[i, j] = True
        self.lat_mask_flat: np.ndarray = self.lat_mask.flatten()
        self.active_dims: List[int] = active_dims

        self.direct_lattice_projector: Optional[np.ndarray] = None
        if (self.relax_cell and self.cell_filter == "direct" and not self.fix_volume
                and self.sym_projector is not None and self.sym_projector.num_operations > 1):
            self.direct_lattice_projector = self.sym_projector.direct_lattice_projector(
                self.init_struct.lattice, self.lat_mask,
            )

        # Convergence criteria & stress parameters
        self.fmax: float = float(self.params["force_tol"])
        self.stress_tol: float = float(self.params["stress_tol"])
        self.cell_tol = self.stress_tol
        self.cell_residual_unit = "GPa"
        self.low_dimensional_residual = None
        for dim, key, unit in (
            (2, "in_plane_stress_tol", "N/m"), (1, "axial_force_tol", "nN")
        ):
            threshold = self.params[key]
            if threshold is None:
                continue
            pbc = self.struct.pbc
            if sum(pbc) != dim or not active_dims or any(not pbc[i] for i in active_dims):
                raise ValueError(
                    f"{key} requires {dim} periodic axes and relaxation along "
                    "periodic axes only."
                )
            self.cell_tol = threshold
            self.cell_residual_unit = unit
            self.low_dimensional_residual = dim
        self.target_p: float = float(self.params["target_pressure"])
        self.external_stress: Optional[List[float]] = self.params.get("external_stress")
        resolve_target_stress_au(self.target_p, self.external_stress)
        if self.relax_cell and self.cell_filter == "frechet":
            cross = np.zeros((3, 3), bool)
            cross[
                np.ix_(active_dims, [i for i in range(3) if i not in active_dims])
            ] = True
            cross |= cross.T
            if np.any(np.abs(self.init_struct.lattice[cross]) > 1e-12):
                raise ValueError(
                    "Partially constrained Frechet cells require aligned periodic blocks; use cell_filter='direct' for this orientation"
                )


        self.nprint: int = int(self.params["print_interval"])
        self.ntraj: int = int(self.params["traj_interval"])

        self.max_step: float = float(self.params.get("max_step", 0.20))
        self.gtol: float = float(self.params["grad_tol"])
        self.lbfgs_factor: float = float(
            self.params.get("lbfgs_factor", self.params.get("factr", 10.0))
        )
        self.factr: float = self.lbfgs_factor
        self.maxiter: int = int(self.params["relax_steps"])

        self.opt_type: str = str(self.params.get("optimizer_type", "lbfgs")).lower()
        self.sd_steps: int = int(self.params.get("sd_steps", 0))

        raw_output = self.params.get("output_structure")
        if raw_output is not None:
            if raw_output is False or str(raw_output).strip().lower() in ("none", "false", "off", "no", ""):
                self.output_structure = None
            else:
                self.output_structure = str(raw_output)
        elif self.nprint > 0:
            self.output_structure = DEFAULT_RELAXED_STRUCTURE
        else:
            self.output_structure = None

        self.free_idx: np.ndarray = np.where(self.struct.selective_mask.flatten())[0]
        self._axis_scale = None
        if (
            self.relax_atoms
            and not self.relax_cell
            and self.opt_type == "lbfgs"
            and self.params["relax_method"] == "single"
            and self.sd_steps == 0
            and getattr(self.potential, "relax_sequence", None) is None
        ):
            lengths = np.linalg.norm(self.init_struct.lattice, axis=1)
            self._axis_scale = lengths[self.free_idx % 3] / self.lat_scale
        self.step: int = 0
        self.curr_f: float = 1e9
        self.curr_f_rms: float = 1e9
        self.curr_p_gpa: float = 0.0
        self.curr_smax: float = 0.0
        self.curr_stress_gpa: float = 0.0

        self.prev_energy: Optional[float] = None
        self.prev_cartesian: np.ndarray = self.struct.cartesian_coords.copy()
        self.step_de: float = 0.0
        self.step_dr_max: float = 0.0

        self.history_steps: List[int] = []
        self.history_energies: List[float] = []
        self.history_enthalpies: List[float] = []
        self.history_fmax: List[float] = []
        self.history_pressures: List[float] = []
        self.history_volumes: List[float] = []

        raw_traj = self.params.get("output_trajectory", self.params.get("output_traj"))
        if raw_traj is None or str(raw_traj).strip().lower() in ("none", "false", "off", "no", ""):
            self.params["output_trajectory"] = None
            self.params["output_traj"] = None
            self.params["traj_interval"] = 0
            self.ntraj = 0
        else:
            self.params["output_trajectory"] = str(raw_traj)
            self.params["output_traj"] = str(raw_traj)

        self.output_manager: Optional[OutputManager] = None
        self.potential_calls = 0
        self._evaluation_cache = OrderedDict()
        self.stages: List[Dict[str, Any]] = []
        self.termination_reason = "initial structure satisfies tolerances"
        self.result: Optional[RelaxResult] = None
        self.precon_obj: Optional[ExpPrecon] = None

    def _evaluate_potential(
        self, target_struct: Structure
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        # Fixed-potential relaxation: exact geometry keys, never rounded coordinates.
        # Include calculator identity so replacing the potential invalidates reuse.
        compute = self.potential.compute
        implementation = getattr(compute, "__func__", compute)
        key = (id(self.potential), id(implementation), id(self.sym_projector),
               tuple(target_struct.elements), tuple(target_struct.pbc),
               np.asarray(target_struct.lattice, dtype=np.float64).tobytes(),
               np.asarray(target_struct.frac_coords, dtype=np.float64).tobytes())
        if key in self._evaluation_cache:
            self._evaluation_cache.move_to_end(key)
            energy, forces, stress = self._evaluation_cache[key]
            return energy, forces.copy(), None if stress is None else stress.copy()
        if self._journal is not None:
            energy, raw_forces, raw_stress = self._journal.evaluate(self, target_struct)
        else:
            if self._risk is not None:
                self._risk.observe(
                    target_struct, self.step, evaluation=self.potential_calls
                )
            energy, raw_forces, raw_stress = compute(target_struct)
        self.potential_calls += 1
        if not np.isfinite(energy):
            raise ValueError("Potential returned non-finite energy")
        if self.relax_atoms and raw_forces is None:
            raise ValueError("Atomic relaxation requires forces")
        if raw_forces is not None and (np.shape(raw_forces) != (target_struct.num_atoms, 3) or not np.all(np.isfinite(raw_forces))):
            raise ValueError("Potential returned invalid forces")
        if self.relax_cell and raw_stress is None:
            raise ValueError("Cell relaxation requires stress")
        if self.low_dimensional_residual is not None and np.size(raw_stress) not in (6, 9):
            raise ValueError("Low-dimensional cell relaxation requires a valid stress tensor.")
        if raw_stress is not None and not np.all(np.isfinite(raw_stress)):
            raise ValueError("Potential returned non-finite stress")
        forces = (
            np.asarray(raw_forces, dtype=np.float64)
            if raw_forces is not None
            else np.zeros_like(target_struct.cartesian_coords, dtype=np.float64)
        )
        stress = _normalize_stress_tensor(raw_stress) if raw_stress is not None else None

        if self.sym_projector is not None:
            forces = self.sym_projector.symmetrize_forces(forces)
            if stress is not None:
                stress = self.sym_projector.symmetrize_stress(stress)

        self._evaluation_cache[key] = (float(energy), forces.copy(),
                                       None if stress is None else stress.copy())
        if len(self._evaluation_cache) > 4:
            self._evaluation_cache.popitem(last=False)
        return float(energy), forces, stress

    def _compute_enthalpy(self, energy: float, struct: Structure) -> float:
        if self.fix_volume:
            return float(energy)
        if self.external_stress is not None:
            sigma_target_au = resolve_target_stress_au(self.target_p, self.external_stress)
            p_eff_au = -float(np.trace(sigma_target_au)) / 3.0
            return float(energy + p_eff_au * struct.volume)
        p_ext_au = self.target_p / EV_PER_ANGSTROM_CUBED_TO_GPA
        return float(energy + p_ext_au * struct.volume)

    def _convergence_reason(self) -> str:
        """Describe only the criteria active in the current relaxation."""
        if not self.relax_cell:
            return "atomic force tolerances satisfied"
        if not self.relax_atoms or not len(self.free_idx):
            return "cell tolerances satisfied"
        return "force and stress tolerances satisfied"

    def _format_header_banner(self, dof_desc: str) -> str:
        w = 80
        sep_double = "=" * w
        col_widths = [5, 14, 9, 9, 9, 7, 9]
        col_names = ["Step", "Enthalpy(eV)", "dE (eV)", "Fmax(e/A)", "Frms(e/A)", "P (GPa)", "Vol(A^3)"]
        header_title = " | ".join(f"{name:^{w_col}}" for name, w_col in zip(col_names, col_widths))
        divider = "-+-".join("-" * w_col for w_col in col_widths)

        criteria = []
        if self.relax_atoms and len(self.free_idx):
            criteria.append(f"force_tol={self.fmax:.2e} eV/A")
        if self.relax_cell:
            criteria.append(f"target_p={self.target_p:.2f} GPa")
            criteria.append(f"cell_tol={self.cell_tol:.2e} {self.cell_residual_unit}")

        lines = [
            sep_double,
            f"  GEOMETRY OPTIMIZATION : {dof_desc}",
            "  Criteria: " + (" | ".join(criteria) or "no free degrees of freedom"),
            sep_double,
            header_title,
            divider,
            "",
        ]
        return "\n".join(lines)

    def _format_table_row(
        self,
        step: int,
        enthalpy: float,
        de: Optional[float],
        fmax: float,
        f_rms: float,
        p_gpa: float,
        volume: float,
    ) -> str:
        de_str = f"{de:+9.2e}" if de is not None else f"{'--':^9}"
        return (
            f"{step:5d} | "
            f"{enthalpy:14.5f} | "
            f"{de_str} | "
            f"{fmax:9.3e} | "
            f"{f_rms:9.3e} | "
            f"{p_gpa:7.2f} | "
            f"{volume:9.2f}\n"
        )

    @property
    def _axis_factor(self) -> Union[float, np.ndarray]:
        """Scale free fractional components in the fixed-cell L-BFGS metric."""
        # Tensile reuses secant pairs across different cells in one common
        # coordinate system. A varying metric would invalidate that history.
        if self._axis_scale is None or self._ionic_history is not None:
            return 1.0
        return self._axis_scale

    def _pack(self, target_struct: Structure) -> np.ndarray:
        """
        Packs degrees of freedom into real-space Angstrom scale:
        x_atoms = fractional_coords * lat_scale * axis_factor (units of Angstroms).
        """
        components = []
        if self.relax_cell:
            if self.cell_filter == "frechet":
                # An older journal may include an extra trial one ulp from
                # the reference. Replay the same map, never skip that trial.
                if getattr(self.potential, "_legacy_frechet_origin", False):
                    strain = _pack_frechet_strain(
                        target_struct.lattice, self.init_struct.lattice,
                        legacy_origin=True,
                    )
                else:
                    strain = pack_frechet_strain(
                        target_struct.lattice, self.init_struct.lattice
                    )
                components.append(strain)
            else:
                components.append(target_struct.lattice.flatten() / self.lat_scale)
        if self.relax_atoms:
            # Scaled to Angstrom units
            fractions = target_struct.frac_coords.ravel()[self.free_idx]
            # Apply the diagonal metric after the shared coordinate map.
            scaled_pos = fractions * self.lat_scale * self._axis_factor
            components.append(scaled_pos)
        return np.concatenate(components)

    def _unpack_to_target(
        self, target_struct: Structure, params_array: np.ndarray
    ) -> None:
        """
        Unpacks coordinates back from Angstrom scale into unit cell fractional coordinates.
        """
        unp_idx = 0
        if self.relax_cell:
            if self.cell_filter == "frechet":
                new_lat = unpack_frechet_strain(
                    params_array[:6], self.init_struct.lattice, lat_mask=self.lat_mask
                )
                unp_idx = 6
            else:
                raw_lat = params_array[:9] * self.lat_scale
                reference = self.init_struct.lattice.ravel()
                if self.direct_lattice_projector is not None:
                    raw_lat = reference + self.direct_lattice_projector @ (raw_lat - reference)
                new_lat = np.where(self.lat_mask, raw_lat.reshape(3, 3), self.init_struct.lattice)
                unp_idx = 9

            if self.fix_volume and len(self.active_dims) > 0:
                v_init = float(self.init_struct.volume)
                v_curr = abs(float(np.linalg.det(new_lat)))
                if v_curr > 1e-8:
                    scale_power = 1.0 / len(self.active_dims)
                    vol_scale = (v_init / v_curr) ** scale_power
                    for d in self.active_dims:
                        new_lat[d, :] *= vol_scale

            target_struct.lattice = new_lat

        if self.relax_atoms:
            # Invert the same scale used to pack the free coordinates.
            pos = target_struct.frac_coords.flatten()
            # Preserve the exact initial image, including negative coordinates
            # passed from a joint cell solve. Keep ordered VASP replay unchanged.
            if (
                not self.relax_cell
                and self.sym_projector is None
                and getattr(self.potential, "relax_sequence", None) is None
                and np.array_equal(params_array, self._pack(self.init_struct))
            ):
                target_struct.frac_coords = self.init_struct.frac_coords.copy()
                return
            free_pos = params_array[unp_idx:] / self._axis_factor
            pos[self.free_idx] = free_pos / self.lat_scale
            coords = pos.reshape(-1, 3)
            pbc = np.asarray(target_struct.pbc, dtype=bool)
            coords[:, pbc] %= 1.0
            target_struct.frac_coords = coords
            if self.sym_projector is not None:
                self.sym_projector.symmetrize_structure(target_struct)

    def _get_lattice_parameters(self) -> Tuple[np.ndarray, np.ndarray]:
        lat = self.struct.lattice
        a = float(np.linalg.norm(lat[0]))
        b = float(np.linalg.norm(lat[1]))
        c = float(np.linalg.norm(lat[2]))

        cos_alpha = np.clip(np.dot(lat[1], lat[2]) / max(b * c, 1e-8), -1.0, 1.0)
        cos_beta = np.clip(np.dot(lat[0], lat[2]) / max(a * c, 1e-8), -1.0, 1.0)
        cos_gamma = np.clip(np.dot(lat[0], lat[1]) / max(a * b, 1e-8), -1.0, 1.0)

        alpha = float(np.degrees(np.arccos(cos_alpha)))
        beta = float(np.degrees(np.arccos(cos_beta)))
        gamma = float(np.degrees(np.arccos(cos_gamma)))

        return (
            np.array([a, b, c], dtype=np.float64),
            np.array([alpha, beta, gamma], dtype=np.float64),
        )

    def _is_converged(
        self, forces: Optional[np.ndarray], stress: Optional[np.ndarray]
    ) -> bool:
        atoms_ok = True
        if self.relax_atoms and len(self.free_idx) > 0:
            if forces is not None:
                mobile_mask = self.struct.selective_mask
                active_forces = np.where(mobile_mask, forces, 0.0)
                # Fixed fractional coordinates restrict dr to the span of
                # allowed lattice rows: r = f @ A (A in angstrom). With
                # B = A[mobile].T, shape (3, n_mobile), B @ pinv(B) projects
                # Cartesian forces (eV/angstrom) onto that physical subspace.
                # Keep fully free/frozen rows unchanged, including their exact
                # arithmetic; a Cartesian component mask alone fails for skew
                # or rotated cells. Least squares also handles dependent rows.
                partial_atoms = np.flatnonzero(
                    mobile_mask.any(axis=1) & ~mobile_mask.all(axis=1)
                )
                for atom in partial_atoms:
                    basis = self.struct.lattice[mobile_mask[atom]].T
                    coefficients = np.linalg.lstsq(
                        basis, forces[atom], rcond=None
                    )[0]
                    active_forces[atom] = basis @ coefficients
                if len(active_forces) > 0:
                    norms = np.linalg.norm(active_forces, axis=1)
                    self.curr_f = float(np.max(norms))
                    self.curr_f_rms = float(np.sqrt(np.mean(norms**2)))
                else:
                    self.curr_f = 0.0
                    self.curr_f_rms = 0.0
                atoms_ok = self.curr_f < self.fmax
            else:
                self.curr_f = 0.0
                self.curr_f_rms = 0.0
                atoms_ok = False
        else:
            self.curr_f = 0.0
            self.curr_f_rms = 0.0

        cell_ok = True
        self.curr_stress_gpa = 0.0
        if stress is not None:
            stress_3x3 = _normalize_stress_tensor(stress)
            self.curr_p_gpa = -float(np.trace(stress_3x3)) * EV_PER_ANGSTROM_CUBED_TO_GPA / 3.0
            if self.relax_cell:
                sigma_target_au = resolve_target_stress_au(self.target_p, self.external_stress)
                diff_au = stress_3x3 - sigma_target_au
                if self.fix_volume:
                    hydro_trace = np.trace(diff_au) / 3.0
                    diff_au = diff_au - hydro_trace * np.eye(3)

                stress_dev_gpa = diff_au * EV_PER_ANGSTROM_CUBED_TO_GPA
                active_stress_dev = stress_dev_gpa[self.lat_mask]
                self.curr_smax = float(np.max(np.abs(active_stress_dev))) if len(active_stress_dev) > 0 else 0.0
                self.curr_stress_gpa = self.curr_smax
                if self.low_dimensional_residual is not None:
                    self.curr_smax = low_dimensional_cell_residual(
                        self.struct, diff_au, self.active_dims,
                        self.low_dimensional_residual,
                    )
                cell_ok = self.curr_smax < self.cell_tol
            else:
                self.curr_smax = 0.0
        else:
            self.curr_p_gpa = 0.0
            self.curr_smax = 0.0
            if self.relax_cell:
                cell_ok = False

        return atoms_ok and cell_ok

    def _print_summary(
        self,
        final_energy: float,
        start_time: float,
        converged_cleanly: bool,
    ) -> None:
        if self.nprint <= 0:
            return

        w = 80
        sep = "=" * w
        d_sep = "-" * w

        elapsed = time.time() - start_time
        m, s = divmod(elapsed, 60)
        h, m = divmod(m, 60)
        time_str = f"{int(h):02d}h {int(m):02d}m {s:05.2f}s"

        sys.stdout.write(f"{d_sep}\n")
        status_msg = (
            "[+] Geometry optimization converged"
            if converged_cleanly
            else "[-] Geometry optimization terminated"
        )
        sys.stdout.write(f"{status_msg} in {max(0, self.step - 1)} steps.\n")

        sys.stdout.write(
            f"    Energy  : {final_energy:15.8f} eV | "
            f"dE: {self.step_de:9.2e} eV | "
            f"Vol: {self.struct.volume:8.3f} A^3\n"
        )
        if self.relax_atoms and len(self.free_idx):
            sys.stdout.write(
                f"    Residual: Fmax     = {self.curr_f:12.4e} eV/A   "
                f"(tol: {self.fmax:.2e} eV/A)\n"
                f"              F_rms    = {self.curr_f_rms:12.4e} eV/A\n"
            )

        if self.relax_cell:
            lengths, angles = self._get_lattice_parameters()
            sys.stdout.write(
                f"              P_vir    = {self.curr_p_gpa:10.4f} GPa     (target: {self.target_p:.4f} GPa)\n"
                f"              Cell residual = {self.curr_smax:10.4e} "
                f"{self.cell_residual_unit} (tol: {self.cell_tol:.2e}, "
                f"axes: {self.relax_axes})\n"
            )
            sys.stdout.write(
                f"    Lattice : a = {lengths[0]:.4f} A,  b = {lengths[1]:.4f} A,  c = {lengths[2]:.4f} A\n"
                f"              alpha = {angles[0]:.4f} deg, beta = {angles[1]:.4f} deg, gamma = {angles[2]:.4f} deg\n"
            )
        else:
            sys.stdout.write(f"              dr_max   = {self.step_dr_max:10.5f} A\n")

        if self.sym_projector is not None:
            sys.stdout.write(
                f"    Symmetry: Preserved ({self.sym_projector.spacegroup_symbol}, "
                f"{self.sym_projector.num_operations} ops, tol={self.symmetry_tol:.1e} A)\n"
            )

        sys.stdout.write(f"    Wall Time: {time_str}\n")
        sys.stdout.write(f"{sep}\n")
        sys.stdout.flush()

    def _check_convergence(self, xk: np.ndarray) -> None:
        self._unpack_to_target(self.struct, xk)

        energy, forces, stress = self._evaluate_potential(self.struct)
        accept = getattr(self.potential, "accept_electronic_step", None)
        if callable(accept):
            accept(self.struct)

        cell_vol = self.struct.volume
        enthalpy = self._compute_enthalpy(energy, self.struct)

        curr_cart = self.struct.cartesian_coords
        self.step_dr_max = float(np.max(np.linalg.norm(curr_cart - self.prev_cartesian, axis=1)))
        self.step_de = float(energy - (self.prev_energy if self.prev_energy is not None else energy))
        self.prev_energy = energy
        self.prev_cartesian = curr_cart.copy()

        is_conv = self._is_converged(forces, stress)

        self.history_steps.append(self.step)
        self.history_energies.append(float(energy))
        self.history_enthalpies.append(float(enthalpy))
        self.history_fmax.append(float(self.curr_f))
        self.history_pressures.append(float(self.curr_p_gpa))
        self.history_volumes.append(float(cell_vol))

        if self.nprint > 0 and self.step % self.nprint == 0:
            row_str = self._format_table_row(
                step=self.step,
                enthalpy=enthalpy,
                de=self.step_de,
                fmax=self.curr_f,
                f_rms=self.curr_f_rms,
                p_gpa=self.curr_p_gpa,
                volume=cell_vol,
            )
            sys.stdout.write(row_str)
            sys.stdout.flush()

        safe_stress = stress if stress is not None else np.zeros((3, 3), dtype=np.float64)
        if self.output_manager is not None and not self._replaying:
            self.output_manager.record_step(self.step, self.struct, forces, safe_stress, enthalpy)
        self.step += 1
        self._report_progress(self.step - 1)

        if is_conv:
            raise ConvergenceReached()

    @property
    def _replaying(self):
        return self._journal is not None and self._journal.replaying

    def _report_progress(self, step, *, finished=False):
        if self._replaying:
            return
        report_progress(
            "relaxation", step=step, target_step=self.maxiter, finished=finished,
            fmax_ev_angstrom=float(self.curr_f),
            force_tolerance_ev_angstrom=self.fmax,
        )

    def _validate_geometry(self, struct: Structure) -> None:
        """Reject degeneracy and severe overlap without an initial-volume wall.

        Reciprocal bounds enumerate every image that can lie inside the guard
        radius, including self images and combinations in skew cells.
        """
        lattice = np.asarray(struct.lattice)
        if not np.all(np.isfinite(lattice)) or not np.all(np.isfinite(struct.frac_coords)):
            raise InvalidGeometry("Non-finite trial geometry")
        singular = np.linalg.svd(lattice, compute_uv=False)
        if singular[-1] < 1e-8 or singular[0] / singular[-1] > 1e10:
            raise InvalidGeometry("Singular or ill-conditioned trial cell")
        if np.linalg.det(lattice) * np.linalg.det(self.init_struct.lattice) <= 0:
            raise InvalidGeometry("Trial cell changed handedness")
        cutoff = self.params["min_distance"]
        pbc = np.asarray(struct.pbc, dtype=bool)
        # ||df @ lattice|| >= sigma_min * ||df||. Below half a fractional
        # period no non-nearest translation or self image can violate the
        # guard. Query a padded superset only, then use the original strict
        # Cartesian test in Å. Keep full enumeration for short/skew cells.
        radius = cutoff / singular[-1]
        if (struct.num_atoms >= 48 and radius < .49
                and singular[0] / singular[-1] < 1e5
                and np.max(np.abs(struct.frac_coords)) < 1e4):
            frac = struct.frac_coords.copy()
            frac[:, pbc] %= 1.0
            frac[:, pbc] = np.where(frac[:, pbc] >= 1., 0., frac[:, pbc])
            tree = cKDTree(frac, boxsize=pbc.astype(float))
            i, j = tree.query_pairs(radius + 1e-9, output_type="ndarray").T
            delta = struct.frac_coords[i] - struct.frac_coords[j]
            delta[:, pbc] -= np.round(delta[:, pbc])
            cart = delta @ lattice
            if np.any(np.sum(cart * cart, axis=-1) < cutoff**2):
                raise InvalidGeometry(
                    "Trial contains overlapping atoms or periodic self images"
                )
            return
        delta = struct.frac_coords[:, None, :] - struct.frac_coords[None, :, :]
        delta[..., pbc] -= np.round(delta[..., pbc])
        bounds = np.floor(.5 + cutoff * np.linalg.norm(np.linalg.inv(lattice), axis=0)).astype(int)
        bounds[~pbc] = 0
        if np.prod(2*bounds.astype(float)+1) > 100000:
            raise InvalidGeometry("Trial cell requires excessive periodic-image enumeration")
        diagonal = np.arange(struct.num_atoms)
        for shift in itertools.product(*(range(-v, v+1) for v in bounds)):
            cart = (delta + shift) @ lattice
            squared = np.sum(cart*cart, axis=-1)
            if not any(shift):
                squared[diagonal, diagonal] = np.inf
            if np.any(squared < cutoff**2):
                raise InvalidGeometry("Trial contains overlapping atoms or periodic self images")

    def _trial_structure(self, position: np.ndarray) -> Structure:
        if not np.all(np.isfinite(position)):
            raise InvalidGeometry("Non-finite optimization coordinates")
        trial = self.struct.copy()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                self._unpack_to_target(trial, position)
            self._validate_geometry(trial)
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            raise InvalidGeometry("Numerically invalid trial cell") from exc
        return trial

    def _limit_direction(self, current: np.ndarray, direction: np.ndarray,
                         max_step: float) -> np.ndarray:
        """Cap maximum atomic displacement and cell strain, not the full 3N norm."""
        trial = self.struct
        if self.relax_cell:
            trial = self.struct.copy()
            self._unpack_to_target(trial, current)
        factor = 1.
        metric = self._axis_factor
        direction = direction / metric
        if self.relax_atoms and len(self.free_idx):
            fractional = np.zeros(trial.num_atoms*3)
            fractional[self.free_idx] = (
                direction[self.cell_dof_count:] / self.lat_scale
            )
            displacement = fractional.reshape(-1,3) @ trial.lattice
            largest = np.max(np.linalg.norm(displacement, axis=1), initial=0.)
            if largest > max_step:
                factor = min(factor, max_step/largest)
        if self.relax_cell:
            if self.cell_filter == "frechet":
                strain = mandel_voigt_to_symmetric_tensor(direction[:6] / self.lat_scale)
                strain = np.where(self.lat_mask, strain, 0.)
            else:
                delta_lattice = np.where(self.lat_mask, direction[:9].reshape(3,3)*self.lat_scale, 0.)
                strain = np.linalg.solve(trial.lattice, delta_lattice)
            magnitude = np.linalg.norm(strain, ord=2)
            cap = min(.03, .15*max_step)
            if magnitude > cap:
                factor = min(factor, cap/magnitude)
        return direction * factor * metric

    def _feasible_update(self, current: np.ndarray, proposed: np.ndarray) -> np.ndarray:
        """Shorten native dynamical steps until geometry is admissible."""
        step = proposed-current
        for _ in range(40):
            candidate = current+step
            if np.array_equal(candidate, current):
                break
            try:
                self._trial_structure(candidate)
                return candidate
            except InvalidGeometry:
                step *= .5
        raise InvalidGeometry("No feasible native optimization step")

    def _bound_fixed_cell_step(self, current, proposed, velocity=None):
        """Enforce the angstrom cap after a scaled-coordinate solver step.

        With a row lattice, the step cap acts on Cartesian displacements.
        Rescale inertial velocity by the same factor; leave admissible steps
        unchanged. Variable-cell bounds retain their separate update path.
        """
        if self.relax_cell:
            return proposed
        displacement = proposed - current
        bounded = self._limit_direction(current, displacement, self.max_step)
        if np.array_equal(bounded, displacement):
            return proposed
        if velocity is not None:
            velocity *= np.linalg.norm(bounded) / np.linalg.norm(displacement)
        return current + bounded

    def objective(self, params_array: np.ndarray) -> Tuple[float, np.ndarray]:
        temp_struct = self._trial_structure(params_array)

        # 3. Safe Potential Evaluation
        energy, forces, stress = self._evaluate_potential(temp_struct)

        enthalpy = self._compute_enthalpy(energy, temp_struct)

        active_mode = (
            "both"
            if (self.relax_cell and self.relax_atoms)
            else ("cell" if self.relax_cell else "positions")
        )

        grad = get_analytical_gradients(
            struct=temp_struct,
            forces=forces,
            stress=stress,
            target_p_gpa=self.target_p,
            mode=active_mode,
            free_idx=self.free_idx,
            fix_volume=self.fix_volume,
            external_stress_gpa=self.external_stress,
            cell_filter=self.cell_filter,
            ref_lattice=self.init_struct.lattice,
            lat_mask=self.lat_mask,
        )

        # 4. Chain Rule Scaling to uniform Angstrom / (eV/Angstrom) units
        if self.relax_cell:
            if self.cell_filter == "frechet":
                grad[:6] /= max(self.lat_scale, 1e-8)
            else:
                grad[:9] *= self.lat_scale
                grad[:9] = np.where(self.lat_mask_flat, grad[:9], 0.0)
                if self.direct_lattice_projector is not None:
                    grad[:9] = self.direct_lattice_projector @ grad[:9]

        if self.relax_atoms:
            # Chain rule: dH / d(s_i L_i) = (dH / ds_i) / L_i
            grad[self.cell_dof_count:] /= max(self.lat_scale, 1e-8)
            grad[self.cell_dof_count:] /= self._axis_factor

        if self.relax_cell and self.fix_volume:
            from canvas.relax.gradients import volume_constrained_cell_gradient

            grad[: self.cell_dof_count] = volume_constrained_cell_gradient(
                params_array[: self.cell_dof_count],
                self.init_struct.lattice,
                _normalize_stress_tensor(stress),
                self.cell_filter,
                self.lat_mask,
            )
        return enthalpy, grad

    def _run_native_sd(self, x_curr: np.ndarray, num_steps: int) -> np.ndarray:
        alpha = 0.01
        cap = min(0.05, self.max_step)
        for _ in range(num_steps):
            e_curr, grad = self.objective(x_curr)
            step_vec = -alpha * grad

            norm_step = float(np.linalg.norm(step_vec))
            if norm_step > cap:
                step_vec *= cap / norm_step

            proposed = self._bound_fixed_cell_step(x_curr, x_curr + step_vec)
            x_trial = self._feasible_update(x_curr, proposed)
            e_trial, _ = self.objective(x_trial)
            if e_trial > e_curr:
                alpha *= 0.5
            else:
                x_curr = x_trial
                alpha = min(0.02, alpha * 1.05)
            self._check_convergence(x_curr)

        return x_curr

    def _run_native_quickmin(
        self,
        x_curr: np.ndarray,
        max_steps: int,
        dt_init: float = 0.10,
        max_step_cap: Optional[float] = None,
        precon: Optional[ExpPrecon] = None,
    ) -> np.ndarray:
        cap = max_step_cap if max_step_cap is not None else min(0.05, self.max_step)
        solver = QuickMinSolver(dt_init=dt_init, dt_max=0.40, dt_min=0.005)
        v = np.zeros_like(x_curr)

        for _ in range(max_steps):
            if precon is not None and precon.should_rebuild(self.struct):
                precon.build(self.struct)

            _, grad = self.objective(x_curr)
            forces = -grad

            x_proposed, v = solver.step(
                x=x_curr,
                v=v,
                f=forces,
                max_step_norm=cap,
                precon=precon,
            )
            x_proposed = self._bound_fixed_cell_step(x_curr, x_proposed, v)
            x_curr = self._feasible_update(x_curr, x_proposed)
            if not np.array_equal(x_curr, x_proposed):
                v.fill(0.)
                solver.reset()
                solver.dt = max(solver.dt_min, solver.dt * .5)
            self._check_convergence(x_curr)

        return x_curr

    def _run_native_fire(
        self,
        x_curr: np.ndarray,
        max_steps: int,
        dt_init: float = 0.10,
        max_step_cap: Optional[float] = None,
        precon: Optional[ExpPrecon] = None,
    ) -> np.ndarray:
        cap = max_step_cap if max_step_cap is not None else min(0.05, self.max_step)
        solver = FireSolver(dt_init=dt_init, dt_max=0.40, dt_min=0.005)
        v = np.zeros_like(x_curr)

        for _ in range(max_steps):
            if precon is not None and precon.should_rebuild(self.struct):
                precon.build(self.struct)

            _, grad = self.objective(x_curr)
            forces = -grad

            x_proposed, v = solver.step(
                x=x_curr,
                v=v,
                f=forces,
                max_step_norm=cap,
                precon=precon,
            )
            x_proposed = self._bound_fixed_cell_step(x_curr, x_proposed, v)
            x_curr = self._feasible_update(x_curr, x_proposed)
            if not np.array_equal(x_curr, x_proposed):
                v.fill(0.)
                solver.reset()
                solver.dt = max(solver.dt_min, solver.dt * .5)
            self._check_convergence(x_curr)

        return x_curr

    def _run_hybrid(self, x: np.ndarray, precon: Optional[ExpPrecon]) -> np.ndarray:
        """Share one accepted-iteration budget between warm-up and bounded recovery.

        Each FIRE segment creates fresh velocities. Each minimize invocation starts
        with a fresh L-BFGS history. Only physical residuals declare convergence.
        """
        attempts = self.params["relax_restarts"] + 1
        for attempt in range(attempts):
            remaining = self.maxiter - (self.step - 1)
            if remaining <= 0:
                break
            allocation = remaining if attempt == attempts - 1 else max(1, remaining // (attempts - attempt))
            # Warm-up is bounded; reserve most of the budget for quasi-Newton steps.
            recovery_limit = 5 if "energy change" in self.termination_reason else 10
            warmup_limit = max(1, allocation // 5) if attempt == 0 else recovery_limit
            fire_budget = min(self.params["fire_steps"], warmup_limit, max(0, allocation - 1))
            start = self.step - 1
            calls = self.potential_calls
            solver = FireSolver(dt_init=0.1 / (2 ** attempt), dt_max=0.4 / (2 ** attempt), dt_min=0.005)
            velocity = np.zeros_like(x)
            reason = "warm-up budget reached"
            try:
                for _ in range(fire_budget):
                    stress_ready = not self.relax_cell or self.curr_smax <= 10*self.cell_tol
                    if self.curr_f <= max(self.fmax, self.params["fire_fmax"]) and stress_ready and (attempt == 0 or self.step - 1 > start):
                        reason = "warm-up force/stress thresholds reached"
                        break
                    if precon is not None and precon.should_rebuild(self.struct):
                        precon.build(self.struct)
                    _, gradient = self.objective(x)
                    proposed, velocity = solver.step(x=x, v=velocity, f=-gradient,
                        max_step_norm=min(0.05, self.max_step) / (2 ** attempt), precon=precon)
                    next_x = self._feasible_update(x, proposed)
                    if not np.array_equal(next_x, proposed):
                        velocity.fill(0.)
                        solver.reset()
                        solver.dt = max(solver.dt_min, solver.dt * .5)
                    x = next_x
                    self._check_convergence(x)
            except ConvergenceReached:
                reason = self._convergence_reason()
                raise
            finally:
                self.stages.append(dict(optimizer="fire", attempt=attempt,
                    start_step=start, end_step=self.step - 1,
                    potential_calls=self.potential_calls - calls, reason=reason))
            budget = min(allocation - ((self.step - 1) - start), self.maxiter - (self.step - 1))
            if budget <= 0:
                continue
            residuals = []
            energies = []
            start = self.step - 1
            calls = self.potential_calls
            reason = "interrupted"
            def callback(position):
                self._check_convergence(position)
                residuals.append(max(self.curr_f / self.fmax, self.curr_smax / self.cell_tol))
                energies.append(self.history_enthalpies[-1])
                window = self.params["stall_window"]
                if len(residuals) >= window:
                    recent = residuals[-window:]
                    improvement = (recent[0] - min(recent[1:])) / max(recent[0], 1e-30)
                    energy_change = abs(energies[-window] - energies[-1])
                    energy_stalled = energy_change <= 1e-8*max(1.,abs(energies[-window]))
                    if improvement <= self.params["stall_relative_improvement"] and energy_stalled:
                        raise _StageStalled()
            try:
                outcome = minimize(self.objective, x, method=guarded_lbfgs, jac=True,
                    callback=callback, options={"gtol": self.gtol,
                        "ftol": self.factr * np.finfo(float).eps, "maxiter": budget,
                        "max_step": self.max_step, "step_limiter": self._limit_direction})
                x = outcome.x.copy()
                self._unpack_to_target(self.struct, x)
                reason = str(outcome.message)
            except ConvergenceReached:
                reason = self._convergence_reason()
                raise
            except _StageStalled:
                x = self._pack(self.struct)
                reason = "scaled force/stress residual stalled"
            finally:
                self.stages.append(dict(optimizer="lbfgs", attempt=attempt,
                    start_step=start, end_step=self.step - 1,
                    potential_calls=self.potential_calls - calls, reason=reason))
            self.termination_reason = reason
        return x

    def run(self) -> Structure:
        result = self._optimize()
        if self._journal is not None:
            self._journal.finish()
        return result

    def _optimize(self) -> Structure:
        start_time = time.time()
        self._evaluation_cache.clear()
        converged_cleanly = False

        if self._risk and (
            self.params["risk_action"] == "pause" or self.params.get("resume_calc")
        ):
            from .recovery import RiskJournal

            self._journal = RiskJournal(self)

        use_precon = (
            self.opt_type in ("precon_fire", "pfire", "precon_quickmin")
            or str(self.params.get("precon_type", self.params.get("precon", "none"))).lower() == "exp"
        )
        precon_obj: Optional[ExpPrecon] = None
        if use_precon and self.struct.num_atoms >= 2:
            precon_obj = ExpPrecon()
            owner = self
            class CountedPotential(BasePotential):
                def compute(self, struct, **kwargs):
                    owner.potential_calls += 1
                    return owner.potential.compute(struct, **kwargs)
            precon_obj.estimate_mu(self.struct, CountedPotential())
            precon_obj.build(self.struct)
        self.precon_obj = precon_obj

        solver_label = self.opt_type if self.params["relax_method"] == "single" else "FIRE -> L-BFGS (guarded)"
        dof_desc = f"SOLVER: {solver_label.upper()}"
        if self.relax_cell:
            iso_tag = ", Isochoric" if self.fix_volume else ""
            filt_tag = "Frechet-6D" if self.cell_filter == "frechet" else "Direct-9D"
            dof_desc += f" [Cell: {self.relax_axes.upper()}, {filt_tag}{iso_tag}]"
        if self.sym_projector is not None:
            dof_desc += f" [Symm: {self.sym_projector.spacegroup_symbol}]"
        if precon_obj is not None:
            dof_desc += f" [ExpPrecon: mu={precon_obj.mu:.1f}]"
        if self.sd_steps > 0:
            dof_desc += f" (+{self.sd_steps} SD)"

        if self.nprint > 0:
            sys.stdout.write(self._format_header_banner(dof_desc))
            sys.stdout.flush()

        from canvas.io.config_paths import check_results

        check_results(dict(self.params, task_type="relax"))
        self.output_manager = OutputManager(self.params)
        with self.output_manager as io:
            self._validate_geometry(self.struct)
            if not self.relax_cell and (len(self.free_idx) == 0 or not self.relax_atoms):
                init_energy, _, _ = self._evaluate_potential(self.struct)

                cell_vol = float(self.struct.volume)
                self.result = RelaxResult(
                    initial_structure=self.init_struct,
                    structure=self.struct.copy(),
                    converged=True,
                    total_steps=0,
                    final_energy=float(init_energy),
                    final_enthalpy=float(init_energy),
                    final_fmax=0.0,
                    final_pressure=0.0,
                    steps=np.array([0]),
                    energies=np.array([float(init_energy)]),
                    enthalpies=np.array([float(init_energy)]),
                    fmax_history=np.array([0.0]),
                    pressure_history=np.array([0.0]),
                    volume_history=np.array([cell_vol]),
                    wall_time=time.time() - start_time,
                    params=self.params,
                    termination_reason=self.termination_reason,
                    potential_calls=self.potential_calls,
                    stages=list(self.stages),
                    final_stress_residual=float(self.curr_stress_gpa),
                    final_cell_residual=float(self.curr_smax),
                    cell_residual_unit=self.cell_residual_unit,
                )
                self._print_summary(init_energy, start_time, True)
                if self.output_structure:
                    self.struct.to_file(self.output_structure)
                return self.struct

            init_energy, init_forces, init_stress = self._evaluate_potential(self.struct)
            accept = getattr(self.potential, "accept_electronic_step", None)
            if callable(accept):
                accept(self.struct)
            self.prev_energy = init_energy

            cell_vol = self.struct.volume
            init_enthalpy = self._compute_enthalpy(init_energy, self.struct)
            is_init_converged = self._is_converged(init_forces, init_stress)

            self.history_steps.append(0)
            self.history_energies.append(float(init_energy))
            self.history_enthalpies.append(float(init_enthalpy))
            self.history_fmax.append(float(self.curr_f))
            self.history_pressures.append(float(self.curr_p_gpa))
            self.history_volumes.append(float(cell_vol))

            if self.nprint > 0:
                step0_row = self._format_table_row(
                    step=0,
                    enthalpy=init_enthalpy,
                    de=None,
                    fmax=self.curr_f,
                    f_rms=self.curr_f_rms,
                    p_gpa=self.curr_p_gpa,
                    volume=cell_vol,
                )
                sys.stdout.write(step0_row)
                sys.stdout.flush()

            safe_init_stress = init_stress if init_stress is not None else np.zeros((3, 3), dtype=np.float64)
            if not self._replaying:
                io.record_step(
                    0, self.struct, init_forces, safe_init_stress, init_enthalpy,
                    is_final=is_init_converged,
                )

            self._report_progress(0)
            if is_init_converged:
                self._print_summary(init_energy, start_time, True)
                if self.output_structure:
                    self.struct.to_file(self.output_structure)
                self.result = RelaxResult(
                    initial_structure=self.init_struct,
                    structure=self.struct.copy(),
                    converged=True,
                    total_steps=0,
                    final_energy=float(init_energy),
                    final_enthalpy=float(init_enthalpy),
                    final_fmax=float(self.curr_f),
                    final_pressure=float(self.curr_p_gpa),
                    steps=np.array(self.history_steps),
                    energies=np.array(self.history_energies),
                    enthalpies=np.array(self.history_enthalpies),
                    fmax_history=np.array(self.history_fmax),
                    pressure_history=np.array(self.history_pressures),
                    volume_history=np.array(self.history_volumes),
                    wall_time=time.time() - start_time,
                    params=self.params,
                    termination_reason=self.termination_reason,
                    potential_calls=self.potential_calls,
                    stages=list(self.stages),
                    final_stress_residual=float(self.curr_stress_gpa),
                    final_cell_residual=float(self.curr_smax),
                    cell_residual_unit=self.cell_residual_unit,
                )
                return self.struct

            x = self._pack(self.struct)
            self.step = 1

            self.termination_reason = "iteration budget exhausted"
            try:
                if self.params["relax_method"] == "fire_lbfgs":
                    x = self._run_hybrid(x, precon_obj)
                else:
                    if self.sd_steps > 0:
                        x = self._run_native_sd(x, min(self.sd_steps, self.maxiter))
                        self._unpack_to_target(self.struct, x)
                    remaining = max(0, self.maxiter - (self.step - 1))
                    if self.opt_type == "sd":
                        x = self._run_native_sd(x, remaining)
                    elif self.opt_type in ("quickmin", "mdmin", "precon_quickmin"):
                        x = self._run_native_quickmin(x, remaining, precon=precon_obj)
                    elif self.opt_type in ("fire", "precon_fire", "pfire"):
                        x = self._run_native_fire(x, remaining, precon=precon_obj)
                    elif remaining:
                        method = guarded_lbfgs
                        options = {"gtol": self.gtol, "maxiter": remaining,
                                   "max_step": self.max_step, "step_limiter": self._limit_direction, "use_cg": self.opt_type == "cg",
                                   "ftol": self.factr * np.finfo(float).eps}
                        if self._ionic_history is not None:
                            options["ionic_history"] = self._ionic_history
                        outcome = minimize(self.objective, x, method=method, jac=True,
                                           callback=self._check_convergence, options=options)
                        x = outcome.x
                        self.termination_reason = str(outcome.message)
                    self._unpack_to_target(self.struct, x)
            except ConvergenceReached:
                converged_cleanly = True
            except KeyboardInterrupt:
                raise
            except Exception:
                self._evaluation_cache.clear()
                raise
            finally:
                # A paused trial is not an accepted final geometry.
                if self._journal and (self._risk.paused or self._replaying):
                    if sys.exc_info()[0] is not None:
                        raise
                    raise ValueError("Incomplete relaxation replay")
                try:
                    final_energy, final_forces, final_stress = self._evaluate_potential(self.struct)
                    converged_cleanly = self._is_converged(final_forces, final_stress)
                    if converged_cleanly:
                        self.termination_reason = self._convergence_reason()
                except Exception:
                    # A failed final evaluation is not a usable relaxation result.
                    # In particular missing model files must still stop the caller.
                    raise

                final_vol = self.struct.volume
                final_enthalpy = self._compute_enthalpy(final_energy, self.struct)

                safe_final_stress = final_stress if final_stress is not None else np.zeros((3, 3), dtype=np.float64)
                io.record_step(
                    max(0, self.step - 1),
                    self.struct,
                    final_forces,
                    safe_final_stress,
                    final_enthalpy,
                    is_final=True,
                )

                self._print_summary(final_energy, start_time, converged_cleanly)

                if self.output_structure:
                    self.struct.to_file(self.output_structure)

                self.result = RelaxResult(
                    initial_structure=self.init_struct,
                    structure=self.struct.copy(),
                    converged=converged_cleanly,
                    total_steps=max(0, self.step - 1),
                    final_energy=float(final_energy),
                    final_enthalpy=float(final_enthalpy),
                    final_fmax=float(self.curr_f),
                    final_pressure=float(self.curr_p_gpa),
                    steps=np.array(self.history_steps),
                    energies=np.array(self.history_energies),
                    enthalpies=np.array(self.history_enthalpies),
                    fmax_history=np.array(self.history_fmax),
                    pressure_history=np.array(self.history_pressures),
                    volume_history=np.array(self.history_volumes),
                    wall_time=time.time() - start_time,
                    params=self.params,
                    termination_reason=self.termination_reason,
                    potential_calls=self.potential_calls,
                    stages=list(self.stages),
                    final_stress_residual=float(self.curr_stress_gpa),
                    final_cell_residual=float(self.curr_smax),
                    cell_residual_unit=self.cell_residual_unit,
                )

        self._report_progress(self.result.total_steps, finished=True)
        return self.struct


__all__ = ["StructureOptimizer"]
