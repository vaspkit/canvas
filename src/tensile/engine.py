"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.tensile.engine
Author: CANVAS Core Development Team

THEORETICAL FOUNDATIONS & KINEMATIC FORMULATIONS:
=================================================
1. Multi-Modal Affine Deformation Kinematics:
   - Uniaxial / Biaxial / Triaxial (Hydrostatic) Tensile Elongation:
       L_new[k] = L_0[k] * (1.0 + epsilon)   for k in active_axes
   - Simple Shear Affine Deformation (anchored strictly to reference lattice L_0):
       F_shear(gamma) = I + gamma * (e_i (x) e_j)
       L_new(gamma)   = L_0 @ F_shear(gamma)^T
     Eliminates cumulative O(N^2) compounding shear distortion across steps.

2. Work-Conjugate Stress & Dimensionality Normalization:
   - Tensile Mode : sigma_load = (1 / N_active) * sum_{k in active} (A sigma A^-1)_{kk}
   - Shear Mode   : tau_ij = 0.5 * (sigma_{ij} + sigma_{ji})
   - 3D Continuum : Stress in GPa
   - 2D Sheet     : sigma_2D = sigma_3D * c_vac * 0.1  (in N/m, c_vac in Angstrom)
   - 1D Wire/Tube : F_1D = sigma_3D * A_cross * 0.01   (in nN, A_cross in Angstrom^2)

3. Real-Space Stochastic Symmetry Breaking & AtomSelector Integration:
   - Generates Gaussian perturbations in Cartesian space (Angstroms) and projects
     into fractional space via delta_s = delta_r_cart @ L_new^{-1}.
   - Honors declarative AtomSelector constraints (select_atoms, select_species,
     select_x/y/z_range) to clamp boundary grips or restrict internal relaxation.

4. Fault-Tolerant Checkpoint State Machine:
   - Preserves reference lattice L_0, active/transverse baseline lengths, and full
     constitutive histories in checkpoint.json for seamless recovery and extension.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.selector import AtomSelector
from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import (
    atomic_dump_json,
    load_checkpoint,
    reconstruct_structure,
    sanitize_for_json,
)
from canvas.potentials.base import BasePotential
from canvas.potentials.capabilities import check_applicability
from canvas.relax.optimizer import StructureOptimizer
from canvas.tensile.result import TensileResult
from canvas.tensile.schema import resolve_tensile_params
from canvas.tensile.transverse import FreeShear, JointTransverse, length_stress


class TensileEngine:
    """
    Executes automated quasi-static finite deformation sweeps across uniaxial,
    biaxial, triaxial (hydrostatic), and simple shear strain paths with
    dimension-aware stress normalization, AtomSelector region constraints,
    live-data streaming, and non-destructive checkpoint.json tracking.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        struct = Structure.coerce(struct)
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_tensile_params(merged_params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(merged_params)

        self.potential: BasePotential = potential
        check_applicability(potential, "tensile")

        # 1. Parse unambiguous deformation mode and active axes
        raw_mode = str(self.params["deformation_mode"]).strip().lower()

        self.is_shear: bool = raw_mode.startswith("shear")
        self.shear_plane: Tuple[int, int] = (0, 1)

        if self.is_shear:
            if "yz" in raw_mode or "zy" in raw_mode:
                self.shear_plane = (1, 2)
                self.axis_name = "shear_yz"
            elif "xz" in raw_mode or "zx" in raw_mode:
                self.shear_plane = (0, 2)
                self.axis_name = "shear_xz"
            else:
                self.shear_plane = (0, 1)
                self.axis_name = "shear_xy"
            self.tensile_mode = "shear"
            self.active_axes = list(self.shear_plane)
        else:
            if raw_mode in ("xyz", "hydrostatic", "triaxial", "isotropic"):
                self.active_axes = [0, 1, 2]
            elif raw_mode in ("xy", "yx", "biaxial_xy"):
                self.active_axes = [0, 1]
            elif raw_mode in ("yz", "zy", "biaxial_yz"):
                self.active_axes = [1, 2]
            elif raw_mode in ("xz", "zx", "biaxial_xz"):
                self.active_axes = [0, 2]
            elif raw_mode in ("x", "a", "0"):
                self.active_axes = [0]
            elif raw_mode in ("y", "b", "1"):
                self.active_axes = [1]
            elif raw_mode in ("z", "c", "2"):
                self.active_axes = [2]
            else:
                axis_map = {"x": 0, "y": 1, "z": 2}
                seen_axes: Set[int] = set()
                self.active_axes = []
                for char in raw_mode:
                    if char in axis_map and axis_map[char] not in seen_axes:
                        seen_axes.add(axis_map[char])
                        self.active_axes.append(axis_map[char])
                if not self.active_axes:
                    self.active_axes = [0]

            mode_names = {1: "uniaxial", 2: "biaxial", 3: "triaxial"}
            self.tensile_mode = mode_names.get(len(self.active_axes), "multiaxial")
            self.axis_name = "".join(["x", "y", "z"][ax] for ax in self.active_axes)

        # 2. Kinematic boundary conditions & transverse barostat controls
        self.relax_transverse: bool = (
            bool(self.params["relax_transverse"])
            if not self.is_shear
            else False
        )
        self.trans_damping: float = float(self.params["transverse_damping"])
        self.effective_modulus: float = float(self.params["effective_modulus"])
        self.max_trans_cycles: int = int(self.params["max_trans_cycles"])
        self.trans_stress_tol: float = float(self.params["transverse_stress_tol"])

        # 3. Dimensionality resolution (safe against 'auto' / None)
        self.dimension, self.vacuum_axes = self._resolve_dimensionality(struct)
        self.relax_shear = self.params["relax_shear"]
        if self.relax_shear and (self.dimension != 3 or struct.pbc_dimension != 3):
            raise ValueError("relax_shear requires a fully periodic 3D cell")
        if struct.pbc_dimension == 1 and not self.is_shear:
            if self.active_axes != list(np.flatnonzero(struct.pbc)):
                raise ValueError("Wire tension must follow the actual periodic axis")
        vac_ax_idx = self.vacuum_axes[0] if len(self.vacuum_axes) == 1 else 2
        self.c_vac_length: float = float(np.linalg.norm(struct.lattice[vac_ax_idx]))
        primary_axis = self.active_axes[0]
        self.l0_primary: float = float(np.linalg.norm(struct.lattice[primary_axis]))
        self.cross_section_area: float = struct.volume / max(self.l0_primary, 1e-4)

        # 4. Stochastic symmetry-breaking perturbations
        self.noise_amplitude: float = float(self.params["noise_amplitude"])
        raw_seed = self.params.get("random_seed", 42)
        self.rng = (
            np.random.default_rng(seed=int(raw_seed))
            if raw_seed is not None
            else np.random.default_rng()
        )

        # 5. Stepping profiles & tolerances
        default_max_strain = 0.35 if self.is_shear else 0.30
        self.max_strain: float = float(self.params.get("max_strain") or default_max_strain)
        self.strain_step: float = float(self.params["strain_step"])
        self.force_tol: float = float(self.params["force_tol"])
        self.max_iters: int = int(self.params["max_iters"])
        self.unwrap_positions: bool = bool(self.params["unwrap_positions"])
        self.output_prefix: str = str(self.params.get("output_prefix", "CANVAS"))
        self.resume_calc: bool = bool(self.params["resume_calc"])

        # Output paths (honoring both canonical output_report/output_plot and legacy aliases)
        self.prefix = f"{self.output_prefix}_{self.axis_name}"
        self.dat_file = Path(f"{self.prefix}_curve.dat")
        custom_rep = self.params.get("output_report") or self.params.get("output_tensile_file")
        custom_plt = self.params.get("output_plot") or self.params.get("output_tensile_plot")
        self.rep_file = Path(custom_rep or f"{self.prefix}_report.txt")
        self.xyz_file = Path(f"{self.prefix}_traj.extxyz")
        self.pdf_file = Path(custom_plt or f"{self.prefix}.pdf")
        self.checkpoint_file = Path(self.params.get("checkpoint_file", "checkpoint.json"))

        self.struct = struct.copy()
        self._apply_selector_constraints(self.struct)
        self.check_stability = self.params["stability_check"] != "off"
        self.stability_rows = []
        self.stability_method = None
        if self.check_stability:
            from canvas.potentials.derivatives import select_method

            self.stability_method = select_method(self.potential, self.params)
            if not np.any(self.struct.selective_mask):
                raise ValueError("Stability checks require mobile atoms")
            if self.params["stability_check"] == "phonon":
                reps = self.params["stability_supercell"]
                if any(reps[i] != 1 for i in self.vacuum_axes):
                    raise ValueError("Set stability_supercell to 1 on nonperiodic axes")
        self._run_identity = calculation_identity(
            self.struct, self.potential, self.params, type(self).__name__
        )

        # 6. Checkpoint state machine resolution
        self.start_step: int = 0
        self.peak_stress: float = -1e9
        self.already_completed: bool = False
        self.strains_list: List[float] = []
        self.true_strains_list: List[float] = []
        self.stresses_gpa_list: List[float] = []
        self.energies_list: List[float] = []
        self.volumes_list: List[float] = []
        self.trans_strains_list: List[np.ndarray] = []
        self.history_structs: List[Structure] = []
        self.l0_active: Dict[int, float] = {}
        self.l0_trans: Dict[int, float] = {}
        self.lattice_0: np.ndarray = struct.lattice.copy()

        target_total_steps = int(np.round(self.max_strain / self.strain_step)) + 1

        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt:
                validate_checkpoint_identity(ckpt, self._run_identity)
            if ckpt and ckpt.get("task_type") in ("tensile", "shear"):
                comp_step = int(ckpt.get("completed_step", 0))
                self.struct = reconstruct_structure(ckpt["structure"])
                st_state = ckpt.get("engine_state", {})

                self.peak_stress = float(st_state.get("peak_stress", -1e9))
                self.l0_active = {
                    int(k): float(v) for k, v in st_state.get("l0_active", {}).items()
                }
                self.l0_trans = {
                    int(k): float(v) for k, v in st_state.get("l0_trans", {}).items()
                }
                if "lattice_0" in st_state:
                    self.lattice_0 = np.array(st_state["lattice_0"], dtype=np.float64)

                self.strains_list = list(st_state.get("engineering_strains", []))
                self.true_strains_list = list(st_state.get("true_strains", []))
                self.stresses_gpa_list = list(st_state.get("tensile_stresses_gpa", []))
                self.energies_list = list(st_state.get("energies", []))
                self.volumes_list = list(st_state.get("volumes", []))
                self.trans_strains_list = [
                    np.array(x, dtype=float) for x in st_state.get("transverse_strains", [])
                ]
                cached_count = len(self.strains_list)
                if cached_count != comp_step + 1 or any(
                    len(values) != cached_count for values in (
                        self.true_strains_list, self.stresses_gpa_list,
                        self.energies_list, self.volumes_list, self.trans_strains_list,
                    )
                ):
                    raise ValueError(
                        "Tensile checkpoint curve lengths are inconsistent"
                    )
                history = st_state.get("history_structures")
                if history is None or len(history) != cached_count:
                    raise ValueError("Tensile checkpoint history length mismatch")
                self.history_structs = [
                    reconstruct_structure(frame) for frame in history
                ]

                # Reference geometry is already stored at full precision.
                self.l0_primary = float(
                    np.linalg.norm(self.lattice_0[self.active_axes[0]])
                )
                self.cross_section_area = abs(
                    float(np.linalg.det(self.lattice_0))
                ) / max(self.l0_primary, 1e-4)
                self.c_vac_length = float(np.linalg.norm(self.lattice_0[vac_ax_idx]))
                if self.stresses_gpa_list:
                    self.peak_stress = max(
                        self.peak_stress,
                        max(
                            self._to_dimensional_stress(value)
                            for value in self.stresses_gpa_list
                        ),
                    )

                completed = (
                    ckpt.get("status") == "completed"
                    or comp_step >= target_total_steps - 1
                )
                if self.check_stability:
                    self.stability_rows = st_state.get("stability_rows", [])
                    interval = self.params["stability_interval"]
                    expected = list(range(0, cached_count, interval))
                    if completed and comp_step % interval:
                        expected.append(comp_step)
                    if len(self.stability_rows) != len(expected) or any(
                        len(row) != 9 or row[:2] != [i, self.strains_list[i]]
                        for row, i in zip(self.stability_rows, expected)
                    ):
                        raise ValueError("Tensile checkpoint stability history mismatch")
                rng_state = st_state.get("rng_state")
                if rng_state is not None:
                    self.rng.bit_generator.state = rng_state
                elif self.noise_amplitude > 0.0:
                    raise ValueError("Noisy tensile checkpoint lacks RNG state")

                if completed:
                    sys.stdout.write(
                        f"\n>>> [Deformation Engine] Restored completed loading "
                        f"path with {cached_count} samples.\n"
                    )
                    sys.stdout.flush()
                    self.already_completed = True
                    return

                self.start_step = comp_step + 1
                sys.stdout.write(
                    f"\n>>> [Deformation Engine] Resuming calculation from step {self.start_step} "
                    f"towards target {target_total_steps} steps.\n"
                )
                sys.stdout.flush()
                return

    @staticmethod
    def _has_active_selector_params(params: Optional[Dict[str, Any]]) -> bool:
        """Checks whether any declarative AtomSelector criterion is explicitly set."""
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

    def _apply_selector_constraints(self, st: Structure) -> None:
        """
        Applies declarative AtomSelector masks to st.selective_mask if user
        specified selective relaxation criteria in self.params.
        """
        if self._has_active_selector_params(self.params):
            selected_indices = AtomSelector.from_params(st, self.params)
            mask = np.zeros((st.num_atoms, 3), dtype=bool)
            mask[selected_indices, :] = True
            st.selective_mask = mask

    def _resolve_dimensionality(self, st: Structure) -> Tuple[int, List[int]]:
        """
        Resolves continuum dimensionality (1D, 2D, or 3D) and identifies vacuum axes.
        Safely handles 'auto', 'none', '3d', '2d', '1d', or integer inputs.
        """
        dim_cfg = self.params.get("lattice_dim") or self.params.get("dimension")
        if st.pbc_dimension in (1, 2):
            return st.pbc_dimension, list(np.flatnonzero(~np.asarray(st.pbc)))
        if dim_cfg is not None:
            cleaned = str(dim_cfg).strip().lower().replace("d", "")
            if cleaned in ("1", "2", "3"):
                dim_val = int(cleaned)
                return dim_val, ([2] if dim_val == 2 else ([1, 2] if dim_val == 1 else []))

        coords_cart = st.cartesian_coords
        vac_axes: List[int] = []
        for ax in range(3):
            cell_len = float(np.linalg.norm(st.lattice[ax]))
            if cell_len <= 1e-3:
                continue
            span = float(np.max(coords_cart[:, ax]) - np.min(coords_cart[:, ax]))
            if (cell_len - span) > 8.0:
                vac_axes.append(ax)

        if len(vac_axes) >= 2:
            return 1, vac_axes[:2]
        if len(vac_axes) == 1:
            return 2, vac_axes
        return 3, []

    def _eval_potential(
        self, st: Structure
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        if hasattr(self.potential, "compute"):
            result = self.potential.compute(st)
        elif hasattr(self.potential, "calculate"):
            result = self.potential.calculate(st)
        else:
            raise AttributeError(
                "Potential calculator must implement 'compute' or 'calculate'."
            )
        stress = result[2]
        if (stress is None or np.shape(stress) != (3, 3)
                or not np.all(np.isfinite(stress))):
            raise ValueError("Tensile requires a finite Cauchy stress tensor")
        return result

    def _to_dimensional_stress(self, stress_gpa: float) -> float:
        if self.dimension == 2:
            return stress_gpa * self.c_vac_length * 0.1
        elif self.dimension == 1:
            return stress_gpa * self.cross_section_area * 0.01
        return stress_gpa

    def _apply_strain_step(
        self,
        base_struct: Structure,
        l0_active: Dict[int, float],
        strain_val: float,
    ) -> Structure:
        """
        Applies affine deformation tensor to lattice vectors and injects real-space
        Cartesian symmetry-breaking noise (converted to fractional coordinates).

        Simple shear kinematics (anchored strictly to reference self.lattice_0):
            F_shear(gamma) = I + gamma * (e_i (x) e_j)
            L_new(gamma)   = L_0 @ F_shear(gamma)^T
        """
        if self.is_shear:
            i, j = self.shear_plane  # i = slip direction, j = plane normal
            shear_f = np.eye(3, dtype=np.float64)
            shear_f[i, j] = strain_val
            lattice_new = self.lattice_0 @ shear_f.T
        else:
            lattice_new = base_struct.lattice.copy()
            for ax in self.active_axes:
                curr_l = float(np.linalg.norm(lattice_new[ax]))
                lattice_new[ax] *= (l0_active[ax] * (1.0 + strain_val)) / max(curr_l, 1e-12)

        trial_frac = base_struct.frac_coords.copy()
        if self.noise_amplitude > 0.0 and strain_val > 0.0:
            # Generate perturbation in Cartesian space (Angstroms) and convert to fractional
            noise_cart = self.rng.normal(0.0, self.noise_amplitude, size=trial_frac.shape)
            for vac_ax in self.vacuum_axes:
                noise_cart[:, vac_ax] = 0.0
            if base_struct.selective_mask is not None:
                noise_cart = np.where(base_struct.selective_mask, noise_cart, 0.0)
            inv_lat = np.linalg.inv(lattice_new)
            noise_frac = noise_cart @ inv_lat
            trial_frac += noise_frac
            periodic = np.asarray(base_struct.pbc, dtype=bool)
            trial_frac[:, periodic] %= 1.0

        new_st = base_struct.copy()
        new_st.lattice = lattice_new
        new_st.frac_coords = trial_frac
        return new_st

    def _relax_step(
        self, trial_struct: Structure, trans_axes: List[int]
    ) -> Tuple[Structure, float, np.ndarray, np.ndarray]:
        """
        Relaxes internal atomic positions and optionally performs damped barostat
        iterations on transverse lattice vectors to enforce uniaxial/biaxial stress
        boundary conditions (sigma_perp -> 0).
        """
        if not self.relax_transverse or len(trans_axes) == 0:
            step_opt = StructureOptimizer(
                init_struct=trial_struct,
                potential=self.potential,
                params={
                    "relax_mode": "positions",
                    "force_tol": self.force_tol,
                    "max_iters": self.max_iters,
                    "print_interval": 0,
                    "nprint": 0,
                    "verbose": False,
                    "traj_interval": 0,
                    "output_structure": False,
                },
            )
            opt_struct = step_opt.run()
            if step_opt.result is None or not step_opt.result.converged:
                raise RuntimeError("Tensile ionic relaxation did not converge")
            energy, forces, stress = self._eval_potential(opt_struct)
            return opt_struct, float(energy), forces, stress

        if self.params["transverse_method"] == "joint_lbfgs":
            solver = JointTransverse(
                trial_struct, self.potential, trans_axes,
                self.force_tol, self.trans_stress_tol,
                relax_shear=self.relax_shear,
            )
            budget = self.params["joint_max_iters"] or self.max_iters
            state, reason = solver.solve(budget)
            if reason is None:
                return state
            print(f"[Tensile] Joint L-BFGS stopped ({reason}). "
                  "Continuing with nested BFGS.")
            trial_struct = state[0]

        return self._relax_nested(trial_struct, trans_axes)

    def _relax_nested(self, trial_struct, trans_axes):
        """Alternate ionic relaxation with inverse-BFGS transverse steps."""
        current = trial_struct.copy()
        shear = FreeShear(current.lattice, trans_axes) if self.relax_shear else None
        identity = np.eye(5 if shear else len(trans_axes))
        if shear:
            q = np.zeros(5)
        initial = identity * (self.trans_damping / self.effective_modulus)
        compliance = initial
        previous = None
        step = np.zeros(len(identity))
        ionic_history = []
        reference_scale = float(np.cbrt(trial_struct.volume))
        # The budget counts lattice changes. Relax ions also at the last cell.
        for cycle in range(self.max_trans_cycles + 1):
            opt = StructureOptimizer(
                init_struct=current,
                potential=self.potential,
                params={
                    "relax_mode": "positions",
                    "force_tol": self.force_tol,
                    "max_iters": self.max_iters,
                    "print_interval": 0,
                    "nprint": 0,
                    "verbose": False,
                    "traj_interval": 0,
                    "output_structure": False,
                },
            )
            # Keep scaled fractional coordinates identical across ionic solves.
            opt.lat_scale = reference_scale
            opt._ionic_history = ionic_history
            current = opt.run()
            if opt.result is None or not opt.result.converged:
                raise RuntimeError("Tensile ionic relaxation did not converge")
            # Reuse the final exact-geometry evaluation and the optimizer's
            # projected force check, including partially constrained sites.
            energy, forces, stress = opt._evaluate_potential(current)
            if stress is None:
                raise ValueError("Transverse relaxation requires Cauchy stress")
            residual = (
                shear.residual(stress) if shear
                else length_stress(current.lattice, stress, trans_axes)
            ) * EV_PER_ANGSTROM_CUBED_TO_GPA
            error = float(np.max(np.abs(residual)))
            if error < self.trans_stress_tol:
                return current, energy, forces, stress
            if cycle == self.max_trans_cycles:
                break

            if shear:
                # BFGS needs gradients in a common reference configuration.
                residual = shear.gradient(q, stress) * (
                    EV_PER_ANGSTROM_CUBED_TO_GPA * current.volume / trial_struct.volume
                )

            # A coupled step may increase one stress while still moving
            # downhill. Backtrack only on a worsening overshoot.
            if (
                previous is not None
                and step @ residual > 0
                and np.linalg.norm(residual) > np.linalg.norm(previous)
            ):
                # Bisect relative to the last accepted cell, even on retries.
                ionic_history.clear()
                step *= 0.5
            else:
                # Inverse BFGS on transverse log lengths. For equivalent axes this
                # gives a scalar secant step. Keep coupling for inequivalent axes.
                limit = 0.005
                if previous is not None:
                    delta = residual - previous
                    curvature = float(step @ delta)
                    scale = np.linalg.norm(step) * np.linalg.norm(delta)
                    if curvature > 1e-8 * scale:
                        if cycle == 1 and len(delta) > 1:
                            # Scale unexplored directions by the first secant.
                            compliance = identity * (curvature / (delta @ delta))
                        left = identity - np.outer(step, delta) / curvature
                        compliance = (
                            left @ compliance @ left.T + np.outer(step, step) / curvature
                        )
                        limit = 0.015
                    else:
                        compliance = initial

                step = -compliance @ residual
                step *= limit / max(limit, np.max(np.abs(step)))
                previous = residual
                accepted = current
                if shear:
                    accepted_q = q
            current = accepted.copy()
            if shear:
                q = accepted_q + step
                current.lattice = shear.lattice(q)
            else:
                lattice = current.lattice.copy()
                lattice[trans_axes] *= np.exp(step)[:, None]
                current.lattice = lattice

        raise RuntimeError(
            "Tensile transverse relaxation did not converge: "
            f"residual={error:.6g} GPa after {self.max_trans_cycles} updates"
        )

    def _save_checkpoint(
        self, step: int, status: str, current_struct: Structure
    ) -> None:
        payload = {
            "calculation_identity": self._run_identity,
            "canvas_version": "0.1.0",
            "task_type": "shear" if self.is_shear else "tensile",
            "status": status,
            "completed_step": step,
            "total_steps": int(np.round(self.max_strain / self.strain_step)) + 1,
            "structure": sanitize_for_json(current_struct),
            "engine_state": {
                "lattice_0": self.lattice_0.tolist(),
                "l0_active": {str(k): float(v) for k, v in self.l0_active.items()},
                "l0_trans": {str(k): float(v) for k, v in self.l0_trans.items()},
                "peak_stress": float(self.peak_stress),
                "engineering_strains": self.strains_list,
                "true_strains": self.true_strains_list,
                "tensile_stresses_gpa": self.stresses_gpa_list,
                "energies": self.energies_list,
                "volumes": self.volumes_list,
                "transverse_strains": [x.tolist() for x in self.trans_strains_list],
                "history_structures": [
                    sanitize_for_json(frame) for frame in self.history_structs
                ],
                **({"stability_rows": self.stability_rows} if self.check_stability else {}),
                "rng_state": sanitize_for_json(self.rng.bit_generator.state),
            },
        }
        atomic_dump_json(payload, self.checkpoint_file)

    def _stability_data(self):
        """Write the same sampled rows on fresh and resumed runs."""
        if not self.check_stability:
            return None
        data = np.asarray(self.stability_rows, dtype=float)
        mode = self.params["stability_check"]
        grid = self.params["stability_supercell"] if mode == "phonon" else [1, 1, 1]
        np.savetxt(
            f"{self.prefix}_stability.dat", data, fmt="%.12g",
            header=(
                f"mode={mode} supercell={grid} "
                f"displacement_A={self.params['stability_displacement']} "
                f"imag_tol_THz={self.params['stability_imag_tol']}\n"
                "step strain gamma_min_eV_A2 gamma_min_THz finite_min_THz "
                "q1 q2 q3 unstable"
            ),
        )
        return data

    @classmethod
    def run_many(cls, struct, potential, directions, directory, params=None):
        """Run independent loading directions, preserving each strain history.

        One ordered TensileResult is returned per direction. Each numbered
        case carries its own checkpoint, including the stress-drop decision.
        """
        from canvas.relax.sampling import run_independent

        if isinstance(directions, str):
            directions = [directions]
        options = dict(params or {})

        def cases():
            for direction in directions:
                settings = resolve_tensile_params(
                    dict(options, deformation_mode=direction)
                )
                settings.setdefault("checkpoint_file", "checkpoint.json")
                settings.pop("output_tensile_file", None)
                settings.pop("output_tensile_plot", None)
                yield struct, settings

        return run_independent(cls, cases(), potential, directory, options)

    def run(self) -> TensileResult:
        if self.already_completed:
            result = TensileResult(
                engineering_strains=np.array(self.strains_list, dtype=float),
                true_strains=np.array(self.true_strains_list, dtype=float),
                tensile_stresses=np.array(self.stresses_gpa_list, dtype=float),
                energies=np.array(self.energies_list, dtype=float),
                volumes=np.array(self.volumes_list, dtype=float),
                transverse_strains=np.array(self.trans_strains_list, dtype=float),
                structures=self.history_structs or [self.struct],
                tensile_axis=self.axis_name,
                tensile_mode=self.tensile_mode,
                relax_transverse=self.relax_transverse,
                relax_shear=self.relax_shear,
                is_2d=(self.dimension == 2),
                c_length=self.c_vac_length,
                unwrap_positions=self.unwrap_positions,
                dimension=self.dimension,
                cross_section_area=self.cross_section_area,
                stability=self._stability_data(),
                stability_imag_tol=(
                    self.params["stability_imag_tol"] if self.check_stability else None
                ),
            )
            result.derivative_method = self.stability_method
            result.save_report(str(self.rep_file))
            result.save_dat(str(self.dat_file))
            if self._auto_plot:
                result.plot(str(self.pdf_file))
            return result

        dim_names = {1: "1D Wire/Tube", 2: "2D Monolayer/Sheet", 3: "3D Bulk"}
        stress_symbol = "tau" if self.is_shear else "sigma"
        stress_unit = (
            "N/m" if self.dimension == 2 else ("nN" if self.dimension == 1 else "GPa")
        )
        stress_label = f"{stress_symbol}_{self.axis_name} ({stress_unit})"
        mode_title = (
            f"SIMPLE SHEAR ({self.axis_name.upper()})"
            if self.is_shear
            else f"TENSILE {self.axis_name.upper()} ({self.tensile_mode.upper()})"
        )

        w = 80
        sep = "=" * w
        d_sep = "-" * w

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(
            f"  CANVAS LARGE DEFORMATION ENGINE : {mode_title}\n"
            f"  Material Class        : {dim_names[self.dimension]}\n"
            f"  Transverse Relaxation : {'Active (Poisson Contracted)' if self.relax_transverse else 'Locked (Clamped)'}\n"
            f"  Max Applied Strain    : {self.max_strain * 100.0:.1f} %\n"
            f"  Strain Increment Step : {self.strain_step * 100.0:.2f} %\n"
            f"  Checkpoint File       : {self.checkpoint_file.name}\n"
            f"{sep}\n"
        )
        sys.stdout.write(
            f"{'Step':^4} | {'Strain (%)':^10} | {'True Strain':^11} | "
            f"{stress_label:^15} | {'Energy (eV)':^14} | {'Volume (Å³)':^11}\n"
        )
        sys.stdout.write(f"{d_sep}\n")
        sys.stdout.flush()

        trans_axes = [
            ax
            for ax in (0, 1, 2)
            if ax not in self.active_axes and ax not in self.vacuum_axes
        ]

        if self.start_step == 0:
            # Perform initial zero-strain relaxation including transverse barostat equilibration
            current_struct, _, _, _ = self._relax_step(self.struct, trans_axes)
            self.lattice_0 = current_struct.lattice.copy()
            self.l0_active = {
                ax: float(np.linalg.norm(current_struct.lattice[ax]))
                for ax in self.active_axes
            }
            self.l0_trans = {
                ax: float(np.linalg.norm(current_struct.lattice[ax]))
                for ax in trans_axes
            }
            primary_ax = self.active_axes[0]
            self.l0_primary = float(np.linalg.norm(current_struct.lattice[primary_ax]))
            self.cross_section_area = current_struct.volume / max(self.l0_primary, 1e-4)

            if self.dimension == 2:
                stress_col_hdr = "Stress_2D(N/m)"
            elif self.dimension == 1:
                stress_col_hdr = "Force_1D(nN)"
            else:
                stress_col_hdr = "Stress_3D(GPa)"

            with open(self.dat_file, "w", encoding="utf-8") as f_dat:
                f_dat.write(
                    f"# {'Engineering_Strain':<18} {'True_Strain':<16} {stress_col_hdr:<18} "
                    f"{'Energy(eV)':<18} {'Volume(A^3)':<16} {'Transverse_Strain':<16}"
                    + (" Transverse_Strain_2" if self.relax_shear else "") + "\n"
                )
            traj_mode = "w"
        else:
            current_struct = self.struct
            traj_mode = "a"

        num_steps = int(np.round(self.max_strain / self.strain_step)) + 1
        traj_writer = ExtXYZWriter(
            self.xyz_file, unwrap_positions=self.unwrap_positions, mode=traj_mode
        )

        try:
            if self.unwrap_positions and self.start_step > 0:
                # Restore the writer's fractional winding state from cached
                # geometry. Use its metric MIC, including partial PBC and the
                # current row-wise cell, rather than rounding fractional axes.
                from canvas.core.geometry import minimum_image

                previous = self.history_structs[0].frac_coords.copy()
                unwrapped = previous.copy()
                for frame in self.history_structs[1:]:
                    current = frame.frac_coords.copy()
                    lattice = frame.lattice
                    delta = minimum_image(
                        (current - previous) @ lattice, lattice, frame.pbc
                    ) @ np.linalg.inv(lattice)
                    unwrapped += delta
                    previous = current
                traj_writer._prev_frac = previous
                traj_writer._unwrapped_frac = unwrapped
            min_peak = self.params["stress_drop_min_peak"]
            if min_peak is None:
                min_peak = 2.0 if self.dimension == 3 else 1.0
            drop_ratio = self.params["stress_drop_ratio"]
            for step_i in range(self.start_step, num_steps):
                strain_val = step_i * self.strain_step
                if step_i == 0:
                    relaxed_struct = current_struct.copy()
                    energy, forces, stress = self._eval_potential(relaxed_struct)
                else:
                    trial_struct = self._apply_strain_step(
                        current_struct, self.l0_active, strain_val
                    )
                    relaxed_struct, energy, forces, stress = self._relax_step(
                        trial_struct, trans_axes
                    )
                    current_struct = relaxed_struct

                if self.is_shear:
                    i, j = self.shear_plane
                    stress_gpa = float(
                        0.5
                        * (stress[i, j] + stress[j, i])
                        * EV_PER_ANGSTROM_CUBED_TO_GPA
                    )
                    actual_eng_eps = strain_val
                    actual_true_eps = float(np.arcsinh(0.5 * strain_val) * 2.0)
                else:
                    active_eps = [
                        (
                            float(np.linalg.norm(relaxed_struct.lattice[ax]))
                            - self.l0_active[ax]
                        )
                        / max(self.l0_active[ax], 1e-12)
                        for ax in self.active_axes
                    ]
                    actual_eng_eps = float(np.mean(active_eps))
                    actual_true_eps = float(
                        np.log(max(1.0 + actual_eng_eps, 1e-6))
                    )
                    # The imposed strain scales lattice rows, even in skew cells.
                    if self.relax_shear:
                        axis = relaxed_struct.lattice[self.active_axes[0]]
                        unit = axis / np.linalg.norm(axis)
                        axial = unit @ stress @ unit
                    else:
                        axial = length_stress(
                            relaxed_struct.lattice, stress, self.active_axes
                        )
                    stress_gpa = float(np.mean(axial)) * EV_PER_ANGSTROM_CUBED_TO_GPA

                stress_disp = self._to_dimensional_stress(stress_gpa)

                if self.relax_shear:
                    # Measure material line stretches perpendicular to the load.
                    frame = FreeShear(self.lattice_0, trans_axes).frame
                    deformation = np.linalg.solve(self.lattice_0, relaxed_struct.lattice)
                    curr_trans = (np.linalg.norm(frame[1:] @ deformation, axis=1) - 1).tolist()
                else:
                    curr_trans = []
                    for ax in trans_axes:
                        l_curr = float(np.linalg.norm(relaxed_struct.lattice[ax]))
                        curr_trans.append(
                            (l_curr - self.l0_trans[ax]) / max(self.l0_trans[ax], 1e-12)
                        )
                    if not curr_trans:
                        curr_trans = [0.0]

                is_last_step = step_i == num_steps - 1
                failed = (
                    self.params["stop_on_stress_drop"]
                    and self.peak_stress > min_peak
                    and stress_disp < drop_ratio * self.peak_stress
                )
                if self.check_stability and (
                    step_i % self.params["stability_interval"] == 0
                    or is_last_step or failed
                ):
                    from .stability import sample_stability

                    row = sample_stability(
                        relaxed_struct, self.potential, self.params,
                        f"{self.prefix}_stability_{step_i:05d}.json",
                        step_i, actual_eng_eps,
                    )
                    self.stability_rows.append(row)

                self.strains_list.append(actual_eng_eps)
                self.true_strains_list.append(actual_true_eps)
                self.stresses_gpa_list.append(stress_gpa)
                self.energies_list.append(float(energy))
                self.volumes_list.append(relaxed_struct.volume)
                self.trans_strains_list.append(
                    np.array(curr_trans, dtype=float)
                )
                self.history_structs.append(relaxed_struct.copy())

                with open(self.dat_file, "a", encoding="utf-8") as f_dat:
                    f_dat.write(
                        f"{actual_eng_eps:18.8e} {actual_true_eps:16.8e} {stress_disp:18.8e} "
                        f"{float(energy):18.8e} {relaxed_struct.volume:16.8e} {curr_trans[0]:16.8e}"
                        + (f" {curr_trans[1]:16.8e}" if self.relax_shear else "") + "\n"
                    )

                traj_writer.write_frame(
                    struct=relaxed_struct,
                    energy=float(energy),
                    forces=forces,
                    stress=stress,
                    step=step_i,
                    extra_properties={"strain": actual_eng_eps},
                )

                sys.stdout.write(
                    f"{step_i:4d} | {actual_eng_eps * 100.0:7.3f} % | {actual_true_eps:11.5f} | "
                    f"{stress_disp:15.4f} | {float(energy):14.6f} | {relaxed_struct.volume:11.3f}\n"
                )
                sys.stdout.flush()

                self.peak_stress = max(self.peak_stress, stress_disp)
                if failed:
                    sys.stdout.write(
                        f"\n[!] Stress-drop stopping criterion reached at strain {actual_eng_eps * 100.0:.2f}%. "
                        f"Terminating loading path.\n"
                    )
                self._save_checkpoint(
                    step_i,
                    status="completed" if is_last_step or failed else "running",
                    current_struct=relaxed_struct,
                )
                if failed:
                    break

        finally:
            traj_writer.close()

        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        result = TensileResult(
            engineering_strains=np.array(self.strains_list, dtype=float),
            true_strains=np.array(self.true_strains_list, dtype=float),
            tensile_stresses=np.array(self.stresses_gpa_list, dtype=float),
            energies=np.array(self.energies_list, dtype=float),
            volumes=np.array(self.volumes_list, dtype=float),
            transverse_strains=np.array(self.trans_strains_list, dtype=float),
            structures=self.history_structs,
            tensile_axis=self.axis_name,
            tensile_mode=self.tensile_mode,
            relax_transverse=self.relax_transverse,
            relax_shear=self.relax_shear,
            is_2d=(self.dimension == 2),
            c_length=self.c_vac_length,
            unwrap_positions=self.unwrap_positions,
            dimension=self.dimension,
            cross_section_area=self.cross_section_area,
            stability=self._stability_data(),
            stability_imag_tol=(
                self.params["stability_imag_tol"] if self.check_stability else None
            ),
        )

        # Standard automated disk serialization
        result.derivative_method = self.stability_method
        result.save_report(str(self.rep_file))
        result.save_dat(str(self.dat_file))
        if self._auto_plot:
            result.plot(str(self.pdf_file))

        sys.stdout.write(
            f"[+] Mechanical sweep completed successfully.\n"
            f"  * Numerical Data    : {self.dat_file}\n"
            f"  * Summary Report    : {self.rep_file}\n"
            f"  * Trajectory Movie  : {self.xyz_file}\n"
            "  * Property Figures  : see individual saved paths above\n"
            f"  * Checkpoint File   : {self.checkpoint_file} (Status: COMPLETED)\n\n"
        )
        sys.stdout.flush()
        return result


__all__ = ["TensileEngine"]
