"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.engine
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Unified NEB State-Transition Execution Engine:
   - Orchestrates path initialization (MIC Linear / IDPP with selective constraints),
     energy/force evaluation, force decomposition, and multi-replica optimization.
   - Couples external NEBForceEngine and NEBFIREOptimizer modules into a robust relaxation loop.

2. Physically Rigorous Convergence Auditing & Selective Dynamics:
   - Assesses convergence strictly using perpendicular true physical forces on regular
     images and climbing forces on the transition state.
   - Strictly zeroes out forces and velocities on frozen substrate atoms (selective_mask).

3. Fault-Tolerant Checkpoint State Machine & Automated Post-Processing:
   - Persists band trajectories, energies, forces, and optimizer velocities atomically
     to checkpoint.json, enabling instant zero-loss recovery from interruptions.
   - Automatically serializes transition state POSCARs, Extended XYZ movies, ASCII
     MEP profiles, and triggers TS vibrational frequency analysis upon convergence.

Mathematical & Physical Formulations:
=====================================
1. Residual Force Convergence Norm (ASE / CANVAS Standard):
   For regular image k:    f_norm_k = max_i || F_{k, i}^perp ||_2
   For climbing image CI:  f_norm_CI = max_i || F_{CI, i}^NEB ||_2
   Convergence condition:  max_{k in intermediates} (f_norm_k) < force_tol

2. Effective Activation Barriers:
   E_a^f = max(E_k) - E_IS
   E_a^r = max(E_k) - E_FS
   dE_rxn = E_FS - E_IS
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from canvas.core.execution import property_evaluator
from canvas.core.geometry import cell_with_pbc
from canvas.core.structure import Structure
from canvas.io.plot_config import cast_plot_value
from canvas.io.checkpoint import calculation_identity
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import (
    atomic_dump_json,
    load_checkpoint,
    reconstruct_structure,
    sanitize_for_json,
)
from canvas.neb.analysis import TSVibrationalAnalyzer
from canvas.neb.interpolator import NEBInterpolator
from canvas.neb.optimizer import NEBFIREOptimizer, NEBQuickMinOptimizer
from canvas.neb.path import NEBEndpointLoader, NEBForceEngine
from canvas.neb.plotter import NEBPlotter
from canvas.neb.result import NEBResult, format_observable
from canvas.neb.schema import CELL_DEFAULTS, resolve_neb_params
from canvas.neb.transfer import band_contract, observe, restore_band, seal_band
from canvas.potentials.capabilities import check_applicability
from canvas.relax.sampling import sample_resources


class NEBEngine:
    """
    High-performance Nudged Elastic Band transition path calculation engine supporting
    CI-NEB, IDPP interpolation, selective dynamics, optimizer switching, and CHECKPOINT recovery.
    """

    def __init__(
        self,
        struct: Structure,
        potential: Any,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self._auto_plot = cast_plot_value("auto_plot", merged_params.get("auto_plot", True))
        self.params: Dict[str, Any] = resolve_neb_params(merged_params)
        self._resources = sample_resources(self.params, potential, "neb")
        self._batch_size = self._resources["inference_batch"]
        self._image_map = None
        workers = self._resources["num_workers"]
        if workers > 1 and self.params["vibration_workers"] not in (1, workers):
            raise ValueError("vibration_workers conflicts with num_workers")

        self.cell = None
        if self.params["variable_cell"] and self.params["derivative_method"] == "autodiff":
            raise ValueError("SSNEB requires generalized cell derivatives")
        if not self.params["variable_cell"]:
            # Keep solid-state parameters out of fixed-cell fingerprints.
            for key in CELL_DEFAULTS:
                self.params.pop(key, None)

        final_struct_obj = self.params.get("final_structure", None)
        if final_struct_obj is None:
            raise ValueError("[NEBEngine] Missing required parameter 'final_structure'.")

        self.potential: Any = potential
        self._risk = getattr(potential, "_deployment_monitor", None)
        if "risk_action" in self.params:
            from canvas.validation.monitor import RiskMonitor

            self._risk = RiskMonitor(potential, self.params, "neb")
        if self._resources["num_workers"] > 1 and not callable(
            getattr(potential, "compute", None)
        ):
            raise ValueError("NEB image workers require potential.compute")
        check_applicability(potential, "neb")
        self.use_mic: bool = bool(self.params["use_mic"])

        # 1. Align, apply AtomSelector/selective_mask, and unwrap endpoints under MIC
        self.initial_structure, self.final_structure = NEBEndpointLoader.load_and_unwrap(
            initial_input=struct,
            final_input=final_struct_obj,
            use_mic=self.use_mic,
            params=self.params,
        )

        if self.params.get("variable_cell"):
            from .cell import BandCell

            self.cell = BandCell(self.initial_structure, self.final_structure, self.params)
            self.band_coordinates = None

        self.n_images: int = int(self.params["n_images"])
        self.spring_k: float = float(self.params["spring_constant"])
        self.climbing_image: bool = bool(self.params["climb_image"])
        self.climb_force_threshold: float = float(self.params["climb_threshold"])
        self.climb_min_iters: int = int(self.params["climb_min_iters"])
        self.force_tol: float = float(self.params["force_tol"])
        self.max_iters: int = int(self.params["max_iters"])
        self.max_step: float = float(self.params["max_step"])
        self.interp_method: str = str(self.params["interp_method"])
        self.optimizer_type: str = str(self.params["optimizer_type"])
        self.output_prefix: str = str(self.params["output_prefix"])
        self.print_interval: int = int(self.params["print_interval"])
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.run_vibrational: bool = bool(self.params["run_vibrational"])

        # Output paths
        prefix = self.output_prefix.strip()
        custom_rep = self.params.get("output_report")
        custom_plt = self.params.get("output_plot")
        self.dat_file = Path(f"{prefix}_mep.dat")
        self.rep_file = Path(custom_rep or f"{prefix}_report.txt")
        self.xyz_file = Path(f"{prefix}_trajectory.extxyz")
        self.pdf_file = Path(custom_plt or f"{prefix}_mep.pdf")
        self.summary_file = Path(f"{prefix}_summary.pdf")
        self.ts_poscar_file = Path(f"{prefix}_ts_poscar.vasp")
        self.checkpoint_file = Path(self.params.get("checkpoint_file", "checkpoint.json"))

        # 2. Instantiate decoupled Force Engine and Optimizer
        self.force_engine = NEBForceEngine(
            spring_constant=self.spring_k,
            climbing_image=self.climbing_image,
            adaptive_springs=bool(self.params["adaptive_springs"]),
            k_min=float(self.params["spring_k_min"]),
            k_max=float(self.params["spring_k_max"]),
        )

        self.insertions = []
        self._reset_optimizer()

        # Discretized path state storage
        self.start_step: int = 1
        self._fixed_coordinates = None
        self.all_structures: List[Structure] = []
        self.energies: np.ndarray = np.zeros(self.n_images + 2, dtype=np.float64)
        self.true_forces: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images + 2)
        ]
        self.perp_forces: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images)
        ]
        self.projected_forces: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images)
        ]
        self.tangents: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images)
        ]
        self.climbing_index: int = -1

        # Preserve the original fingerprint when all new options are inactive.
        from .schema import AUTO_SPECS, PREPARATION_SPECS

        self._paused_audit = False
        identity_params = self.params.copy()
        if self._risk:
            identity_params = self._risk.checkpoint_settings(self.params, potential)
        for spec in PREPARATION_SPECS + AUTO_SPECS:
            if identity_params[spec.name] == spec.default:
                identity_params.pop(spec.name)
        self._run_identity = calculation_identity(
            [self.initial_structure, self.final_structure],
            self.potential,
            identity_params,
            type(self).__name__,
        )

        self._transfer_contract = band_contract(self, struct)
        self._transfer_counts = {"held": 0, "evaluations": 0}
        self._transfer_rebuild = False
        self._transfer_terminal = False
        self.preparation = {}
        if "auto" in (self.params["atom_mapping"], self.params["cell_mapping"]):
            self.preparation["mapping"] = self.final_structure.info["neb_mapping"]

        # 3. Checkpoint state machine resolution
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if self.resume_calc else self.checkpoint_file
        )
        if self._risk and not self.resume_calc and checkpoint_path.is_file():
            raise FileExistsError(f"Protected checkpoint: {checkpoint_path}. Use --resume")
        if self.resume_calc and self._risk and not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if self._risk and (not ckpt or ckpt.get("task_type") != "neb"):
                raise ValueError("Expected a valid NEB checkpoint for risk recovery")
            if ckpt and ckpt.get("status") == "risk_paused":
                from canvas.workflow.artifacts import digest

                if ckpt.pop("risk_sha256", None) != digest(ckpt):
                    raise ValueError("Corrupt paused NEB checkpoint")
            if ckpt:
                ckpt = restore_band(self, ckpt, identity_params)
            if ckpt and ckpt.get("task_type") == "neb":
                self.preparation.update(ckpt.get("preparation", {}))
                if self.params["auto_relax"]:
                    self.initial_structure, self.final_structure = [
                        reconstruct_structure(s) for s in ckpt["relaxed_endpoints"]
                    ]
                    if self.cell:
                        self.cell = BandCell(
                            self.initial_structure, self.final_structure, self.params
                        )
                comp_step = int(ckpt.get("completed_step", 0))
                self.start_step = comp_step + 1
                self._paused_audit = ckpt.get("status") == "risk_paused"
                st_state = ckpt.get("engine_state", {})

                raw_structs = ckpt.get("path_structures", [])
                if self.params["auto_neb"]:
                    self.insertions = ckpt["insertions"]
                    self.n_images += len(self.insertions)
                    if (self.n_images > self.params["max_images"]
                            or len(raw_structs) != self.n_images + 2
                            or len(st_state["energies"]) != len(raw_structs)
                            or len(st_state["true_forces"]) != len(raw_structs)):
                        raise ValueError("Invalid AutoNEB checkpoint")
                    self._reset_optimizer()
                if raw_structs and len(raw_structs) == self.n_images + 2:
                    self.all_structures = [reconstruct_structure(s) for s in raw_structs]
                else:
                    self.all_structures = []

                if "energies" in st_state:
                    self.energies = np.array(st_state["energies"], dtype=np.float64)
                if "true_forces" in st_state:
                    self.true_forces = [np.array(f, dtype=np.float64) for f in st_state["true_forces"]]
                if "climbing_index" in st_state:
                    self.climbing_index = int(st_state["climbing_index"])

                if self.params["multi_ci"] and ckpt.get("stationary_indices"):
                    from .multici import bind_segments

                    bind_segments(self, ckpt["stationary_indices"])
                optimizer_state = st_state.get("optimizer_state", {})
                if self.cell:
                    # Reevaluate the saved image set before its next optimizer step.
                    self.start_step = comp_step
                    self.band_coordinates = np.asarray(st_state["band_coordinates"])
                    shape = (self.n_images + 2, *self.cell.start.shape)
                    if (self.band_coordinates.shape != shape
                            or not np.isfinite(self.band_coordinates).all()
                            or not np.array_equal(self.band_coordinates[0], self.cell.start)
                            or not np.array_equal(self.band_coordinates[-1], self.cell.end)
                            or np.shape(optimizer_state.get("velocities"))
                            != self.optimizer.velocities.shape):
                        raise ValueError("Invalid SSNEB checkpoint")
                elif "cartesian_coordinates" in st_state:
                    saved = np.asarray(st_state["cartesian_coordinates"], dtype=float)
                    images = np.asarray([s.cartesian_coords for s in self.all_structures])
                    if (not self.all_structures or saved.shape != images.shape
                            or not np.isfinite(saved).all()
                            or not np.allclose(saved, images, rtol=1e-12, atol=1e-12)):
                        raise ValueError("Invalid Cartesian NEB checkpoint coordinates")
                    self._fixed_coordinates = list(saved)
                if optimizer_state:
                    self.optimizer.load_state_dict(optimizer_state)

                sys.stdout.write(
                    f"\n>>> [NEBEngine] Resuming calculation from iteration {self.start_step} "
                    f"(Checkpoint: '{self.checkpoint_file.name}').\n"
                )
                sys.stdout.flush()

    def _reset_optimizer(self):
        opt_cls = NEBQuickMinOptimizer if self.optimizer_type == "quickmin" else NEBFIREOptimizer
        extra = {}
        if self.optimizer_type in ("fire2", "lbfgs"):
            from .projected import ProjectedOptimizer

            opt_cls = ProjectedOptimizer
            extra["optimizer_type"] = self.optimizer_type
        self.optimizer = opt_cls(
            **extra,
            n_images=self.n_images,
            num_atoms=self.initial_structure.num_atoms + (2 if self.cell else 0),
            dt_init=float(self.params["dt_init"]),
            dt_max=float(self.params["dt_max"]),
            dt_min=float(self.params["dt_min"]),
            max_step=self.max_step,
        )

    def _evaluate_structure(self, structure: Structure) -> Tuple[float, np.ndarray]:
        """
        Evaluates potential energy and Cartesian atomic forces for an image,
        strictly zeroing out forces on frozen degrees of freedom (selective_mask).
        """
        f: np.ndarray
        e: float

        if hasattr(self.potential, "compute"):
            res = self.potential.compute(structure)
            if isinstance(res, (tuple, list)):
                e = float(res[0])
                f = np.asarray(res[1], dtype=np.float64)
            else:
                e = float(res.energy)
                f = np.asarray(res.forces, dtype=np.float64)
        elif hasattr(self.potential, "get_potential_energy") and hasattr(self.potential, "get_forces"):
            e = float(self.potential.get_potential_energy(structure))
            f = np.asarray(self.potential.get_forces(structure), dtype=np.float64)
        else:
            raise NotImplementedError("[NEBEngine] Potential adapter must expose .compute(struct).")

        if structure.selective_mask is not None:
            f = np.where(structure.selective_mask, f, 0.0)

        return e, f

    def _intermediate_images(self):
        """Build interior replicas before checking contacts and evaluating the band."""
        return NEBInterpolator.interpolate(
            initial=self.initial_structure,
            final=self.final_structure,
            n_images=self.n_images,
            method=self.interp_method,
            use_mic=self.use_mic,
            max_iters=int(self.params.get("idpp_max_iters", 300)),
            tol=float(self.params.get("idpp_tol", 1e-4)),
            step_size=float(self.params.get("idpp_step_size", 0.05)),
        )

    def _initialize_path(self) -> None:
        """Generates initial path replicas via MIC-compliant linear or IDPP interpolation."""
        if self.all_structures and len(self.all_structures) == self.n_images + 2:
            print(">>> [NEBEngine] Restored path structures from checkpoint. Skipping interpolation.")
            return

        print(f">>> [NEBEngine] Generating {self.n_images} intermediate replicas via '{self.interp_method}'...")
        mask = self.initial_structure.selective_mask
        intermediates = self._intermediate_images()

        for st in intermediates:
            if mask is not None and st.selective_mask is None:
                st.selective_mask = mask.copy()

        self.all_structures = [self.initial_structure] + intermediates + [self.final_structure]

        if self.params["check_initial_path"]:
            from .validation import check_path

            self.preparation["contacts_A"] = check_path(
                self.all_structures, self.params["min_distance_ratio"]
            )

        print(">>> [NEBEngine] Evaluating stationary endpoint ground states...")
        e_is, f_is = self._evaluate_structure(self.all_structures[0])
        e_fs, f_fs = self._evaluate_structure(self.all_structures[-1])

        self.energies[0] = e_is
        self.true_forces[0] = f_is
        self.energies[-1] = e_fs
        self.true_forces[-1] = f_fs

        self._evaluate_interior()

    def _evaluate_interior(self, active=None):
        """Evaluate independent replicas before advancing any path coordinates."""
        ids = np.arange(self.n_images) if active is None else active
        observe(self, ids)
        indices = np.asarray(ids, dtype=int) + 1
        cells = [self.all_structures[k] for k in indices]
        if (self._resources["num_workers"] == 1 and self._batch_size == 1
                and self._resources["parallel_backend"] != "mpi"):
            values = [self._evaluate_structure(cell) for cell in cells]
        else:
            values = self._evaluate_images(cells)
        for k, result in zip(indices, values):
            if not isinstance(result, (tuple, list)):
                result = (result.energy, result.forces)
            force = np.asarray(result[1], dtype=float)
            if (
                force.shape != (len(self.all_structures[k]), 3)
                or not np.isfinite(force).all()
                or not np.isfinite(result[0])
            ):
                raise ValueError(f"Invalid energy or forces for NEB image {k}")
            mask = self.all_structures[k].selective_mask
            self.energies[k] = float(result[0])
            self.true_forces[k] = (
                np.where(mask, force, 0.0) if mask is not None else force
            )

    def _evaluate_images(self, cells):
        """Collect every active E/F[/stress] row before updating path state."""
        if self._image_map is not None:
            return list(self._image_map(cells))
        with property_evaluator(
            self.potential, dict(self._resources, inference_batch=self._batch_size),
            compute_stress=bool(self.cell),
        ) as evaluate:
            return list(evaluate(cells))

    def _compute_reaction_coordinates(self) -> np.ndarray:
        """Computes cumulative Cartesian reaction path distance across images under MIC."""
        coords = np.zeros(len(self.all_structures), dtype=np.float64)
        lat = (
            cell_with_pbc(self.initial_structure.lattice, self.initial_structure.pbc)
            if self.use_mic
            else None
        )
        inv_lat = np.linalg.inv(lat) if lat is not None else None
        mask = self.initial_structure.selective_mask

        for i in range(1, len(self.all_structures)):
            dr = NEBForceEngine._mic_displacement(
                self.all_structures[i].cartesian_coords,
                self.all_structures[i - 1].cartesian_coords,
                lat,
                inv_lat,
                mask,
            )
            step_dist = float(np.sqrt(np.sum(dr ** 2)))
            coords[i] = coords[i - 1] + step_dist
        return coords

    def _save_checkpoint(self, step: int, status: str) -> None:
        """Saves current calculation state atomically to checkpoint.json."""
        payload = {
            "calculation_identity": self._run_identity,
            "canvas_version": "0.1.0",
            "task_type": "neb",
            "status": status,
            "completed_step": step,
            "total_steps": self.max_iters,
            "path_structures": [sanitize_for_json(st) for st in self.all_structures],
            "engine_state": {
                "energies": self.energies.tolist(),
                "true_forces": [f.tolist() for f in self.true_forces],
                "climbing_index": int(self.climbing_index),
                "optimizer_state": self.optimizer.state_dict(),
            },
        }
        if self.params["auto_neb"]:
            payload["insertions"] = self.insertions
            if self.n_images < self.params["max_images"]:
                payload["status"] = "running"
        if self.params["multi_ci"]:
            peaks = self.force_engine.climbers
            if peaks:
                payload["stationary_indices"] = sorted(
                    (*peaks, *self.force_engine.basins)
                )
            else:
                payload["status"] = "running"
        if self.preparation:
            payload["preparation"] = self.preparation
        if self.params["auto_relax"]:
            payload["relaxed_endpoints"] = [
                sanitize_for_json(s)
                for s in (self.initial_structure, self.final_structure)
            ]
        if self.cell:
            payload["engine_state"]["band_coordinates"] = self.band_coordinates.tolist()
        elif self._fixed_coordinates is not None:
            # The optimizer advances X[image, atom, axis] in Angstrom.
            # A fractional round trip X @ inv(L) @ L loses low bits that
            # affect subsequent quasi-Newton curvature updates.
            payload["engine_state"]["cartesian_coordinates"] = [
                x.tolist() for x in self._fixed_coordinates
            ]
        if status == "risk_paused":
            payload["status"] = status
        seal_band(self, payload)
        if status == "risk_paused":
            from canvas.workflow.artifacts import digest

            payload["risk_sha256"] = digest(sanitize_for_json(payload))
        atomic_dump_json(payload, self.checkpoint_file)

    def _monitor_band(self, iteration, completed):
        """Save the evaluated band and velocities before any optimizer update."""
        if self._risk is None:
            return
        from canvas.validation.monitor import RiskPause

        try:
            for i, image in enumerate(self.all_structures):
                self._risk.observe(image, iteration, image_index=i,
                                   variable_cell=self.cell is not None,
                                   energy_ev=float(self.energies[i]))
        except RiskPause:
            self._save_checkpoint(completed, "risk_paused")
            raise

    def _audit_path(self, coords, lattice, mask, iteration):
        """Project the current path and measure its physical convergence force."""
        _, unclimbed, _ = self.force_engine.project_forces(
            coords, self.energies, self.true_forces, climbing_active=False,
            lattice=lattice, selective_mask=mask,
        )
        max_perp = max(float(np.max(np.linalg.norm(force, axis=1))) for force in unclimbed)
        climbing = self.climbing_image and (
            max_perp < self.climb_force_threshold or iteration > self.climb_min_iters
        )
        if self.params["auto_neb"] and climbing:
            i = int(np.argmax(self.energies[1:-1])) + 1
            climbing = self.energies[i] >= max(self.energies[i-1], self.energies[i+1])
        if self.params["multi_ci"]:
            climbing = bool(self.force_engine.climbers)
        self.projected_forces, self.perp_forces, self.climbing_index = (
            self.force_engine.project_forces(
                coords, self.energies, self.true_forces, climbing_active=climbing,
                lattice=lattice, selective_mask=mask,
            )
        )
        self.tangents = self.force_engine.evaluate_tangents(
            coords, self.energies, lattice=lattice, selective_mask=mask,
        )
        residual = max(
            float(np.max(np.linalg.norm(
                self.projected_forces[i]
                if climbing and i + 1 == self.climbing_index else force,
                axis=1,
            )))
            for i, force in enumerate(self.perp_forces)
        )
        if self.params["auto_neb"] or self.params["multi_ci"]:
            # The perpendicular residual alone cannot equilibrate split springs.
            residual = max(float(np.linalg.norm(f, axis=1).max())
                           for f in self.projected_forces)
            if self.climbing_image and not climbing:
                residual = float("inf")
        return climbing, residual

    def run(self) -> NEBResult:
        """
        Executes the iterative NEB path optimization cycle using FIRE or QuickMin dynamics.
        """
        # A run owns one bounded evaluator across all optimizer and insertion
        # steps. A failed image leaves no partially committed band checkpoint.
        with property_evaluator(
            self.potential, dict(self._resources, inference_batch=self._batch_size),
            compute_stress=bool(self.cell),
        ) as evaluate:
            self._image_map = evaluate
            try:
                return self._run_path()
            finally:
                self._image_map = None

    def _run_path(self) -> NEBResult:
        """Perform all dependent band updates on the coordinating process."""
        if not self.all_structures:
            from .validation import check_endpoints, relax_endpoint

            if self.params["auto_relax"]:
                relaxed = [
                    relax_endpoint(s, self.potential, self.params)
                    for s in (self.initial_structure, self.final_structure)
                ]
                self.initial_structure, self.final_structure = relaxed
                if self.cell:
                    from .cell import BandCell

                    self.cell = BandCell(*relaxed, self.params)
                self.preparation["relaxed"] = True
            if self.params["check_endpoints"] or self.params["auto_relax"]:
                check_endpoints(self)
                self.preparation["stationary_endpoints"] = True

        if self.params["auto_neb"]:
            from .autoneb import configure_stage, insert_image

            configure_stage(self)
        multi = self.params["multi_ci"]
        if multi or self.params["downhill_check"]:
            from .multici import begin_refinement, finish_refinement

        while True:
            if multi:
                self.climbing_image = bool(self.force_engine.climbers)
            if self.cell:
                from .ssneb import run_band

                result = run_band(self)
            else:
                result = self._run_fixed()
            if not result.is_converged:
                break
            if self.params["auto_neb"] and self.n_images < self.params["max_images"]:
                insert_image(self, result)
                continue
            if multi and not self.force_engine.climbers:
                begin_refinement(self, result)
                continue
            break

        if self.params["auto_neb"]:
            result.insertions = list(self.insertions)
            result.saddle_candidates = result.find_saddles(
                self.params["saddle_prominence"]
            )
        if multi:
            finish_refinement(self, result)
            if self.params["check_saddle"]:
                result.saddle_check = result.multi_ci
        elif self.params["downhill_check"]:
            finish_refinement(self, result)
        self._write_output_files(result)
        return result

    def _run_fixed(self) -> NEBResult:
        start_time = time.time()
        self._initialize_path()
        # Older checkpoints contain only the materialized structures.
        coords_list = self._fixed_coordinates
        if coords_list is None:
            coords_list = [s.cartesian_coords.copy() for s in self.all_structures]
        self._fixed_coordinates = coords_list
        lat = (
            cell_with_pbc(self.initial_structure.lattice, self.initial_structure.pbc)
            if self.use_mic
            else None
        )
        mask = self.initial_structure.selective_mask

        w = 80
        sep = "=" * w
        d_sep = "-" * w

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(
            f"  CANVAS CLIMBING IMAGE NUDGED ELASTIC BAND (CI-NEB) ENGINE\n"
            f"  Intermediate Images   : {self.n_images} (Total Chain: {self.n_images + 2})\n"
            f"  Climbing Image (CI)   : {self.climbing_image} (Threshold: {self.climb_force_threshold} eV/Å, Warmup: {self.climb_min_iters})\n"
            f"  Spring Constant (k)   : {self.spring_k:.2f} eV/Å² (Adaptive: {self.params['adaptive_springs']})\n"
            f"  Convergence Threshold : {self.force_tol:.4f} eV/Å (Evaluated on physical F_perp / F_CI)\n"
            f"  Displacement Cap      : {self.max_step:.3f} Å/step\n"
            f"  Optimizer Algorithm   : {self.optimizer_type.upper()}\n"
            f"  Checkpoint File       : {self.checkpoint_file.name}\n"
        )
        sys.stdout.write(f"{sep}\n")
        sys.stdout.write(
            f" {'Iter':>5} | {'Max |F_conv|':^16} | {'E_TS (eV)':^14} | "
            f"{'Barrier (eV)':^15} | {'CI':^5} | {'dt (fs)':^7}\n"
        )
        sys.stdout.write(f"{d_sep}\n")
        sys.stdout.flush()

        last_iteration = self.start_step - 1
        is_converged = False
        if last_iteration and not self._paused_audit:
            _, residual = self._audit_path(coords_list, lat, mask, last_iteration)
            is_converged = residual < self.force_tol
            if self._transfer_terminal and not is_converged:
                raise ValueError("Stored band is no longer converged")

        for iteration in range(self.start_step, self.max_iters + 1):
            if is_converged:
                break
            self._monitor_band(iteration, iteration - 1)
            last_iteration = iteration
            climbing_active, max_conv_f = self._audit_path(coords_list, lat, mask, iteration)

            e_ts = float(self.energies[self.climbing_index])
            barrier = float(max(0.0, e_ts - self.energies[0]))
            ci_str = f"#{self.climbing_index}" if climbing_active else "OFF"
            dt_curr = float(getattr(self.optimizer.solver, "dt", 0.0))

            if iteration % self.print_interval == 0 or iteration == 1 or max_conv_f < self.force_tol:
                sys.stdout.write(
                    f" {iteration:5d} | {max_conv_f:16.5e} | {e_ts:14.5f} | "
                    f"{format_observable(barrier, 15, 5)} | {ci_str:^5} | {dt_curr:7.3f}\n"
                )
                sys.stdout.flush()

            # Check convergence exit
            if max_conv_f < self.force_tol:
                is_converged = True
                sys.stdout.write(
                    f"{d_sep}\n"
                    f"  STATUS: CONVERGED TO MINIMUM ENERGY PATH WITHIN FORCE TOLERANCE ({max_conv_f:.5e} < {self.force_tol})\n"
                )
                sys.stdout.flush()
                break

            # 5. Advance kinematics with MaxStep displacement limits and selective pinning
            from .dyneb import advance

            coords_list, active = advance(self, coords_list, self.projected_forces, mask)

            self._fixed_coordinates = coords_list

            # 6. Update structures and evaluate new potential energies and true forces
            for k in range(1, self.n_images + 1):
                self.all_structures[k].cartesian_coords = coords_list[k].copy()
                if mask is not None:
                    self.all_structures[k].selective_mask = mask.copy()
            self._evaluate_interior(active)

            # Periodic checkpoint dump
            if iteration % 10 == 0:
                self._save_checkpoint(iteration, status="running")

        # A budget-limited last step can update the actual path. Recompute the
        # projected forces at that final geometry, including on replay.
        if not is_converged:
            self._monitor_band(max(1, last_iteration), last_iteration)
        climbing_active, final_max_force = self._audit_path(
            coords_list, lat, mask, max(1, last_iteration),
        )
        is_converged = final_max_force < self.force_tol

        total_time = float(time.time() - start_time)
        if not is_converged:
            sys.stdout.write(
                f"{d_sep}\n"
                f"  STATUS: MAXIMUM ITERATION LIMIT REACHED WITHOUT FULL CONVERGENCE "
                f"(Final max |F| = {final_max_force:.5e} eV/Å)\n"
            )
            sys.stdout.flush()

        sys.stdout.write(
            f"  Total Wall Time        : {total_time:.2f} s\n"
            f"  Final Force Norm (max) : {final_max_force:.5e} eV/Å\n"
            f"{sep}\n\n"
        )
        sys.stdout.flush()

        # Compile final results container
        rxn_coords = self._compute_reaction_coordinates()
        forward_barrier = float(np.max(self.energies) - self.energies[0])
        reverse_barrier = float(np.max(self.energies) - self.energies[-1])
        reaction_energy = float(self.energies[-1] - self.energies[0])

        result = NEBResult(
            path_structures=self.all_structures,
            reaction_coordinates=rxn_coords,
            energies=self.energies.copy(),
            projected_forces=self.projected_forces.copy(),
            true_forces=self.true_forces.copy(),
            perp_forces=self.perp_forces.copy(),
            tangents=self.tangents.copy(),
            climbing_index=int(self.climbing_index),
            climbing_active=bool(climbing_active),
            forward_barrier=forward_barrier,
            reverse_barrier=reverse_barrier,
            reaction_energy=reaction_energy,
            fmax=self.force_tol,
            is_converged=bool(is_converged),
        )

        self._save_checkpoint(last_iteration, status="completed" if is_converged else "running")
        # An insertion or new climbing stage starts from its own path.
        self._fixed_coordinates = None
        return result

    def _write_output_files(self, result: NEBResult) -> None:
        """Serializes output deliverables: TS POSCAR, ExtXYZ trajectory, MEP table, report, and plots."""
        prefix = self.output_prefix.strip()

        if self.preparation:
            result.preparation = self.preparation.copy()
        if result.multi_ci is not None:
            atomic_dump_json(result.multi_ci, Path(f"{prefix}_segments.json"))
        if result.insertions is not None:
            atomic_dump_json({
                "profile": "H" if self.cell else "E",
                "converged": result.is_converged,
                "target_interior": self.params["max_images"],
                "saddle_prominence_eV": self.params["saddle_prominence"],
                "insertions": result.insertions,
                "candidates": result.saddle_candidates,
            }, Path(f"{prefix}_autoneb.json"))
        if result.saddle_check is not None:
            atomic_dump_json(result.saddle_check, Path(f"{prefix}_curvature.json"))

        # 1. Transition State POSCAR
        result.save_transition_state_poscar(filename=str(self.ts_poscar_file))

        # 2. Animation Trajectory
        result.save_trajectory(filename=str(self.xyz_file))

        # 3. ASCII MEP Profile Data Table
        result.save_dat(filename=str(self.dat_file))

        # 4. Formatted Diagnostic Text Report
        result.save_report(filename=str(self.rep_file))

        if self.cell:
            unit = result.cell_residual_unit
            np.savetxt(
                f"{prefix}_cell.dat",
                np.column_stack((
                    result.reaction_coordinates, result.volumes, result.enthalpies,
                    np.r_[np.nan, result.cell_residuals, np.nan],
                    result.stresses.reshape(-1, 9),
                )),
                header=f"s_A V_A3 H_eV projected_residual_{unit} "
                       "stress_eV_A3[xx xy xz yx yy yz zx zy zz]",
            )

        # 5. Optional Vibrational Analysis
        if self.run_vibrational and result.is_converged:
            sys.stdout.write("\n>>> [NEBEngine] Triggering post-transition-state vibrational analysis...\n")
            sys.stdout.flush()
            analyzer = TSVibrationalAnalyzer(
                potential=self.potential,
                step_size=float(self.params["vib_step_size"]),
                freq_cutoff_thz=float(self.params["freq_cutoff_thz"]),
                params=self.params,
            )
            analyzer.analyze_transition_state(
                neb_result=result,
                temperatures=np.linspace(300.0, 1000.0, 8),
                output_prefix=prefix,
            )

        # 6. Publication Graphics
        if not self._auto_plot:
            return
        try:
            plotter = NEBPlotter(result)
            plotter.plot_mep(
                filename=str(self.pdf_file),
                spline_method=str(self.params["spline_method"]),
            )
            plotter.plot_summary(
                filename=str(self.summary_file),
                spline_method=str(self.params["spline_method"]),
            )
        except Exception as e:
            sys.stderr.write(f"[!] [NEBEngine] Auto-plotting skipped due to error: {e}\n")
            sys.stderr.flush()


__all__ = ["NEBEngine"]
