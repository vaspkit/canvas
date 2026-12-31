"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.engine
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
1. Route A (Self-Consistent Quantum Ensemble Averaging):
   Iteratively samples quantum Gaussian displacement configurations, enforces
   full lattice translational symmetry across all supercell cells, and updates
   effective 2nd-order interatomic force constants (FC2) via damped mixing.
2. Route B (Variational Free-Energy Structure Relaxation Hook):
   Monitors the free-energy position gradient (-grad_R F = <f>) projected onto
   the primitive sublattice and updates internal atomic coordinates when
   `relax_positions=True`.
3. Anharmonic 3rd-Order Tensor Extraction & BTE Coupling:
   Extracts compact finite-temperature stochastic IFC3 tensors and interfaces
   seamlessly with ThreePhononScatteringEngine when `calculate_scattering=True`.
4. Strict StrictForceConstants Alignment:
   Directly consumes and serializes StrictForceConstants using the canonical
   `ifc` and `r_lattice_shifts` attributes.
5. Strict 80-Column Formatted Output:
   All standard output logs and progress audit tables are strictly constrained
   to an 80-column terminal width.
"""

from __future__ import annotations

from contextlib import ExitStack
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from canvas.anharmonic.result import AnharmonicResult
from canvas.anharmonic.scattering import ThreePhononScatteringEngine
from canvas.anharmonic.triplets import AnharmonicTripletEngine
from canvas.core.builder import StructureBuilder
from canvas.core.execution import (
    _force_worker_session,
    current_execution,
    force_evaluator,
    validate_execution_support,
)
from canvas.core.structure import Structure
from canvas.io.values import parse_bool
from canvas.phonon.displacement import DisplacementRunner
from canvas.phonon.force_constants import StrictForceConstants
from canvas.potentials.base import BasePotential
from canvas.potentials.capabilities import check_applicability
from canvas.sscha.checkpoint import IterationCheckpoint
from canvas.sscha.correlation import SupercellCorrelationMatrix
from canvas.sscha.ensemble import StochasticFCExtractor
from canvas.sscha.result import SSCHAResult
from canvas.sscha.schema import resolve_sscha_params


class SSCHAEngine:
    """
    Master execution engine for the Self-Consistent Harmonic Approximation (SSCHA).
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        fc2_0k_data: Optional[StrictForceConstants] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes the SSCHA self-consistent workflow controller.

        Parameters
        ----------
        struct : Structure
            Reference primitive crystal structure.
        potential : BasePotential
            Calculator or machine-learning interatomic potential engine.
        params : Optional[Dict[str, Any]], default=None
            Configuration dictionary containing SSCHA parameters.
        fc2_0k_data : Optional[StrictForceConstants], default=None
            Precomputed 0 K harmonic force constants to skip trial step.
        **kwargs : Any
            Dynamic keyword argument overrides.
        """
        raw_params = dict(params or {})
        raw_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_sscha_params(raw_params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(raw_params)

        self.primitive: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        check_applicability(potential, "sscha")
        self.fc2_0k_data: Optional[StrictForceConstants] = fc2_0k_data

        self.supercell_scaling: np.ndarray = np.asarray(
            self.params["supercell_matrix"], dtype=int
        )
        self.temperature_k: float = float(self.params["temperature_k"])
        self.num_samples: int = int(self.params["num_samples"])
        self.max_iters: int = int(self.params["max_iters"])
        self.alpha: float = float(self.params["mixing_alpha"])
        self.freq_tol: float = float(self.params["freq_conv_tol"])
        self.cutoff_freq_thz: float = float(self.params["cutoff_freq_thz"])
        self.init_disp_delta: float = float(self.params["init_disp_delta"])

        # Route B (Variational Coordinate Relaxation) Controls
        self.relax_positions: bool = bool(self.params["relax_positions"])
        self.lr_positions: float = float(self.params["lr_positions"])

        # High-Order Tensor Extraction & Downstream Transport Controls
        self.extract_fc3: bool = bool(self.params["extract_fc3"])
        self.asr_iters: int = int(self.params["asr_iters"])
        self.calculate_scattering: bool = bool(self.params["calculate_scattering"])
        self.qpoint_mesh: List[int] = list(self.params["qpoint_mesh"])
        self.smearing_width: float = float(self.params["smearing_width"])
        self.output_prefix: str = str(self.params["output_prefix"])

        self.rng = np.random.default_rng(int(self.params["seed"]))

        # Build initial supercell and map home-cell basis relationships
        m_mat = (
            np.diag(self.supercell_scaling)
            if self.supercell_scaling.ndim == 1
            else self.supercell_scaling
        )
        self.supercell, self.prim_indices, self.r_shifts = (
            StructureBuilder.make_supercell(self.primitive, m_mat)
        )

        # Locate home-cell reference supercell indices for compact tensor slicing
        self.ref_sc_indices: List[int] = []
        for kp in range(self.primitive.num_atoms):
            for i_sc in range(self.supercell.num_atoms):
                if self.prim_indices[i_sc] == kp and np.allclose(
                    self.r_shifts[i_sc], 0.0, atol=1e-4
                ):
                    self.ref_sc_indices.append(i_sc)
                    break

        # Precompute translational equivalence map across supercell lattice
        self._trans_map: np.ndarray = self._build_translation_map()

    @staticmethod
    def _get_fc2_array(fc_data: Any) -> np.ndarray:
        """
        Safely extracts the 2nd-order force constant numpy array from
        a StrictForceConstants container or raw ndarray.
        """
        if isinstance(fc_data, np.ndarray):
            return fc_data
        for attr in ("ifc", "force_constants", "fc2", "fc", "fc_matrix"):
            if hasattr(fc_data, attr):
                val = getattr(fc_data, attr)
                if val is not None:
                    return np.asarray(val, dtype=np.float64)
        raise AttributeError(
            f"Cannot extract force constant array from {type(fc_data).__name__}. "
            f"Available attributes: {dir(fc_data)}"
        )

    def _build_translation_map(self) -> np.ndarray:
        """
        Precomputes the index lookup matrix `trans_map[i_sc, j_sc] = j_eq` such
        that the atom pair (i_sc, j_sc) is strictly translationally equivalent
        to (ref_sc_indices[kp], j_eq) within the reference home unit cell.
        """
        num_sc = self.supercell.num_atoms
        trans_map = np.zeros((num_sc, num_sc), dtype=int)
        sc_lat = self.supercell.lattice
        inv_sc_lat = np.linalg.inv(sc_lat)
        coords = self.supercell.cartesian_coords

        for i_sc in range(num_sc):
            kp = int(self.prim_indices[i_sc])
            ref_i = self.ref_sc_indices[kp]
            for j_sc in range(num_sc):
                target_pos = coords[ref_i] + (coords[j_sc] - coords[i_sc])
                diff_frac = (coords - target_pos[None, :]) @ inv_sc_lat
                diff_frac -= np.round(diff_frac)
                dists = np.linalg.norm(diff_frac @ sc_lat, axis=1)
                trans_map[i_sc, j_sc] = int(np.argmin(dists))

        return trans_map

    def _expand_compact_fc2_to_full(self, fc2_compact: np.ndarray) -> np.ndarray:
        """
        Expand canonical compact IFC2 to (N_sc, 3, N_sc, 3) using the translation map.
        """
        num_sc = self.supercell.num_atoms

        fc2_full = np.zeros((num_sc, 3, num_sc, 3), dtype=np.float64)
        for i_sc in range(num_sc):
            kp = int(self.prim_indices[i_sc])
            for j_sc in range(num_sc):
                j_eq = int(self._trans_map[i_sc, j_sc])
                fc2_full[i_sc, :, j_sc, :] = fc2_compact[kp, :, j_eq, :]

        return fc2_full

    def _symmetrize_fc2_translations(
        self, fc2_full: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Projects stochastic force constants onto the lattice-periodic subspace
        by averaging over all supercell cells, followed by permutation symmetry
        and Acoustic Sum Rule (ASR) projection.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (fc2_full, fc2_compact) where fc2_full has shape (N_sc, 3, N_sc, 3)
            and fc2_compact has shape (N_prim, 3, N_sc, 3).
        """
        num_prim = self.primitive.num_atoms
        num_sc = self.supercell.num_atoms
        n_cells = max(1, num_sc // num_prim)

        fc2_compact = np.zeros((num_prim, 3, num_sc, 3), dtype=np.float64)
        for i_sc in range(num_sc):
            kp = int(self.prim_indices[i_sc])
            for j_sc in range(num_sc):
                j_eq = int(self._trans_map[i_sc, j_sc])
                fc2_compact[kp, :, j_eq, :] += (
                    fc2_full[i_sc, :, j_sc, :] / float(n_cells)
                )

        fc2_sym = self._expand_compact_fc2_to_full(fc2_compact)
        fc2_sym = 0.5 * (fc2_sym + np.transpose(fc2_sym, (2, 3, 0, 1)))

        # Enforce Acoustic Sum Rule (ASR)
        fc2_sym = (
            fc2_sym
            - fc2_sym.mean(axis=2, keepdims=True)
            - fc2_sym.mean(axis=0, keepdims=True)
            + fc2_sym.mean(axis=(0, 2), keepdims=True)
        )

        # Re-slice clean compact representation
        for kp, ref_i in enumerate(self.ref_sc_indices):
            fc2_compact[kp] = fc2_sym[ref_i]

        return fc2_sym, fc2_compact

    def _evaluate_ensemble_forces(self, displacements: np.ndarray) -> np.ndarray:
        """
        Evaluates potential forces across all sampled supercell configurations
        with full synchronization of internal coordinates.
        """
        n_snaps = len(displacements)
        forces = np.zeros_like(displacements)
        base_cart = np.array(
            self.supercell.cartesian_coords, dtype=np.float64, copy=True
        )
        inv_lat = np.linalg.inv(self.supercell.lattice)

        def snapshots():
            for displacement in displacements:
                snap = self.supercell.copy()
                new_cart = base_cart + displacement
                snap.cartesian_coords = new_cart
                if hasattr(snap, "cart_coords"):
                    snap.cart_coords = new_cart
                if hasattr(snap, "positions"):
                    snap.positions = new_cart
                snap.frac_coords = new_cart @ inv_lat
                yield snap

        # Antithetic pairs and their order are determined by the parent RNG.
        # Do not update the centroid or Hessian until all (N_sc,3) forces arrive.
        with force_evaluator(self.potential, self.params) as evaluate:
            results = evaluate(snapshots())
            for k in range(n_snaps):
                forces[k] = DisplacementRunner._validate_force_array(
                    next(results), self.supercell.num_atoms, f"SSCHA sample {k}"
                )

        return forces

    def _centroid_force_statistics(self, forces):
        """Return primitive mean forces and antithetic-cluster standard errors.

        Supercell copies and opposite displacements are correlated samples.
        Translation averaging is performed within each snapshot, and each
        antithetic pair is one independent cluster for uncertainty estimation.
        """
        snapshots = np.stack(
            [
                np.mean(forces[:, self.prim_indices == index], axis=1)
                for index in range(self.primitive.num_atoms)
            ],
            axis=1,
        )
        snapshots -= snapshots.mean(axis=1, keepdims=True)
        mean_force = snapshots.mean(axis=0)
        count = len(snapshots)
        half = (count + 1) // 2
        pairs = count - half
        centered = snapshots - mean_force
        clusters = centered[:pairs] + centered[half:]
        if half > pairs:
            clusters = np.concatenate([clusters, centered[pairs:half]])
        variance = np.sum(clusters**2, axis=0) / count**2
        variance *= len(clusters) / (len(clusters) - 1)
        return mean_force, np.sqrt(variance)

    def run(self) -> SSCHAResult:
        """
        Executes the self-consistent quantum ensemble averaging workflow.

        Returns
        -------
        SSCHAResult
            Container encapsulating renormalized force constants, convergence
            diagnostics, spectra, and optional BTE thermal transport results.
        """
        validate_execution_support(self.params, "sscha")
        with ExitStack() as forces:
            forces.enter_context(_force_worker_session(self.potential))
            return self._run_iterations(forces)

    def _run_iterations(self, force_session):
        """Keep the model fixed across the initial Hessian and all samples."""
        # ------------------------------------------------------------------
        # Step 0: Structural Pre-Relaxation (if auto_relax is enabled)
        # ------------------------------------------------------------------
        prefix = self.output_prefix if self.fc2_0k_data is not None else ""
        default_file = f"{prefix}_checkpoint.json" if prefix else "checkpoint.json"
        init_runner = DisplacementRunner(
            primitive=self.primitive,
            potential=self.potential,
            supercell_scaling=self.supercell_scaling.tolist(),
            disp_delta=self.init_disp_delta,
            asr_mode="simple",
            resume_calc=parse_bool(self.params.get("resume_calc", False), "resume_calc"),
            checkpoint_file=self.params.get("checkpoint_file") or default_file,
        )
        init_runner.execution_params = current_execution(self.params)
        checkpoint = IterationCheckpoint(self, init_runner)
        if self.params.get("auto_relax", False) and not checkpoint.resuming:
            sys.stdout.write(
                f">>> [SSCHAEngine] Pre-relaxing primitive cell "
                f"(force_tol={self.params.get('force_tol', 1e-4):.1e} eV/Å)...\n"
            )
            sys.stdout.flush()
            from canvas.relax.engine import RelaxEngine

            relax_engine = RelaxEngine(
                struct=self.primitive,
                potential=self.potential,
                params={
                    "force_tol": self.params.get("force_tol", 1e-4),
                    "relax_cell": self.params.get("relax_cell", False),
                    "auto_plot": self._auto_plot,
                },
            )
            rel_res = relax_engine.run()
            self.primitive = rel_res.structure.copy()

        checkpoint.prepare(self.primitive)
        if self.params.get("auto_relax", False):
            m_mat = (
                np.diag(self.supercell_scaling)
                if self.supercell_scaling.ndim == 1
                else self.supercell_scaling
            )
            self.supercell, self.prim_indices, self.r_shifts = (
                StructureBuilder.make_supercell(self.primitive, m_mat)
            )
            self.ref_sc_indices = []
            for kp in range(self.primitive.num_atoms):
                for i_sc in range(self.supercell.num_atoms):
                    if self.prim_indices[i_sc] == kp and np.allclose(
                        self.r_shifts[i_sc], 0.0, atol=1e-4
                    ):
                        self.ref_sc_indices.append(i_sc)
                        break
            self._trans_map = self._build_translation_map()

        # ------------------------------------------------------------------
        # Step 1: 0 K Trial Harmonic Initialization
        # ------------------------------------------------------------------
        if self.fc2_0k_data is None:
            sys.stdout.write(
                f">>> [SSCHAEngine] Computing 0 K trial harmonic FC2 on "
                f"{self.supercell.num_atoms}-atom supercell...\n"
            )
            sys.stdout.flush()
            init_runner.primitive = self.primitive
            if (
                "history" in checkpoint.state
                and not init_runner.checkpoint_file.is_file()
            ):
                raise ValueError("SSCHA resume requires the harmonic checkpoint")
            self.fc2_0k_data = init_runner.run()

        # Safely extract 2nd-order force constant array using canonical `ifc`
        fc2_arr_0k = self._get_fc2_array(self.fc2_0k_data)
        if not isinstance(self.fc2_0k_data, StrictForceConstants) and fc2_arr_0k.shape == (
            self.primitive.num_atoms, self.supercell.num_atoms, 3, 3
        ):
            # Unlabelled legacy input keeps its original axis convention.
            fc2_arr_0k = fc2_arr_0k.transpose(0, 2, 1, 3)
        fc2_full = self._expand_compact_fc2_to_full(fc2_arr_0k)
        fc2_full, _ = self._symmetrize_fc2_translations(fc2_full)

        corr_0k = SupercellCorrelationMatrix(
            self.supercell, fc2_full, cutoff_frequency_thz=self.cutoff_freq_thz
        )
        freqs_0k = corr_0k.frequencies_thz.copy()

        prev_freqs = freqs_0k.copy()
        last_disps: Optional[np.ndarray] = None
        last_forces: Optional[np.ndarray] = None
        last_upsilon: Optional[np.ndarray] = None
        converged = False

        history_iter: List[int] = []
        history_min_freq: List[float] = []
        history_max_freq: List[float] = []
        history_rms_dfreq: List[float] = []
        history_max_mean_force: List[float] = []
        history_force_error: List[float] = []
        history_rms_disp: List[float] = []
        histories = (
            history_iter, history_min_freq, history_max_freq, history_rms_dfreq,
            history_max_mean_force, history_force_error, history_rms_disp,
        )
        if checkpoint.restore(self, fc2_arr_0k, histories):
            fc2_full = checkpoint.arrays["fc2"]
            prev_freqs = checkpoint.arrays["frequencies"]
            force_bound = checkpoint.state["force_bound"]
            converged = checkpoint.state["converged"]
            if self.extract_fc3 and (converged or len(history_iter) == self.max_iters):
                last_disps = checkpoint.arrays["u"]
                last_forces = checkpoint.arrays["f"]
                last_upsilon = checkpoint.arrays["precision"]
            sys.stdout.write(
                f">>> [SSCHAEngine] Restored {len(history_iter)} iterations.\n"
            )

        # ------------------------------------------------------------------
        # Step 2: Self-Consistent Quantum Loop (Strict 80-Column Layout)
        # ------------------------------------------------------------------
        sys.stdout.write(
            f">>> [SSCHAEngine] Starting SSCHA loop at T = {self.temperature_k:.1f} K "
            f"({self.num_samples} snapshots/iter)...\n"
        )
        sys.stdout.write("-" * 80 + "\n")
        sys.stdout.write(
            " Iter |  Min (THz) |  Max (THz) | RMS dFreq (THz) |  RMS u (Å) | Max|<F>| (eV/Å)\n"
        )
        sys.stdout.write("-" * 80 + "\n")
        sys.stdout.flush()

        for iteration in range(len(history_iter) + 1, self.max_iters + 1):
            if converged:
                break
            corr = SupercellCorrelationMatrix(
                self.supercell, fc2_full, cutoff_frequency_thz=self.cutoff_freq_thz
            )
            disps = corr.sample_displacements(
                self.num_samples, self.temperature_k, rng=self.rng
            )
            forces = self._evaluate_ensemble_forces(disps)

            rms_disp = float(np.sqrt(np.mean(disps ** 2)))

            # Project mean force onto lattice-periodic primitive basis
            prim_mean_force, force_error = self._centroid_force_statistics(forces)
            max_mean_force = float(np.max(np.abs(prim_mean_force)))
            force_bound = float(np.max(np.abs(prim_mean_force) + 2 * force_error))

            # Optional Route B coordinate updates along -grad_R F = <f>
            centroid_moved = False
            if self.relax_positions and max_mean_force > float(
                self.params["force_tol"]
            ):
                centroid_moved = True
                d_prim_cart = self.lr_positions * prim_mean_force
                new_prim_cart = (
                    np.array(self.primitive.cartesian_coords, copy=True) + d_prim_cart
                )
                self.primitive.cartesian_coords = new_prim_cart
                if hasattr(self.primitive, "positions"):
                    self.primitive.positions = new_prim_cart
                self.primitive.frac_coords = (
                    new_prim_cart @ np.linalg.inv(self.primitive.lattice)
                )

                d_sc_cart = d_prim_cart[self.prim_indices]
                new_sc_cart = (
                    np.array(self.supercell.cartesian_coords, copy=True) + d_sc_cart
                )
                self.supercell.cartesian_coords = new_sc_cart
                if hasattr(self.supercell, "positions"):
                    self.supercell.positions = new_sc_cart
                self.supercell.frac_coords = (
                    new_sc_cart @ np.linalg.inv(self.supercell.lattice)
                )

            # The trial harmonic force has a known ensemble average. Estimate
            # only the residual update so sampling noise cannot move an exact
            # harmonic fixed point, particularly along a soft mode.
            harmonic_forces = -(disps.reshape(len(disps), -1) @ corr.fc2_2d).reshape(forces.shape)
            residual_forces = forces - harmonic_forces
            fc2_correction = StochasticFCExtractor.extract_fc2(
                disps,
                residual_forces,
                upsilon_matrix=corr.upsilon_matrix,
                use_sample_covariance=False,
            )

            # Damped mixing update
            fc2_full += self.alpha * fc2_correction
            fc2_full, _ = self._symmetrize_fc2_translations(fc2_full)

            corr_updated = SupercellCorrelationMatrix(
                self.supercell, fc2_full, cutoff_frequency_thz=self.cutoff_freq_thz
            )
            cur_freqs = corr_updated.frequencies_thz
            min_f = float(np.min(cur_freqs))
            max_f = float(np.max(cur_freqs))
            rms_df = float(np.sqrt(np.mean((cur_freqs - prev_freqs) ** 2)))

            history_iter.append(iteration)
            history_min_freq.append(min_f)
            history_max_freq.append(max_f)
            history_rms_dfreq.append(rms_df)
            history_max_mean_force.append(max_mean_force)
            history_force_error.append(float(np.max(force_error)))
            history_rms_disp.append(rms_disp)

            # Strict 80-column row: 1+4 + 3+10 + 3+10 + 3+15 + 3+10 + 3+15 = 80 chars
            sys.stdout.write(
                f" {iteration:4d} | {min_f:10.4f} | {max_f:10.4f} | "
                f"{rms_df:15.5f} | {rms_disp:10.5f} | {max_mean_force:15.4e}\n"
            )
            sys.stdout.flush()

            prev_freqs = cur_freqs.copy()
            last_disps = disps
            last_forces = forces
            last_upsilon = corr.upsilon_matrix

            converged = bool(
                iteration > 1
                and rms_df < self.freq_tol
                and np.all(corr.internal_frequencies_thz > 0.0)
                and np.all(corr_updated.internal_frequencies_thz > 0.0)
                and not centroid_moved
                and (
                    not self.relax_positions
                    or force_bound <= float(self.params["force_tol"])
                )
            )
            checkpoint.save(
                self, histories, fc2_full, prev_freqs, force_bound, converged,
                (last_disps, last_forces, last_upsilon),
            )
            if converged:
                sys.stdout.write("-" * 80 + "\n")
                sys.stdout.write(
                    f">>> [SSCHAEngine] Self-consistency converged at iteration {iteration}!\n"
                )
                sys.stdout.flush()
                break
        if not converged:
            sys.stdout.write("-" * 80 + "\n")
            sys.stdout.write(
                f">>> [SSCHAEngine] Reached maximum iterations ({self.max_iters}).\n"
            )
            sys.stdout.flush()

        # Both the mixed iterate and a restored checkpoint already contain
        # the projected Hessian used for prev_freqs. A second projection
        # changes roundoff at the translational null space. Preserve that
        # exact (Ns, 3, Ns, 3) tensor and extract only the home-cell rows.
        fc2_compact = fc2_full[self.ref_sc_indices].copy()

        # Strictly instantiate StrictForceConstants with matching canonical arguments
        renormalized_fc2_data = StrictForceConstants(
            primitive=self.primitive,
            supercell=self.supercell,
            supercell_matrix=self.supercell_scaling,
            ifc=fc2_compact,
            prim_indices=self.prim_indices,
            r_lattice_shifts=self.r_shifts,
        )

        # ------------------------------------------------------------------
        # Release worker models before any scattering workers are created.
        force_session.close()

        # Step 3: Extract Stochastic Finite-Temperature IFC3 (if enabled)
        # ------------------------------------------------------------------
        ifc3_compact = None
        if self.extract_fc3 and self.relax_positions and not converged:
            raise RuntimeError(
                "SSCHA centroid did not converge; cannot extract final IFC3"
            )
        if self.calculate_scattering and not converged:
            raise RuntimeError("SSCHA did not converge; scattering is not evaluated")
        if self.extract_fc3 and last_disps is not None and last_forces is not None:
            sys.stdout.write(
                ">>> [SSCHAEngine] Extracting finite-T stochastic IFC3 from ensemble...\n"
            )
            sys.stdout.flush()
            ifc3_raw = StochasticFCExtractor.extract_fc3_compact(
                last_disps,
                last_forces,
                fc2_full,
                self.ref_sc_indices,
                upsilon_matrix=last_upsilon,
                use_sample_covariance=False,
            )
            ifc3_compact = AnharmonicTripletEngine.enforce_third_order_asr(
                ifc3_raw,
                supercell=self.supercell,
                prim_indices=self.prim_indices,
                r_shifts=self.r_shifts,
                max_iters=self.asr_iters,
            )

        # ------------------------------------------------------------------
        # Step 4: Optional Downstream 3-Phonon BTE Thermal Transport
        # ------------------------------------------------------------------
        anh_res: Optional[AnharmonicResult] = None
        p = f"{self.output_prefix}_" if self.output_prefix else ""
        if self.calculate_scattering and ifc3_compact is not None:
            scat_engine = ThreePhononScatteringEngine(
                fc2_data=renormalized_fc2_data,
                ifc3=ifc3_compact,
                prim_indices_3rd=self.prim_indices,
                r_shifts_3rd=self.r_shifts,
                supercell_3rd=self.supercell,
                q_mesh=self.qpoint_mesh,
                temperatures=[self.temperature_k],
                smearing_width=self.smearing_width,
            )
            scat_engine._execution_params = current_execution(self.params)
            scat_data = scat_engine.run()
            anh_res = AnharmonicResult(
                primitive=self.primitive,
                supercell=self.supercell,
                supercell_matrix=self.supercell_scaling,
                prim_indices=self.prim_indices,
                r_shifts=self.r_shifts,
                ifc3=ifc3_compact,
                cutoff=0.0,
                displacement_step=0.0,
                asr_violation_before=0.0,
                asr_violation_after=0.0,
                fc2_data=renormalized_fc2_data,
                q_frac=scat_data["q_frac"],
                q_cart=scat_data["q_cart"],
                frequencies_thz=scat_data["frequencies_thz"],
                group_velocities_kms=scat_data["group_velocities_kms"],
                w_plus_thz_inv=scat_data["w_plus_thz_inv"],
                w_minus_thz_inv=scat_data["w_minus_thz_inv"],
                total_phase_space=float(scat_data["total_phase_space"]),
                temperatures=scat_data["temperatures"],
                reference_temperature=self.temperature_k,
                linewidths_thz=scat_data["linewidths_thz"],
                lifetimes_ps=scat_data["lifetimes_ps"],
                kappa_tensors=scat_data["kappa_tensors"],
            )
            if hasattr(anh_res, "save_scattering_dat"):
                anh_res.save_scattering_dat(f"{p}bte_scattering.dat")
            if self._auto_plot and hasattr(anh_res, "plot"):
                anh_res.plot(f"{p}bte_summary.pdf")

        # ------------------------------------------------------------------
        # Step 5: Encapsulation & Output Artifact Serialization
        # ------------------------------------------------------------------
        result = SSCHAResult(
            primitive=self.primitive,
            supercell=self.supercell,
            supercell_matrix=self.supercell_scaling,
            temperature_k=self.temperature_k,
            converged=converged,
            iterations_completed=len(history_iter),
            fc2_0k_data=self.fc2_0k_data,
            fc2_sscha_data=renormalized_fc2_data,
            fc2_full_sscha=fc2_full,
            ifc3_compact=ifc3_compact,
            freqs_0k_thz=freqs_0k,
            freqs_sscha_thz=prev_freqs,
            history_iter=history_iter,
            history_min_freq=history_min_freq,
            history_max_freq=history_max_freq,
            history_rms_dfreq=history_rms_dfreq,
            history_max_mean_force=history_max_mean_force,
            history_rms_disp=history_rms_disp,
            anharmonic_result=anh_res,
            seed=int(self.params["seed"]),
            pool_identity=(checkpoint.pool_identity + "/" + checkpoint.state["trial"]
                           if checkpoint.pool_identity else None),
        )

        result.save_fc2_npz(f"{p}force_constants_2nd.npz")
        if ifc3_compact is not None:
            result.save_ifc3_npz(f"{p}force_constants_3rd.npz")

        report_file = self.params.get("output_report") or f"{p}report.txt"
        plot_file = self.params.get("output_plot") or f"{p}summary.pdf"
        result.save_report(report_file)
        if self.relax_positions and history_force_error:
            with open(report_file, "a", encoding="utf-8") as report:
                report.write(
                    "\nCentroid convergence requires |mean force| + 2 SE "
                    "<= force_tol (antithetic-cluster standard error).\n"
                    f"Final maximum force SE: {history_force_error[-1]:.8g} eV/A\n"
                    f"Final componentwise force bound: {force_bound:.8g} eV/A\n"
                    "SCHA auxiliary frequencies are not a free-energy Hessian "
                    "or physical spectral frequencies.\n"
                )
        if self._auto_plot:
            result.plot(plot_file)

        return result


__all__ = ["SSCHAEngine"]
