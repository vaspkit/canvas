"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.unfolding.engine
Author: CANVAS Core Development Team

ARCHITECTURAL GUARD:
    This module constitutes the core execution engine for the CANVAS Phonon Band
    Unfolding and Effective Band Structure (EBS) suite. In accordance with strict
    CANVAS software architecture invariants, the classes, methods, data flows,
    and mathematical pipeline steps defined herein must remain intact without
    truncation, renaming, or operational degradation in future iterations.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.integrate import trapezoid

from canvas.constants import HBAR_PLANCK_EV_PER_THZ
from canvas.core import _native
from canvas.core.execution import current_execution
from canvas.core.selector import AtomGroup, AtomSelector
from canvas.core.structure import Structure
from canvas.phonon.dos import PhononDosIntegrator
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.schema import determine_qmesh
from canvas.phonon.tetrahedron import mesh_dos
from canvas.unfolding.dynmat import SupercellDynamicalMatrixSolver
from canvas.unfolding.mapper import UnfoldingMapper
from canvas.unfolding.mesh import _sample_mesh
from canvas.unfolding.modes import _connect, _groups
from canvas.unfolding.projector import UnfoldingProjector
from canvas.unfolding.result import UnfoldingResult
from canvas.unfolding.schema import (
    UNFOLDING_ALIASES, resolve_unfolding_params, restore_legacy_unfolding_matrix,
)
from canvas.unfolding.verification import UnfoldingVerificationSuite


class PhononUnfoldingEngine:
    """
    Master orchestrator for the phonon band unfolding workflow with real-time
    telemetry, step-by-step progress logging, automated physical verification,
    and 3D Brillouin-zone vibrational DOS/PDOS integration.
    """

    def __init__(
        self,
        fc_data: StrictForceConstants,
        params: Optional[Dict[str, Any]] = None,
        reference_primitive: Optional[Structure] = None,
    ) -> None:
        """
        Initializes the phonon unfolding and Brillouin-zone DOS engine.

        Args:
            fc_data (StrictForceConstants): Second-order force constants container.
            params (Optional[Dict[str, Any]]): User configuration dictionary.
            reference_primitive: Ideal host primitive for an intact periodic
                defect IFC container. Keep fc_data.primitive as the actual defect
                motif and fc_data.supercell as its displacement sampling cell.
                The host-to-defect expansion is inferred from their lattices.
        """
        self.fc = fc_data
        self.params = resolve_unfolding_params(params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(params)
        sources = getattr(params, "sources", {})
        explicit = {
            UNFOLDING_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
            for key in params or {}
            if sources.get(f"unfolding.{key}") != "schema default"
        }
        self._report_mode_groups = bool(
            self.params.get("sort_bands") or "degen_tol" in explicit
        )
        self._automatic_kpath = "auto_kpath" in explicit and self.params["auto_kpath"]
        self._generated_qpath = None
        self.output_prefix = str(self.params.get("output_prefix", "CANVAS"))

        self.qpath_spacing = float(self.params.get("qpath_spacing", 0.015))
        self.num_omega = int(self.params.get("omega_points", 500))
        self.smearing = float(self.params.get("smear_width", 0.15))
        self.herm_tol = float(self.params.get("herm_tol", 1e-4))
        self.weight_threshold = float(self.params.get("weight_tol", 0.05))
        self.symprec = float(self.params.get("symmetry_prec", 1e-3))
        self.defect_tol = float(self.params.get("defect_tol", 0.75))
        self.enforce_asr = bool(self.params.get("enforce_asr", True))
        self.verify = bool(self.params.get("verify", True))

        # 3D Brillouin-zone DOS integration parameters
        self.calculate_dos = bool(self.params.get("calculate_dos", True))
        raw_mesh = self.params.get("qpoint_mesh", [12, 12, 12])
        if isinstance(raw_mesh, (list, tuple, np.ndarray)) and len(raw_mesh) >= 3:
            self.qpoint_mesh: Tuple[int, int, int] = (
                int(raw_mesh[0]),
                int(raw_mesh[1]),
                int(raw_mesh[2]),
            )
        else:
            self.qpoint_mesh = (12, 12, 12)

        self.dos_method = str(self.params.get("dos_method", "tetrahedron")).strip().lower()
        self.dos_smearing = float(self.params.get("dos_smearing", 0.05))

        sc_mat = None if reference_primitive is not None else getattr(self.fc, "supercell_matrix", None)
        matrix_params = restore_legacy_unfolding_matrix(params or {})
        if any(str(key).strip().lower() == "unfold_supercell" for key in matrix_params):
            sc_mat = self.params["unfold_supercell"]

        # Construct core topological mapper, dynamical matrix solver, and projector
        self.mapper = UnfoldingMapper(
            self.fc,
            supercell_matrix=sc_mat,
            symprec=self.symprec,
            defect_tol=self.defect_tol,
            reference_primitive=reference_primitive,
        )
        if "q_symmetry_prec" in explicit:
            self.mapper._q_symmetry_prec = float(self.params["q_symmetry_prec"])
        self._dos_mesh_info = None
        spacing = float(self.params.get("k_spacing", 0))
        if spacing > 0:
            self.qpoint_mesh = determine_qmesh(self.mapper.primitive.lattice, k_spacing=spacing)
        self.mapper._atomic_masses = self.params.get("atomic_masses")
        born_file = self.params.get("nac_born_file")
        if born_file:
            from canvas.phonon.nac import WangNAC

            self.mapper._nac = WangNAC.from_file(born_file, self.params.get("nac_direction"))
        self.solver = SupercellDynamicalMatrixSolver(
            self.mapper,
            herm_tol=self.herm_tol,
            enforce_asr=self.enforce_asr,
            asr_mode=self.params["asr_type"],
        )
        self.solver._execution_params = current_execution(self.params)
        self.projector = UnfoldingProjector(self.mapper)

        # Resolve declarative atom selection groups via canvas.core.selector.AtomSelector
        self.atom_groups: List[AtomGroup] = self._resolve_atom_projection_groups()

    def _resolve_atom_projection_groups(self) -> List[AtomGroup]:
        """
        Delegates multi-channel atom partitioning to AtomSelector.resolve_groups()
        when any selection criterion is active.
        """
        supercell = self.mapper.supercell
        n_sc = supercell.num_atoms

        selector_keys = (
            "select_atoms",
            "select_species",
            "select_x_range",
            "select_y_range",
            "select_z_range",
        )
        has_active_filter = any(
            self.params.get(k) is not None
            and str(self.params.get(k)).strip().lower() not in ("", "none", "null", "all", "*")
            for k in selector_keys
        )

        if not has_active_filter:
            return []

        groups: List[AtomGroup] = AtomSelector.resolve_groups(supercell, self.params)
        groups = [g for g in groups if len(g.indices) > 0]

        if (
            len(groups) == 1
            and len(groups[0].indices) < n_sc
            and bool(self.params.get("complement_channel", True))
        ):
            primary_mask = groups[0].mask
            comp_mask = ~primary_mask
            comp_indices = np.flatnonzero(comp_mask)
            if len(comp_indices) > 0:
                groups.append(
                    AtomGroup(
                        label="Bulk / Host",
                        indices=comp_indices,
                        mask=comp_mask,
                    )
                )

        custom_labels = self.params.get("channel_labels")
        if custom_labels and isinstance(custom_labels, (list, tuple)):
            relabeled_groups: List[AtomGroup] = []
            for idx, grp in enumerate(groups):
                new_lbl = str(custom_labels[idx]) if idx < len(custom_labels) else grp.label
                relabeled_groups.append(
                    AtomGroup(label=new_lbl, indices=grp.indices, mask=grp.mask)
                )
            groups = relabeled_groups

        return groups

    def _run_diagnostic_audit(self) -> None:
        """Check eigenpairs and spectral sum rules; violations stop execution."""
        if not self.verify:
            return

        UnfoldingVerificationSuite.certify(
            self, q_test_frac=(0.231, 0.137, 0.073),
            tol_herm=self.herm_tol, tol_freq=5e-2, tol_weight=1e-7)

    def _get_default_path(self) -> List[Tuple[str, np.ndarray, str, np.ndarray, Optional[int]]]:
        """Returns geometry-aware high-symmetry path segments in fractional PBZ coordinates."""
        lat = self.mapper.primitive.lattice
        a_vec, b_vec = lat[0], lat[1]
        len_a = float(np.linalg.norm(a_vec))
        len_b = float(np.linalg.norm(b_vec))
        cos_gamma = float(np.dot(a_vec, b_vec) / max(len_a * len_b, 1e-12))

        is_hexagonal = (
            abs(len_a - len_b) / max(len_a, 1e-6) < 0.02
            and (abs(cos_gamma + 0.5) < 0.03 or abs(cos_gamma - 0.5) < 0.03)
        )

        if is_hexagonal:
            return [
                ("GAMMA", np.array([0.0, 0.0, 0.0]), "M", np.array([0.5, 0.0, 0.0]), None),
                ("M", np.array([0.5, 0.0, 0.0]), "K", np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]), None),
                ("K", np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]), "GAMMA", np.array([0.0, 0.0, 0.0]), None),
            ]

        return [
            ("GAMMA", np.array([0.0, 0.0, 0.0]), "X", np.array([0.5, 0.0, 0.5]), None),
            ("X", np.array([0.5, 0.0, 0.5]), "W", np.array([0.5, 0.25, 0.75]), None),
            ("W", np.array([0.5, 0.25, 0.75]), "L", np.array([0.5, 0.5, 0.5]), None),
            ("L", np.array([0.5, 0.5, 0.5]), "GAMMA", np.array([0.0, 0.0, 0.0]), None),
        ]

    def _get_automatic_path(self) -> List[Tuple[str, np.ndarray, str, np.ndarray, Optional[int]]]:
        """Resolve the symmetry path in the host basis of an existing IFC."""
        from canvas.phonon.engine import PhononEngine

        primitive = self.mapper.primitive
        try:
            kpath = primitive.kpath
            standardized_lattice = kpath.primitive_structure.lattice
            segments = PhononEngine._parse_kpath_segments(kpath)
        except (AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as exc:
            raise ValueError("Automatic KPath unavailable for this IFC basis; specify qpath_segments.") from exc

        transform = np.rint(np.linalg.solve(standardized_lattice.T, primitive.lattice.T).T)
        if not segments or not np.allclose(transform @ standardized_lattice, primitive.lattice,
                                           atol=self.symprec, rtol=0):
            raise ValueError("Automatic KPath cannot be mapped to this IFC basis; specify qpath_segments.")
        return [(start, q_start @ transform.T, end, q_end @ transform.T, count)
                for start, q_start, end, q_end, count in segments]

    def _discretize_path(
        self,
        path_def: List[Union[Dict[str, Any], Tuple[str, np.ndarray, str, np.ndarray, Optional[int]]]],
        *,
        include_disjoint_starts: bool = False,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[float], List[str]]:
        """Discretizes high-symmetry reciprocal path segments into Cartesian and fractional wavevectors."""
        b_prim = self.mapper.primitive.reciprocal_lattice
        cumulative_q: List[float] = [0.0]
        q_ticks: List[float] = [0.0]
        q_labels: List[str] = []
        q_cart_list: List[np.ndarray] = []
        q_frac_list: List[np.ndarray] = []
        last_q_cart: Optional[np.ndarray] = None

        normalized_segments: List[Dict[str, Any]] = []
        for item in path_def:
            if isinstance(item, dict):
                # JSON path records contain lists; use the same numeric vectors
                # as tuple records without mutating the caller's dictionary.
                segment = dict(item)
                segment["q_start"] = np.asarray(item["q_start"], dtype=np.float64)
                segment["q_end"] = np.asarray(item["q_end"], dtype=np.float64)
                normalized_segments.append(segment)
            elif isinstance(item, (tuple, list)):
                normalized_segments.append({
                    "label_start": str(item[0]),
                    "q_start": np.asarray(item[1], dtype=np.float64),
                    "label_end": str(item[2]),
                    "q_end": np.asarray(item[3], dtype=np.float64),
                    "fixed_points": item[4] if len(item) >= 5 else None,
                })

        q_labels.append(normalized_segments[0]["label_start"])
        self._path_restarts = {0}

        for seg_idx, seg in enumerate(normalized_segments):
            q_s = seg["q_start"]
            q_e = seg["q_end"]
            lbl_s = seg["label_start"]
            lbl_e = seg["label_end"]
            fixed_n = seg.get("fixed_points", None)

            disjoint = False
            if seg_idx > 0:
                prev_end = normalized_segments[seg_idx - 1]["q_end"]
                disjoint = np.linalg.norm(q_s - prev_end) > 1e-5
                if disjoint:
                    self._path_restarts.add(len(q_cart_list))
                    if q_labels[-1] != lbl_s:
                        q_labels[-1] = f"{q_labels[-1]}|{lbl_s}"

            q_s_cart = q_s @ b_prim
            q_e_cart = q_e @ b_prim
            seg_len = float(np.linalg.norm(q_e_cart - q_s_cart))

            n_pts = int(fixed_n) if fixed_n else max(2, int(round(seg_len / max(self.qpath_spacing, 1e-6))))
            start_step = 1 if seg_idx > 0 and not (disjoint and include_disjoint_starts) else 0

            for step in range(start_step, n_pts):
                frac = step / max(1, n_pts - 1)
                q_f = (1.0 - frac) * q_s + frac * q_e
                q_c = (1.0 - frac) * q_s_cart + frac * q_e_cart

                if last_q_cart is not None:
                    dq = float(np.linalg.norm(q_c - last_q_cart)) if step > 0 else 0.0
                    cumulative_q.append(cumulative_q[-1] + dq)

                q_frac_list.append(q_f)
                q_cart_list.append(q_c)
                last_q_cart = q_c

            q_ticks.append(cumulative_q[-1])
            q_labels.append(lbl_e)

        return q_cart_list, q_frac_list, cumulative_q, q_ticks, q_labels

    def _build_ebs_map(
        self, freqs: np.ndarray, weights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Constructs the continuous 2D spectral function A(q, omega) via Gaussian convolution."""
        flat_w = freqs.flatten()
        w_max = max(1.0, float(np.max(flat_w)) * 1.12)
        w_min = min(-1.5, float(np.min(flat_w)) * 1.15 - 1.0)
        w_grid = np.linspace(w_min, w_max, self.num_omega, dtype=np.float64)

        return self._gaussian_map(freqs, weights, w_grid, self.smearing)

    @staticmethod
    def _gaussian_map(freqs, weights, w_grid, sigma):
        n_q = len(freqs)

        two_sigma2 = 2.0 * (sigma**2)
        prefactor = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)

        if (isinstance(freqs, np.ndarray) and isinstance(weights, np.ndarray)
                and isinstance(w_grid, np.ndarray) and w_grid.ndim == 1
                and freqs.ndim == 2 and weights.shape == freqs.shape
                and freqs.dtype == weights.dtype == w_grid.dtype == np.float64
                and np.isfinite(two_sigma2) and two_sigma2 > 0):
            native = _native.select("gaussian", n_q >= 4 and
                                    freqs.size * len(w_grid) >= 65536)
            if native:
                out = np.zeros((n_q, len(w_grid)))
                native(n_q, freqs.shape[1], len(w_grid),
                       np.ascontiguousarray(freqs), np.ascontiguousarray(weights),
                       np.ascontiguousarray(w_grid), float(two_sigma2),
                       float(prefactor), out)
                return w_grid, out.T.copy()

        ebs_map = np.zeros((len(w_grid), n_q), dtype=np.float64)
        for i_q in range(n_q):
            q_freqs = freqs[i_q]
            q_weights = weights[i_q]
            # Keep scalar promotion and unusual input semantics on the old path.
            if (
                not isinstance(q_freqs, np.ndarray)
                or not isinstance(q_weights, np.ndarray)
                or np.asarray(q_freqs).dtype != np.dtype(np.float64)
                or np.asarray(q_weights).dtype != np.dtype(np.float64)
            ):
                for w_val, p_val in zip(q_freqs, q_weights):
                    if p_val <= 0.0:
                        continue
                    kernel = np.exp(-((w_grid - w_val) ** 2) / two_sigma2)
                    ebs_map[:, i_q] += prefactor * p_val * kernel
                continue
            count = min(len(q_freqs), len(q_weights))
            # Negating the original skip condition also preserves NaN propagation.
            active = np.flatnonzero(~(q_weights[:count] <= 0.0))
            size = max(1, (8 * 1024**2) // (8 * max(1, len(w_grid))))
            for start in range(0, len(active), size):
                modes = active[start : start + size]
                kernel = w_grid[:, None] - q_freqs[modes][None, :]
                np.square(kernel, out=kernel)
                np.negative(kernel, out=kernel)
                kernel /= two_sigma2
                np.exp(kernel, out=kernel)
                kernel *= (prefactor * q_weights[modes])[None, :]
                ebs_map[:, i_q] += np.sum(kernel, axis=1)

        return w_grid, ebs_map

    def _dos_mesh(self):
        """Resolve the mesh in the actual supercell Brillouin zone."""
        scales = np.maximum(1, np.abs(np.diag(self.mapper.supercell_matrix)))
        return tuple(max(4, math.ceil(n / scale)) if periodic else 1
                     for n, scale, periodic in zip(
                         self.qpoint_mesh, scales, self.mapper.supercell.pbc,
                     ))

    def _compute_unfolded_dos(
        self,
        w_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Optional[float]]:
        """
        Integrates the Supercell Brillouin Zone (SBZ) vibrational Density of States
        and multi-channel (or species-decomposed) PDOS, strictly normalized per
        primitive unit cell via 1 / N_multiplicity.

        Accelerates diagonalization by folding time-reversal symmetric pairs (+K_SC <-> -K_SC).
        """
        periodic = self.mapper.supercell.pbc
        sbz_mesh = self._dos_mesh()
        m1, m2, m3 = sbz_mesh
        total_k = m1 * m2 * m3
        dim_sc = self.solver.dim_sc
        num_sc = self.mapper.num_sc
        mult = float(self.mapper.multiplicity)

        # Build projection channel masks (AtomSelector channels if active, else unique chemical species)
        channel_dof_indices: List[np.ndarray] = []
        pdos_labels: List[str] = []

        if len(self.atom_groups) > 0:
            for grp in self.atom_groups:
                valid_atoms = [int(idx) for idx in grp.indices if 0 <= int(idx) < num_sc]
                if valid_atoms:
                    dofs = np.concatenate([
                        np.array([3 * a, 3 * a + 1, 3 * a + 2], dtype=np.int64)
                        for a in valid_atoms
                    ])
                else:
                    dofs = np.array([], dtype=np.int64)
                channel_dof_indices.append(dofs)
                pdos_labels.append(grp.label)
        else:
            sc_elements = self.mapper.supercell.elements
            unique_species = list(dict.fromkeys(sc_elements))
            for sp in unique_species:
                sp_atoms = [i for i, el in enumerate(sc_elements) if el == sp]
                dofs = np.concatenate([
                    np.array([3 * a, 3 * a + 1, 3 * a + 2], dtype=np.int64)
                    for a in sp_atoms
                ])
                channel_dof_indices.append(dofs)
                pdos_labels.append(f"{sp} (Total)")

        n_channels = len(channel_dof_indices)

        # Offsets are measured in SBZ grid steps.
        shift = np.asarray(self.params["qpoint_shift"], dtype=float)
        if np.any(shift[~np.asarray(periodic, dtype=bool)] != 0):
            raise ValueError("Nonperiodic unfolding mesh directions cannot be shifted.")
        u1, u2, u3 = ((np.arange(size) + offset) / size
                      for size, offset in zip(sbz_mesh, shift))
        k_frac_grid = np.array(np.meshgrid(u1, u2, u3, indexing="ij")).reshape(3, -1).T

        b_sc = self.mapper.supercell.reciprocal_lattice
        if self.params.get("mesh_symmetry"):
            all_freqs, all_proj, self._dos_mesh_info = _sample_mesh(
                self.mapper, self.solver, sbz_mesh, shift, k_frac_grid,
                channel_dof_indices, self.symprec, bool(self.atom_groups),
            )
            self._dos_mesh_info.update(mesh=sbz_mesh, shift=shift, fractions=k_frac_grid)
            sample_count = len(self._dos_mesh_info["representatives"])
            sys.stdout.write(
                f">>> [Unfolding DOS] Spatial mesh solves: {sample_count}/{total_k}. "
                f"{self._dos_mesh_info['fallback_reason']}\n"
            )
        else:
            # Time-reversal symmetry (+K_SC <-> -K_SC mod 1) deduplication
            irred_map: Dict[Tuple[int, int, int], int] = {}
            irred_k_frac: List[np.ndarray] = []
            grid_to_irred = np.zeros(total_k, dtype=np.int64)

            for idx, kf in enumerate(k_frac_grid):
                k_pos = tuple(np.round(np.mod(kf, 1.0) * 1e6).astype(int))
                k_neg = tuple(np.round(np.mod(-kf, 1.0) * 1e6).astype(int))
                canon_key = min(k_pos, k_neg)
                if canon_key not in irred_map:
                    irred_map[canon_key] = len(irred_k_frac)
                    irred_k_frac.append(kf)
                grid_to_irred[idx] = irred_map[canon_key]

            n_irred = len(irred_k_frac)
            sys.stdout.write(
                f">>> [Unfolding DOS] Integrating {sum(periodic)}D SBZ on {m1}x{m2}x{m3} mesh "
                f"({total_k} K_SC -> {n_irred} TR-irreducible points)...\n"
            )
            sys.stdout.flush()

            irred_freqs = np.zeros((n_irred, dim_sc), dtype=np.float64)
            irred_proj = np.zeros((n_irred, dim_sc, n_channels), dtype=np.float64)

            solutions = self.solver._ordered_solutions(kf @ b_sc for kf in irred_k_frac)
            for i_irr, (freqs, evecs) in enumerate(solutions):
                irred_freqs[i_irr] = freqs
                prob = np.abs(evecs) ** 2
                for ch_i, dofs in enumerate(channel_dof_indices):
                    if len(dofs) > 0:
                        irred_proj[i_irr, :, ch_i] = np.sum(prob[dofs, :], axis=0)

            all_freqs = irred_freqs[grid_to_irred]
            all_proj = irred_proj[grid_to_irred]

        # Evaluate Zero-Point Energy (ZPE) per primitive cell if dynamically stable
        imag_count = int(np.sum(all_freqs < -PhononDosIntegrator._IMAGINARY_TOL_THZ))
        if imag_count == 0:
            pos_f = np.maximum(all_freqs, 0.0)
            zpe_ev = float(np.sum(0.5 * pos_f * HBAR_PLANCK_EV_PER_THZ) / (total_k * mult))
        else:
            zpe_ev = None

        expected_states = dim_sc / mult
        # The reciprocal mesh can have extrema outside the plotted path.
        padding = (8 * self.dos_smearing if self.dos_method == "gaussian"
                   else float(w_grid[1] - w_grid[0]))
        lower = min(float(w_grid[0]), float(all_freqs.min()) - padding)
        upper = max(float(w_grid[-1]), float(all_freqs.max()) + padding)
        extension = (w_grid[0] - lower) + (upper - w_grid[-1])
        num_w = len(w_grid) + math.ceil(extension / (w_grid[1] - w_grid[0]))

        if self.dos_method in ("tetrahedron", "blochl", "ltm"):
            kernel = "blochl" if self.dos_method != "ltm" else "ltm"
            dos_omega = np.linspace(lower, upper, num_w)
            raw_tot_dos, raw_pdos = mesh_dos(
                b_sc, sbz_mesh, periodic, all_freqs, dos_omega, kernel, all_proj
            )
            total_dos = raw_tot_dos / mult
            pdos_channels = raw_pdos / mult
        else:
            num_w = max(num_w, math.ceil(2 * (upper - lower) / self.dos_smearing) + 1)
            dos_omega = np.linspace(lower, upper, num_w)
            total_dos = np.zeros(num_w, dtype=np.float64)
            pdos_channels = np.zeros((num_w, n_channels), dtype=np.float64)
            flat_f = all_freqs.flatten()
            flat_p = all_proj.reshape(-1, n_channels)
            two_s2 = 2.0 * (self.dos_smearing ** 2)
            prefac = 1.0 / (math.sqrt(2.0 * math.pi) * self.dos_smearing * total_k * mult)

            for iw, w_val in enumerate(dos_omega):
                delta = prefac * np.exp(-((w_val - flat_f) ** 2) / two_s2)
                total_dos[iw] = float(np.sum(delta))
                for ch_i in range(n_channels):
                    pdos_channels[iw, ch_i] = float(np.sum(delta * flat_p[:, ch_i]))

        int_states = float(trapezoid(total_dos, dos_omega))
        if not np.isfinite(int_states) or abs(int_states - expected_states) > 0.005 * expected_states:
            raise ValueError(
                f"Unfolded DOS integrates to {int_states:.6f}, expected {expected_states:.6f} "
                "states per host primitive cell. Check the DOS window and "
                "mesh weights."
            )
        sys.stdout.write(
            f">>> [Unfolding DOS] Integrated {int_states:.4f} / {expected_states:.4f} "
            f"states per host primitive cell ({self.dos_method.upper()}).\n"
        )
        sys.stdout.flush()

        return dos_omega, total_dos, pdos_channels, pdos_labels, zpe_ev

    def run(self, path_definition: Optional[Any] = None) -> UnfoldingResult:
        """
        Executes the complete phonon band unfolding pipeline with detailed step-by-step
        progress telemetry, automated verification auditing, and 3D BZ DOS integration.
        """
        if not self.params["unfold_band"]:
            raise ValueError("Cannot run PhononUnfoldingEngine with unfold_band=False.")
        t_start = time.perf_counter()
        if path_definition is None:
            path_definition = self.params.get("qpath_segments")
        generated_path = not path_definition and self._automatic_kpath
        if not path_definition:
            path_definition = (
                self._generated_qpath or self._get_automatic_path()
                if generated_path else self._get_default_path()
            )

        sys.stdout.write(f"\n>>> [PhononUnfoldingEngine] System: {self.fc.primitive.comment}\n")
        if self.atom_groups:
            ch_summary = ", ".join(f"'{g.label}' ({len(g.indices)} atoms)" for g in self.atom_groups)
            sys.stdout.write(f">>> [PhononUnfoldingEngine] Active Projection Channels: {ch_summary}\n")
        sys.stdout.flush()

        # Step 0: Run Verification & Diagnostic Audit
        self._run_diagnostic_audit()

        # Step 1: Discretize reciprocal path
        q_cart_list, q_frac_list, q_dist_list, q_ticks, q_labels = self._discretize_path(
            path_definition, include_disjoint_starts=generated_path,
        )
        n_q = len(q_cart_list)

        # Step 2: Fold primitive wavevectors into SBZ
        k_sc_frac_list = np.zeros((n_q, 3), dtype=np.float64)
        g_comm_list = np.zeros((n_q, 3), dtype=np.float64)
        for i, q_frac in enumerate(q_frac_list):
            k_sc_frac_list[i], g_comm_list[i] = self.mapper.fold_qpoint(q_frac)

        # Step 3: Deduplicate unique K_SC points
        unique_k_sc, inverse_indices = np.unique(
            np.round(k_sc_frac_list, 12), axis=0, return_inverse=True
        )
        n_unique = len(unique_k_sc)
        sys.stdout.write(
            f">>> [Stage 1/3] Reciprocal Path Folding : {n_q} q-points -> "
            f"{n_unique} irreducible K_SC points (Speedup: {n_q / max(1, n_unique):.2f}x)\n"
        )
        sys.stdout.flush()

        # Step 4: Diagonalize supercell dynamical matrices with progress logging
        b_sc = self.mapper.supercell.reciprocal_lattice
        unique_evals: List[np.ndarray] = []
        unique_evecs: List[np.ndarray] = []
        log_step_k = max(1, n_unique // 5)

        solutions = self.solver._ordered_solutions(k @ b_sc for k in unique_k_sc)
        for idx_k, (freqs, evecs) in enumerate(solutions, start=1):
            unique_evals.append(freqs)
            unique_evecs.append(evecs)

            if idx_k == 1 or idx_k % log_step_k == 0 or idx_k == n_unique:
                pct = 100.0 * idx_k / n_unique
                sys.stdout.write(
                    f"    -> [Stage 2/3] Diagonalizing D_SC(K_SC) : "
                    f"Step {idx_k:3d}/{n_unique:3d} ({pct:5.1f}%) | "
                    f"omega in [{freqs[0]:6.2f}, {freqs[-1]:6.2f}] THz\n"
                )
                sys.stdout.flush()

        # Step 5: Evaluate total and partial unfolding weights with progress logging
        dim_sc = self.solver.dim_sc
        all_freqs = np.zeros((n_q, dim_sc), dtype=np.float64)
        all_weights = np.zeros((n_q, dim_sc), dtype=np.float64)

        has_channels = len(self.atom_groups) > 0
        n_channels = len(self.atom_groups) if has_channels else 0
        all_partial_weights = (
            np.zeros((n_channels, n_q, dim_sc), dtype=np.float64) if has_channels else None
        )
        log_step_q = max(1, n_q // 5)

        sort_bands = self.params.get("sort_bands", False)
        mode_indices = np.empty((n_q, dim_sc), dtype=int) if sort_bands else None
        mode_groups = (
            np.empty((n_q, dim_sc), dtype=int) if self._report_mode_groups else None
        )
        previous_vectors = None
        previous_groups = None
        for i in range(n_q):
            u_idx = inverse_indices[i]
            freqs = unique_evals[u_idx]
            evecs = unique_evecs[u_idx]

            total_w, part_w = self.projector.compute_weights(
                g_point=g_comm_list[i],
                eigvecs=evecs,
                atom_groups=self.atom_groups if has_channels else None,
                weight_tol=self.weight_threshold,
            )
            if mode_groups is not None:
                groups = _groups(freqs, float(self.params["degen_tol"]))
            if mode_indices is not None:
                # Restore a common gauge across reciprocal supercell folds.
                delta = q_cart_list[i] - unique_k_sc[u_idx] @ b_sc
                phase = np.repeat(
                    np.exp(-1j * (self.mapper.lattice_shifts_cart @ delta)), 3,
                )
                vectors = phase[:, None] * evecs
                if previous_vectors is None or i in self._path_restarts:
                    order = np.arange(dim_sc)
                else:
                    order = _connect(previous_vectors, vectors, previous_groups, groups)
                mode_indices[i] = order
                previous_vectors = vectors[:, order]
                previous_groups = groups[order]
                groups = previous_groups
                freqs, total_w = freqs[order], total_w[order]
                if part_w is not None:
                    part_w = part_w[:, order]
            if mode_groups is not None:
                mode_groups[i] = groups
            all_freqs[i] = freqs
            all_weights[i] = total_w
            if has_channels and part_w is not None and all_partial_weights is not None:
                all_partial_weights[:, i, :] = part_w

            step_num = i + 1
            if step_num == 1 or step_num % log_step_q == 0 or step_num == n_q:
                pct = 100.0 * step_num / n_q
                sys.stdout.write(
                    f"    -> [Stage 3/3] Projecting Bloch Weights  : "
                    f"Step {step_num:3d}/{n_q:3d} ({pct:5.1f}%) | "
                    f"Sum P_M(q) = {float(np.sum(total_w)):.4f}\n"
                )
                sys.stdout.flush()

        # Step 6: Assemble continuous EBS KDOS intensity map
        w_grid, ebs_map = self._build_ebs_map(all_freqs, all_weights)

        # Step 7: Filter discrete branches
        discrete_bands = self.projector.extract_discrete_bands(
            all_freqs,
            all_weights,
            weight_threshold=max(0.25, self.weight_threshold),
            num_target_branches=3 * self.mapper.num_prim,
        )

        if mode_indices is not None:
            for index, (freqs, weights) in enumerate(zip(all_freqs, all_weights)):
                valid = np.flatnonzero(weights >= max(0.25, self.weight_threshold))
                count = discrete_bands.shape[1]
                if len(valid) > count:
                    valid = valid[np.argsort(freqs[valid], kind="stable")[:count]]
                discrete_bands[index, :len(valid)] = freqs[np.sort(valid)]

        # Step 7.5: 3D Brillouin-Zone Unfolded DOS & PDOS Integration
        if self.calculate_dos:
            dos_omega, total_dos, pdos_channels, pdos_labels, zpe_ev = (
                self._compute_unfolded_dos(w_grid)
            )
        else:
            dos_omega, total_dos, pdos_channels, pdos_labels, zpe_ev = (
                None, None, None, None, None
            )

        ch_labels = [grp.label for grp in self.atom_groups] if has_channels else None

        result = UnfoldingResult(
            q_path_dist=np.array(q_dist_list, dtype=np.float64),
            q_coords_cart=np.array(q_cart_list, dtype=np.float64),
            q_coords_frac=np.array(q_frac_list, dtype=np.float64),
            freqs=all_freqs,
            weights=all_weights,
            w_grid=w_grid,
            ebs_map=ebs_map,
            discrete_bands=discrete_bands,
            q_ticks=q_ticks,
            q_labels=q_labels,
            fc_data=self.fc,
            partial_weights=all_partial_weights,
            channel_labels=ch_labels,
            dos_omega=dos_omega,
            total_dos=total_dos,
            pdos_channels=pdos_channels,
            pdos_labels=pdos_labels,
            zpe_ev=zpe_ev,
            reference_primitive=self.mapper.primitive,
            unfolding_supercell=self.mapper.supercell,
            gamma_only=self.solver.gamma_only,
            numerical_smearing_thz=self.smearing,
        )
        if generated_path:
            result._automatic_path_restarts = tuple(sorted(self._path_restarts - {0}))

        # Step 8: Autonomous serialization
        prefix = self.output_prefix
        if mode_groups is not None:
            indices = (mode_indices if mode_indices is not None
                       else np.broadcast_to(np.arange(dim_sc), mode_groups.shape))
            np.savez_compressed(
                f"{prefix}_phonon_mode_groups.npz", q_frac=result.q_coords_frac,
                mode_indices=indices, groups=mode_groups, tolerance_thz=self.params["degen_tol"],
            )
        if self._dos_mesh_info is not None:
            np.savez_compressed(f"{prefix}_phonon_dos_mesh.npz", **self._dos_mesh_info)
        if self.params.get("unfold_localization"):
            from canvas.unfolding.localization import export_localization

            export_localization(
                self, result, unique_evals, unique_evecs, inverse_indices, mode_indices
            )
        result.save_ebs_dat(f"{prefix}_phonon_ebs.dat")
        if self.calculate_dos:
            result.save_dos_dat(f"{prefix}_phonon_unfolded_dos.dat")
        report = self.params.get("output_phonon_file") or f"{prefix}_phonon_unfolding_report.txt"
        result.save_report_txt(report)
        if self._auto_plot:
            result.plot_both(prefix=f"{prefix}_phonon",
                         kdos_file=self.params.get("output_phonon_plot"),
                         fatbands_file=self.params.get("output_fatband_plot"))
        if output_fc := self.params.get("output_fc_file"):
            input_fc = self.params.get("input_fc_file")
            path = Path(output_fc).expanduser().resolve()
            if input_fc and path == Path(input_fc).expanduser().resolve():
                raise ValueError("Cannot overwrite the external IFC input with output_fc_file.")
            if path.suffix.lower() == ".npz":
                self.fc.save_npz(path)
            elif path.suffix.lower() == ".txt":
                self.fc.save_phonopy_format(path)
            else:
                # Match the documented HDF5/official FORCE_CONSTANTS formats;
                # legacy compact text remains available through the .txt suffix.
                self.fc.save_phonopy(path)

        if (self.params["calculate_velocity"] or self.params["calculate_adp"]
                or self.params["animate_band"] is not None):
            from canvas.unfolding.modal import save_optional_modes

            save_optional_modes(self, result, unique_k_sc, unique_evals, unique_evecs,
                                inverse_indices, mode_indices)

        elapsed = time.perf_counter() - t_start
        sys.stdout.write(
            f">>> [PhononUnfoldingEngine] Completed unfolding workflow in {elapsed:.2f} s.\n"
        )
        sys.stdout.flush()

        return result


__all__ = ["PhononUnfoldingEngine"]
