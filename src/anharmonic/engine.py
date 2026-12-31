"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic.engine
Author: CANVAS Core Development Team

================================================================================
PHYSICAL FOUNDATIONS & ALGORITHMIC SPECIFICATIONS:
================================================================================
1. Microscopic Third-Order Interatomic Force Constants (IFC3):
   Defined as the third partial derivative of the Born-Oppenheimer
   total potential energy surface with respect to Cartesian nuclear coordinates:
       Phi_{j beta, k gamma, i alpha} = 
           + d^3 E / (d u_{j beta} d u_{k gamma} d u_{i alpha})
           = - d^2 F_{i alpha} / (d u_{j beta} d u_{k gamma})

2. Symmetry-Reduced Central Finite-Difference Formulations:
   - On-Site Diagonal Second Derivatives (j_sc == k_sc, beta == gamma):
     Evaluated via 2-point central second-difference displacements (+/- h):
         Phi_{j b, j b, i a} = - [ F_i^a(+h) - 2 * F_i^a(0) + F_i^a(-h) ] / h^2
     Requires pristine supercell force F(0) and 2 single-point force evaluations.

   - Cross Off-Diagonal Second Derivatives (j_sc != k_sc or beta != gamma):
     Evaluated via 4-point cross-difference perturbations (+/- h, +/- h):
         Phi_{j b, k g, i a} = 
             - [ F(++) - F(+-) - F(-+) + F(--) ] / (4 * h^2)
     Requires 4 single-point force evaluations per active perturbation pair.

   - Permutation Reduction & Single-Step Fractional Displacement Guarantee:
     Coordinate updates strictly modify `strained.frac_coords` once, preventing
     double-displacement bugs that artificially amplify force constants by 4x.
     Exact Clairaut commutativity Phi_{j b, k g, i a} == Phi_{k g, j b, i a} is
     enforced across on-site cross axes and home-cell basis pairs.

3. Coupled S_3 Permutation & Three-Index (j, k, i) Acoustic Sum Rule (ASR):
   Interleaves full 6-fold symmetric group (S_3) orbital restoration with
   coupled zero-sum projections over the two explicit supercell indices.
   The third physical atom sum follows through periodic S3 equivalence.

4. Robust Fault-Tolerant Checkpointing (checkpoint.json + checkpoint.npz):
   Persists completed task keys, binary tensor caches, schema version,
   structural SHA-256 fingerprints, and potential model tags to guarantee
   zero data loss upon cluster preemption and prevent cross-run corruption.

5. Linearized Boltzmann Transport Equation (BTE) Coupling:
   Seamlessly integrates extracted IFC3 with harmonic 2nd-order force constants
   (IFC2) to solve three-phonon scattering phase space, mode linewidths,
   relaxation times and RTA or iterative conductivity tensors kappa(T).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.io.checkpoint import replace_checkpoint_file, resolve_checkpoint_read_path
from canvas.anharmonic.reduction import _group_stencils
from canvas.anharmonic.result import AnharmonicResult
from canvas.anharmonic.scattering import ThreePhononScatteringEngine
from canvas.anharmonic.schema import (
    ANHARMONIC_ALIASES,
    TRANSPORT_OPTIONS,
    _has_all_force_constants,
    resolve_anharmonic_params,
)
from canvas.anharmonic.triplets import AnharmonicTripletEngine
from canvas.core.builder import StructureBuilder
from canvas.core.execution import (
    _force_worker_session,
    current_execution,
    force_evaluator,
    validate_execution_support,
)
from canvas.core.selector import AtomSelector
from canvas.core.structure import Structure
from canvas.core.symmetry import CrystalSymmetry
from canvas.phonon.displacement import DisplacementRunner
from canvas.phonon.displacement_symmetry import _supports_symmetry
from canvas.phonon.force_constants import StrictForceConstants
from canvas.potentials.base import BasePotential
from canvas.potentials._compat import checkpoint_class
from canvas.potentials.capabilities import check_applicability

# Checkpoint schema specification version for state persistence validation
CHECKPOINT_ALGORITHM_VERSION: int = 6


class AnharmonicEngine:
    """
    Primary workflow orchestrator for third-order anharmonic interatomic force
    constants (IFC3), acoustic sum rule projection, and three-phonon BTE transport.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        fc2_data: Optional[StrictForceConstants] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes the Anharmonic calculation workflow engine.

        Parameters
        ----------
        struct : Structure
            Reference unit cell structure model.
        potential : BasePotential
            Configured interatomic potential or machine learning energy/force calculator.
        params : Optional[Dict[str, Any]], default=None
            User configuration dictionary conforming to ANHARMONIC_SPECS.
        fc2_data : Optional[StrictForceConstants], default=None
            Pre-computed harmonic 2nd-order force constants on the identical equilibrium cell.
        **kwargs : Any
            Dynamic keyword parameter overrides merged into `params`.
        """
        raw_params = dict(params or {})
        raw_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_anharmonic_params(raw_params)

        self.primitive: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        if not _has_all_force_constants(self.params) and not (
            fc2_data is not None and self.params["input_fc3_file"]
        ):
            check_applicability(potential, "anharmonic")
        self.fc2_data: Optional[StrictForceConstants] = fc2_data
        if fc2_data is not None and self.params["input_fc2_file"]:
            raise ValueError("Supply either fc2_data or input_fc2_file.")

        # ---------------------------------------------------------------------
        # 1. Supercell Geometry & Finite-Difference Parameters
        # ---------------------------------------------------------------------
        self.supercell_scaling: np.ndarray = np.asarray(
            self.params["supercell_matrix"], dtype=int
        )
        self.cutoff: float = float(self.params["pair_cutoff"])
        self.triplet_cutoff: Optional[float] = (
            float(self.params["triplet_cutoff"])
            if self.params.get("triplet_cutoff") is not None
            else None
        )
        self.h: float = float(self.params["disp_step"])
        self.asr_mode: str = str(self.params["asr_mode"])
        supplied = {str(key).strip().lower() for key in raw_params}
        supplied = {ANHARMONIC_ALIASES.get(key, key) for key in supplied}
        self.s3_symmetrize = self.params["s3_symmetrize"]
        # Preserve imported force constants unless reprocessing was requested.
        self._project_supplied_fc2 = (
            "asr_mode" in supplied and self.asr_mode != "none"
        )
        self._fc2_asr = self.asr_mode
        if self.params["input_fc3_file"]:
            if "asr_mode" not in supplied:
                self.asr_mode = "none"
            if "s3_symmetrize" not in supplied:
                self.s3_symmetrize = False
            self.params["asr_mode"] = self.asr_mode
            self.params["s3_symmetrize"] = self.s3_symmetrize
        self.asr_iters: int = int(self.params["asr_iters"])
        self.asr_tol: float = float(self.params["asr_tol"])
        self.sparse_threshold: float = float(self.params["sparse_threshold"])
        self.calc_sparse_tol: float = float(self.params["calc_sparse_tol"])

        # ---------------------------------------------------------------------
        # 2. Structural Pre-Relaxation & Harmonic Base Controls
        # ---------------------------------------------------------------------
        self.auto_relax: bool = bool(self.params["auto_relax"])
        self.force_tol: float = float(self.params["force_tol"])
        self.calculate_scattering: bool = bool(self.params["calculate_scattering"])
        if (
            self.calculate_scattering
            and self.params["integration_method"] == "tetrahedron"
            and not all(self.primitive.pbc)
        ):
            raise ValueError(
                "Tetrahedron integration requires three periodic axes. "
                "Use integration_method=gaussian."
            )
        self.ifc2_supercell: List[int] = list(self.params["ifc2_supercell"])
        self.ifc2_disp: float = float(self.params["ifc2_disp"])

        # ---------------------------------------------------------------------
        # 3. Three-Phonon BTE & Reciprocal Sampling Controls
        # ---------------------------------------------------------------------
        self.q_mesh: List[int] = list(self.params["q_mesh"])
        self.q_grid_type: str = str(self.params["q_grid_type"])
        self.temperatures: List[float] = list(self.params["temperatures"])
        self.reference_temperature: float = float(self.params["reference_temperature"])
        self.smearing_width: float = float(self.params["smearing_width"])
        self.freq_cutoff_thz: float = float(self.params["freq_cutoff_thz"])
        self.freq_reg_thz: float = float(self.params["freq_regularization_thz"])

        # ---------------------------------------------------------------------
        # 4. Checkpointing, Logging & Execution Tracking
        # ---------------------------------------------------------------------
        self.output_prefix: str = str(self.params["output_prefix"])
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.checkpoint_file: Path = Path(str(self.params["checkpoint_file"]))
        self.checkpoint_interval: int = int(self.params["checkpoint_interval"])
        self.print_interval: int = int(self.params["print_interval"])

        # Structural state placeholders (instantiated after optional pre-relax)
        self.supercell: Optional[Structure] = None
        self.prim_indices: Optional[np.ndarray] = None
        self.r_shifts: Optional[np.ndarray] = None
        self.ref_sc_indices: List[int] = []
        self.pairs: List[Tuple[int, int]] = []

    @staticmethod
    def _fingerprint_structure(struct: Structure) -> str:
        """
        Computes an invariant SHA-256 fingerprint hash of a Structure's lattice,
        atomic species, masses, PBC, and image-equivalent coordinates.
        """
        # Only periodic axes admit image-equivalent coordinates. Including PBC
        # prevents a slab/molecule cache from being accepted as a bulk crystal.
        # Version4 deliberately rejects older fingerprints lacking this state.
        periodic = np.asarray(struct.pbc, dtype=bool)
        coordinates = np.array(struct.frac_coords, dtype=np.float64, copy=True)
        coordinates[:, periodic] = np.mod(coordinates[:, periodic], 1.0)
        coordinates = np.round(coordinates, 12)
        coordinates[:, periodic] %= 1.0
        lattice = np.round(struct.lattice, 12)
        # JSON distinguishes -0.0 from0.0 although these are the same geometry.
        coordinates[coordinates == 0.0] = 0.0
        lattice[lattice == 0.0] = 0.0
        content = (list(struct.elements), lattice.tolist(), coordinates.tolist(),
                   np.asarray(struct.masses).tolist(), periodic.tolist())
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()

    @staticmethod
    def _file_digest(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _potential_identity(self):
        """Model bytes and active calculator configuration identify a restart."""
        pot = self.potential
        identity = {"class": checkpoint_class(type(pot))}
        custom = getattr(pot, "checkpoint_fingerprint", None)
        if custom is not None:
            identity["custom"] = str(custom() if callable(custom) else custom)
        model = getattr(pot, "model_path", getattr(pot, "model_file", None))
        if isinstance(model, (str, Path)) and Path(model).is_file():
            identity["model_sha256"] = self._file_digest(model)
        # Preserve head/dtype settings even when a custom fingerprint is present.
        for name in ("dataset_type", "head", "dtype", "device", "calculator_kwargs"):
            if hasattr(pot, name):
                identity[name] = getattr(pot, name)
        identity["verified"] = "custom" in identity or "model_sha256" in identity
        return identity

    def _fingerprint_potential(self) -> str:
        return hashlib.sha256(json.dumps(self._potential_identity(), sort_keys=True,
                                        default=str).encode()).hexdigest()

    def _checkpoint_support(self):
        return {
            "pairs": [list(p) for p in self.pairs],
            "triplet_cutoff": self.triplet_cutoff,
            "stencils": getattr(self, "_stencil_digest", None),
            "displacement_symmetry": self.params["displacement_symmetry"],
            "symmetry_prec": self.params["symmetry_prec"],
            "symmetry_check": self.params["symmetry_check"],
        }

    def _pre_relax(self) -> None:
        """
        Executes dimension-adaptive structural pre-relaxation on the reference cell.
        Evaluates normal projections along reciprocal vectors to safely distinguish
        low-dimensional slabs ('positions' only) from 3D bulk cells ('both').
        """
        from canvas.relax.engine import RelaxEngine
        from canvas.relax.schema import DEFAULT_RELAX_PARAMS

        coords_cart = self.primitive.cartesian_coords
        lat = self.primitive.lattice
        has_vacuum = not all(self.primitive.pbc)

        if len(coords_cart) > 0:
            for i in range(3):
                normal_vec = np.cross(lat[(i + 1) % 3], lat[(i + 2) % 3])
                norm_len = float(np.linalg.norm(normal_vec))
                if norm_len > 1e-6:
                    unit_normal = normal_vec / norm_len
                    d_spacing = abs(float(np.dot(lat[i], unit_normal)))
                    f_i = self.primitive.frac_coords[:, i]
                    # Center coordinates to handle slabs crossing periodic cell boundaries
                    f_centered = (f_i - f_i[0] + 0.5) % 1.0 - 0.5
                    span_frac = float(np.max(f_centered) - np.min(f_centered))
                    vacuum_gap = (1.0 - span_frac) * d_spacing
                    if d_spacing > 10.0 and vacuum_gap > 7.5:
                        has_vacuum = True
                        break

        relax_mode = "positions" if has_vacuum else "both"
        sys.stdout.write(
            f">>> [AnharmonicEngine] Pre-relaxing reference unit cell "
            f"(mode='{relax_mode}', force_tol={self.force_tol:.1e} eV/Å)...\n"
        )
        sys.stdout.flush()

        p = f"{self.output_prefix}_" if self.output_prefix else ""
        relax_params = {
            "relax_mode": relax_mode,
            "force_tol": self.force_tol,
            "max_steps": 200,
            "output_prefix": f"{p}prerelax",
            # For Cartesian forces, ||F||_2 <= sqrt(3) ||F||_inf. Never let
            # an independent projected-gradient default defeat a tighter force
            # request. Physical force/stress convergence remains authoritative.
            "grad_tol": min(
                DEFAULT_RELAX_PARAMS["grad_tol"], self.force_tol / np.sqrt(3.0)
            ),
        }
        relax_engine = RelaxEngine(
            struct=self.primitive, potential=self.potential, params=relax_params
        )
        relax_res = relax_engine.run()
        if not relax_res.converged:
            raise RuntimeError(
                "Anharmonic pre-relaxation did not converge; "
                "IFC3 extraction was not started."
            )
        self.primitive = relax_res.final_structure

    def _initialize_supercell_and_pairs(self) -> None:
        """
        Constructs the supercell, identifies home-cell primitive basis images,
        and discovers interacting (j_prim, k_sc) pairs within `pair_cutoff`.
        """
        m_mat = (
            np.diag(self.supercell_scaling)
            if self.supercell_scaling.ndim == 1
            else self.supercell_scaling
        )
        self.supercell, self.prim_indices, self.r_shifts = (
            StructureBuilder.make_supercell(self.primitive, m_mat)
        )

        num_prim = self.primitive.num_atoms
        num_sc = self.supercell.num_atoms

        # Resolve declarative atom selection constraints
        groups = AtomSelector.resolve_groups(self.primitive, self.params)
        active_prim_mask = (
            groups[0].mask
            if groups and len(groups) > 0
            else np.ones(num_prim, dtype=bool)
        )

        # Locate home-cell supercell atoms with zero Bravais shift R_l == [0, 0, 0]
        self.ref_sc_indices = AnharmonicTripletEngine.get_home_cell_sc_indices(
            num_prim, num_sc, self.prim_indices, self.r_shifts
        )

        # Discover interacting pair topology within pair_cutoff
        all_pairs = AnharmonicTripletEngine.find_interacting_pairs(
            primitive=self.primitive,
            supercell=self.supercell,
            prim_indices=self.prim_indices,
            r_shifts=self.r_shifts,
            cutoff=self.cutoff,
        )
        self.pairs = [
            (j_p, k_sc) for (j_p, k_sc) in all_pairs if active_prim_mask[j_p]
        ]

    def _displace_structure(
        self,
        displacements: List[Tuple[int, int, float]],
    ) -> Structure:
        """
        Returns a displaced supercell copy with exact single-step fractional coordinates.

        Critical Bugfix Note:
            Modifying `strained.frac_coords` automatically synchronizes Cartesian
            coordinates via Structure property setters. Never add `d_cart` to both
            properties simultaneously, which would cause double displacement (2*h).
        """
        assert self.supercell is not None
        strained = self.supercell.copy()
        inv_lat = np.linalg.inv(strained.lattice)

        d_cart = np.zeros((strained.num_atoms, 3), dtype=np.float64)
        for sc_idx, axis, dist in displacements:
            d_cart[sc_idx, axis] += dist

        # Single-step update: transforms Cartesian shift cleanly into fractional coordinates
        orig_frac = np.array(strained.frac_coords, dtype=np.float64, copy=True)
        strained.frac_coords = orig_frac + (d_cart @ inv_lat)
        return strained

    def _save_checkpoint(
        self,
        completed_keys: List[str],
        ifc3: np.ndarray,
    ) -> None:
        """
        Serializes current perturbation progress, task keys, and rank-6 IFC3 tensor
        to disk alongside complete structural, potential, and parameter fingerprints.
        """
        npz_cache = self.checkpoint_file.with_suffix(".npz")
        # Replacing each file atomically plus a content checksum detects an
        # interrupted two-file commit, including a stale JSON / newer NPZ pair.
        with tempfile.NamedTemporaryFile(dir=npz_cache.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            np.savez_compressed(temporary, ifc3=ifc3)
            replace_checkpoint_file(temporary, npz_cache)
        finally:
            temporary.unlink(missing_ok=True)
        payload = {
            "module": "canvas.anharmonic",
            "algorithm_version": CHECKPOINT_ALGORITHM_VERSION,
            "ifc3_schema": "j_prim,beta,k_sc,gamma,i_sc,alpha",
            "structure_hash": self._fingerprint_structure(self.primitive),
            "potential_hash": self._fingerprint_potential(),
            "num_prim": int(self.primitive.num_atoms),
            "num_sc": int(self.supercell.num_atoms) if self.supercell else 0,
            "supercell_matrix": self.supercell_scaling.tolist(),
            "cutoff": float(self.cutoff),
            "disp_step": float(self.h),
            "completed_keys": completed_keys,
            "tensor_cache": str(npz_cache.name),
            "tensor_sha256": self._file_digest(npz_cache),
            "support": self._checkpoint_support(),
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=self.checkpoint_file.parent,
                                         suffix=".json", delete=False, encoding="utf-8") as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2)
        try:
            replace_checkpoint_file(temporary, self.checkpoint_file)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_checkpoint(
        self,
        expected_shape: Tuple[int, int, int, int, int, int],
    ) -> Tuple[set[str], Optional[np.ndarray]]:
        """
        Loads completed perturbation keys and partial IFC3 tensor from checkpoint
        files while strictly verifying crystal identity and potential models.
        """
        if not self.resume_calc:
            return set(), None
        checkpoint_path = resolve_checkpoint_read_path(self.checkpoint_file)
        if not checkpoint_path.is_file():
            return set(), None
        try:
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if data.get("algorithm_version") != CHECKPOINT_ALGORITHM_VERSION:
                sys.stdout.write(
                    ">>> [AnharmonicEngine] Checkpoint algorithm version mismatch. Starting fresh.\n"
                )
                return set(), None
            if data.get("structure_hash") != self._fingerprint_structure(self.primitive):
                sys.stdout.write(
                    ">>> [AnharmonicEngine] Checkpoint structure hash mismatch. Starting fresh.\n"
                )
                return set(), None
            if (not self._potential_identity()["verified"]
                    or data.get("potential_hash") != self._fingerprint_potential()):
                sys.stdout.write(
                    ">>> [AnharmonicEngine] Checkpoint potential model mismatch. Starting fresh.\n"
                )
                return set(), None
            if (
                data.get("supercell_matrix") != self.supercell_scaling.tolist()
                or data.get("cutoff") != self.cutoff
                or data.get("disp_step") != self.h
            ):
                sys.stdout.write(
                    ">>> [AnharmonicEngine] Checkpoint supercell/cutoff/step parameters changed. Starting fresh.\n"
                )
                return set(), None

            if data.get("support") != self._checkpoint_support():
                raise ValueError("displacement selection or triplet cutoff changed")
            npz_cache = checkpoint_path.parent / data.get(
                "tensor_cache", checkpoint_path.with_suffix(".npz").name
            )
            if not npz_cache.is_file():
                return set(), None
            if data.get("tensor_sha256") != self._file_digest(npz_cache):
                raise ValueError("tensor checksum mismatch")
            with np.load(npz_cache, allow_pickle=False) as archive:
                loaded_ifc3 = archive["ifc3"]
            if loaded_ifc3.shape != expected_shape or not np.all(np.isfinite(loaded_ifc3)):
                return set(), None

            completed = set(data.get("completed_keys", []))
            if not completed.issubset(getattr(self, "_task_keys", set())):
                raise ValueError("checkpoint contains invalid displacement keys")
            sys.stdout.write(
                f">>> [AnharmonicEngine] Resumed verified checkpoint '{self.checkpoint_file.name}' "
                f"({len(completed)} blocks restored).\n"
            )
            sys.stdout.flush()
            return completed, loaded_ifc3
        except Exception as err:
            sys.stdout.write(
                f">>> [AnharmonicEngine] Checkpoint validation failed ({err}). Starting fresh.\n"
            )
            sys.stdout.flush()
            return set(), None

    def _print_banner(self, total_tasks: int, total_evals: int) -> None:
        """
        Renders a standardized execution banner and aligned table header
        strictly formatted to an 80-character terminal border width.
        """
        sep = "=" * 80
        num_prim = self.primitive.num_atoms
        num_sc = self.supercell.num_atoms if self.supercell else 0
        sc_s = self.supercell_scaling
        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write("  CANVAS ANHARMONIC IFC3 DISPLACEMENT ENGINE\n")
        sys.stdout.write(
            f"  Supercell Expansion   : {sc_s[0]}x{sc_s[1]}x{sc_s[2]} "
            f"({num_sc} atoms, Primitive: {num_prim})\n"
        )
        sys.stdout.write(
            f"  Displacement Step (h) : +/-{self.h:.4f} Å | Pair Cutoff: {self.cutoff:.2f} Å\n"
        )
        if all(self.primitive.pbc):
            symmetry = CrystalSymmetry(
                self.primitive, symprec=self.params["symmetry_prec"]
            )
            self._symmetry = symmetry
            sys.stdout.write(
                f"  Crystal Symmetry      : {symmetry.space_group} "
                f"(No. {symmetry.space_group_number}, {len(symmetry.rotations)} operations)\n"
            )
        sys.stdout.write(
            f"  Total Evaluations     : {total_evals} force evaluations ({total_tasks} blocks)\n"
        )
        sys.stdout.write(f"  Checkpoint File       : {self.checkpoint_file.name}\n")
        sys.stdout.write(f"{sep}\n")
        # Column formatting: 7 + 1 + 17 + 1 + 10 + 1 + 20 + 1 + 13 + 1 + 8 = exactly 80 chars
        sys.stdout.write(
            f"{'Block':^7}|{'Evaluations':^17}|{'Progress':^10}|"
            f"{'Pair (j_p, k_sc)':^20}|{'Axes (b, g)':^13}|{'Type':^8}\n"
        )
        sys.stdout.write(f"{'-' * 80}\n")
        sys.stdout.flush()

    def extract_ifc3(self) -> Tuple[np.ndarray, float, float]:
        """
        Extract or load IFC3, then apply the selected permutation and ASR
        constraints. Report the largest of all three translational residuals.

        Returns
        -------
        Tuple[np.ndarray, float, float]
            (ifc3_tensor, asr_drift_before, asr_drift_after)
        """
        with ExitStack() as stack:
            return self._extract_ifc3(stack)

    def _displaced_samples(self, pending):
        """Yield the exact signed stencils for the uncommitted rows.

        Share a single F(0) among all diagonal stencils. As in serial runs,
        recalculating this reference checks the equilibrium force on resume.
        """
        h = self.h
        yield self.supercell
        for j, k, b, g, diagonal in pending:
            home = self.ref_sc_indices[j]
            for left in (h, -h):
                first = (home, b, left)
                if diagonal:
                    yield self._displace_structure([first])
                else:
                    for right in (h, -h):
                        yield self._displace_structure([first, (k, g, right)])

    def _extract_ifc3(self, stack):
        """Keep the force pool alive until the last complete stencil commits."""
        from canvas.potentials.derivatives import select_method, third_rows

        if self.params["input_fc3_file"]:
            if self.params["derivative_method"] == "autodiff":
                raise ValueError("Imported FC3 cannot be differentiated")
            from canvas.core.structure import read_poscar
            from canvas.phonon.interchange import (
                _read_native_triplet_cutoff,
                read_third_order_force_constants,
            )

            filename = self.params["input_fc3_file"]
            saved_cutoff = _read_native_triplet_cutoff(filename)
            if saved_cutoff is not None:
                if self.triplet_cutoff is not None and not np.isclose(
                    saved_cutoff, self.triplet_cutoff, atol=1e-8, rtol=0,
                ):
                    raise ValueError("Configured triplet_cutoff differs from the IFC3 archive.")
                self.triplet_cutoff = saved_cutoff
            self.supercell = read_poscar(self.params["fc3_supercell_file"])
            self.supercell.pbc = self.primitive.pbc
            ifc3, self.prim_indices, self.r_shifts = read_third_order_force_constants(
                filename, self.primitive, self.supercell, self.supercell_scaling,
            )
            self.ref_sc_indices = AnharmonicTripletEngine.get_home_cell_sc_indices(
                self.primitive.num_atoms, self.supercell.num_atoms,
                self.prim_indices, self.r_shifts,
            )
            return self._project_ifc3(ifc3)

        self.actual_method = select_method(self.potential, self.params)
        ad = self.actual_method == "autodiff"
        resources = current_execution(self.params)
        if ad and (resources["num_workers"] > 1 or resources["inference_batch"] > 1
                   or resources["parallel_backend"] == "mpi"):
            raise ValueError("Autodiff IFC3 requires a single unbatched derivative graph")
        start_time = time.time()
        self._initialize_supercell_and_pairs()
        assert self.supercell is not None
        assert self.prim_indices is not None
        assert self.r_shifts is not None

        num_prim = self.primitive.num_atoms
        num_sc = self.supercell.num_atoms
        h = self.h

        # Build symmetry-reduced perturbation task schedule
        tasks: List[Tuple[int, int, int, int, bool]] = []
        total_evals = 0
        ref_map = {sc_idx: p_idx for p_idx, sc_idx in enumerate(self.ref_sc_indices)}
        candidate_pairs = set(self.pairs)
        sampled_pairs = np.zeros((num_prim, num_sc), dtype=bool)

        for j_prim, k_sc in self.pairs:
            j_sc = self.ref_sc_indices[j_prim]
            k_prim = ref_map.get(k_sc)
            # Skip only when the reverse pair is also scheduled for sampling.
            if k_prim is not None and k_prim < j_prim and (k_prim, j_sc) in candidate_pairs:
                continue
            sampled_pairs[j_prim, k_sc] = True
            if k_prim is not None:
                sampled_pairs[k_prim, j_sc] = True

            for b in range(3):
                for g in range(3):
                    # On-site cross-axis reduction: j_sc == k_sc and g < b
                    if j_sc == k_sc and g < b:
                        continue
                    is_diag = (j_sc == k_sc) and (b == g)
                    tasks.append((j_prim, k_sc, b, g, is_diag))
                    total_evals += 2 if is_diag else 4

        self.ifc3_full_evaluations = total_evals
        groups = _group_stencils(self, tasks)
        if len(groups) < len(tasks):
            reduced = sum(2 if task[-1] else 4 for task in groups)
            print(
                f">>> [IFC3] Space group: {len(tasks)} -> {len(groups)} "
                f"stencils, {total_evals} -> {reduced} displaced force calls."
            )
            total_evals = reduced
        digest = hashlib.sha256()
        if ad:
            digest.update(b"autodiff")
        for task, images in groups.items():
            digest.update(bytes(str(task), "ascii"))
            for target, indices, matrix, sign in images:
                digest.update(bytes(str(target), "ascii"))
                digest.update(indices.tobytes())
                digest.update((sign * matrix).tobytes())
        self._stencil_digest = digest.hexdigest()
        self._task_keys = {f"{j}_{k}_{b}_{g}" for j, k, b, g, _ in groups}
        self.ifc3_evaluations = 0 if ad else total_evals
        if ad:
            total_evals = len(groups)
            print(f">>> [IFC3] {total_evals} Cartesian third-derivative rows")
        else:
            self._print_banner(len(groups), total_evals)

        expected_shape = (num_prim, 3, num_sc, 3, num_sc, 3)
        completed_keys, loaded_ifc3 = self._load_checkpoint(expected_shape)
        ifc3 = (
            loaded_ifc3
            if loaded_ifc3 is not None
            else np.zeros(expected_shape, dtype=np.float64)
        )

        reconstructed = {t for images in groups.values() for t, *_ in images}
        if ad:
            # K[j0,b,k,g,i,a] = -d²F[i,a]/(du[j0,b]du[k,g]).
            # The last Cartesian axis is the complete supercell response.
            # Keep all K[i,j,:] rows for one i adjacent. third_rows caches
            # only the most recent d²E/du_i du, not the full second graph.
            # Sorting changes traversal only. The checkpoint keys and the
            # canonical stencil digest above are independent of this order.
            groups = dict(sorted(groups.items(), key=lambda t: (t[0][0], t[0][2])))
            pairs = (
                (3 * self.ref_sc_indices[j] + b, 3 * k + g)
                for j, k, b, g, _ in groups
                if f"{j}_{k}_{b}_{g}" not in completed_keys
            )
            derivatives = third_rows(self.potential, self.supercell, pairs)
            self.ifc3_resumed = 0
        else:
            self.ifc3_resumed = sum(
                2 if diag else 4
                for j, k, b, g, diag in groups
                if f"{j}_{k}_{b}_{g}" in completed_keys
            )
            pending = [
                (j, k, b, g, diag)
                for j, k, b, g, diag in groups
                if f"{j}_{k}_{b}_{g}" not in completed_keys
            ]
            evaluate = stack.enter_context(force_evaluator(self.potential, resources))
            samples = evaluate(self._displaced_samples(pending))

            def force():
                # Detach views before advancing a calculator with scratch arrays.
                return DisplacementRunner._validate_force_array(
                    next(samples), num_sc, "IFC3"
                ).copy()

            f_zero = force()
        eval_count = 0
        blocks_done = 0

        for task, images in groups.items():
            j_prim, k_sc, b, g, is_diag = task
            task_key = f"{j_prim}_{k_sc}_{b}_{g}"
            j_sc = self.ref_sc_indices[j_prim]
            step_evals = 1 if ad else (2 if is_diag else 4)

            if task_key in completed_keys:
                eval_count += step_evals
                blocks_done += 1
                continue

            if ad:
                response = next(derivatives).reshape(num_sc, 3)
            elif is_diag:
                # -d²F/du² (eV/Å³) uses the same F(0) at all diagonal entries.
                f_pos, f_neg = force(), force()
                d2f = (f_pos - 2.0 * f_zero + f_neg) / (h ** 2)
            else:
                # Mixed second derivatives consume (++,+-,-+,--) in this order.
                f_pp, f_pm, f_mp, f_mm = force(), force(), force(), force()
                d2f = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h ** 2)

            # General rotations give linear combinations of stencils. Each
            # checkpoint holds the accumulated contributions of completed keys.
            if not ad:
                response = -d2f
            if task not in reconstructed:
                ifc3[j_prim, b, k_sc, g] = response
                if k_sc in ref_map:
                    ifc3[ref_map[k_sc], g, j_sc, b] = response
            for target, indices, matrix, weight in images:
                j, k, beta, gamma, _ = target
                transformed = ifc3[j, beta, k, gamma]
                transformed[indices] += weight * (response @ matrix)
                if k in ref_map:
                    home = self.ref_sc_indices[j]
                    ifc3[ref_map[k], gamma, home, beta] = transformed

            eval_count += step_evals
            blocks_done += 1
            completed_keys.add(task_key)

            if blocks_done % self.checkpoint_interval == 0 or eval_count == total_evals:
                self._save_checkpoint(sorted(completed_keys), ifc3)

            # Log formatted execution progress strictly aligned to 80 characters
            if eval_count % self.print_interval < 4 or eval_count == total_evals:
                eval_str = f"{eval_count:5d} / {total_evals:5d}"
                pct_str = f"{100.0 * eval_count / max(1, total_evals):5.1f} %"
                pair_str = f"({j_prim + 1}, {k_sc + 1})"
                axes_str = f"({b + 1}, {g + 1})"
                type_str = "Diag" if is_diag else "Cross"

                sys.stdout.write(
                    f"{blocks_done:^7}|{eval_str:^17}|{pct_str:^10}|"
                    f"{pair_str:^20}|{axes_str:^13}|{type_str:^8}\n"
                )
                sys.stdout.flush()

        sys.stdout.write(f"{'=' * 80}\n")
        elapsed = time.time() - start_time
        sys.stdout.write(
            f">>> [AnharmonicEngine] {self.actual_method} IFC3 extraction finished in {elapsed:.2f} s.\n"
        )
        sys.stdout.flush()

        return self._project_ifc3(ifc3, sampled_pairs)

    def _project_ifc3(self, ifc3, sampled_pairs=None):
        """Apply independently selected ASR and S3 constraints in compact form."""
        ops = AnharmonicTripletEngine
        idx, home = self.prim_indices, self.ref_sc_indices
        tm = ops.build_translation_lookup_table(self.supercell, idx, self.r_shifts)
        before = ops.compute_max_asr_drift(ifc3, idx, home, tm)
        if (
            self.params["input_fc3_file"] and self.asr_mode == "none"
            and not self.s3_symmetrize
        ):
            return ifc3, before, before
        partial = sampled_pairs is not None and not np.all(sampled_pairs)
        if self.s3_symmetrize and (partial or self.asr_mode == "none"):
            ifc3 = ops.symmetrize_s3_permutations(
                ifc3, idx, home, tm,
                sampled_pairs=sampled_pairs if partial else None,
            )

        support = None
        if self.triplet_cutoff is not None:
            support = ops._triplet_support(
                self.primitive, self.supercell, idx, self.r_shifts,
                self.triplet_cutoff,
            )
        self._triplet_support_count = (
            int(np.count_nonzero(support)) if support is not None else None
        )
        if partial and not self.s3_symmetrize:
            sampled = sampled_pairs[:, :, None]
            support = (
                np.broadcast_to(sampled, (len(home), len(idx), len(idx)))
                if support is None else support & sampled
            )
        if support is not None:
            ifc3 = ifc3 * support[:, None, :, None, :, None]

        if self.asr_mode != "none":
            iters = self.asr_iters if self.asr_mode == "iterative" else 1
            if not self.s3_symmetrize:
                ifc3 = ops._asr_without_permutation(
                    ifc3, idx, home, tm, support, iters, self.asr_tol
                )
            elif support is None:
                ifc3 = ops.enforce_third_order_asr(
                    ifc3, supercell=self.supercell, prim_indices=idx,
                    r_shifts=self.r_shifts, max_iters=iters, tol=self.asr_tol,
                )
            else:
                ifc3 = ops._enforce_supported_asr(
                    ifc3, support, self.supercell, idx, self.r_shifts,
                    max_iters=iters, tol=self.asr_tol,
                )
        after = ops.compute_max_asr_drift(ifc3, idx, home, tm)
        return ifc3, before, after

    def _ensure_harmonic_fc2(self) -> StrictForceConstants:
        """
        Retrieves or evaluates harmonic 2nd-order force constants (IFC2) and verifies
        that `fc2_data.primitive` strictly matches the current relaxed unit cell.
        """
        if self.fc2_data is not None:
            fc2_hash = self._fingerprint_structure(self.fc2_data.primitive)
            curr_hash = self._fingerprint_structure(self.primitive)
            if fc2_hash != curr_hash:
                raise ValueError(
                    "[AnharmonicEngine] Supplied `fc2_data.primitive` does not match "
                    "the equilibrium primitive structure used for IFC3 extraction."
                )
        elif self.params["input_fc2_file"]:
            from canvas.core.structure import read_poscar
            from canvas.phonon.interchange import read_force_constants

            supercell = read_poscar(self.params["fc2_supercell_file"])
            supercell.pbc = self.primitive.pbc
            self.fc2_data = read_force_constants(
                self.params["input_fc2_file"], self.primitive, supercell, self.ifc2_supercell,
            )
        if self.fc2_data is not None:
            if self._project_supplied_fc2:
                self.fc2_data = replace(self.fc2_data, ifc=self.fc2_data.ifc.copy())
                self.fc2_data.apply_asr(self._fc2_asr)
                self._project_supplied_fc2 = False
            return self.fc2_data

        sys.stdout.write(
            f">>> [AnharmonicEngine] Extracting harmonic IFC2 on {self.ifc2_supercell}...\n"
        )
        sys.stdout.flush()

        runner = DisplacementRunner(
            primitive=self.primitive,
            potential=self.potential,
            supercell_scaling=self.ifc2_supercell,
            disp_delta=self.ifc2_disp,
            asr_mode=self._fc2_asr,
            resume_calc=False,
            checkpoint_file=str(self.checkpoint_file.with_name(
                self.checkpoint_file.stem + "_ifc2.json"
            )),
        )
        runner.displacement_symmetry = self.params[
            "displacement_symmetry"
        ] and _supports_symmetry(self.potential, self.params["symmetry_check"])
        runner.symmetry_prec = self.params["symmetry_prec"]
        runner.symmetry_check = self.params["symmetry_check"]
        runner.derivative_method = self.params["derivative_method"]
        runner.execution_params = current_execution(self.params)
        self.fc2_data = runner.run()
        self._project_supplied_fc2 = False
        self.ifc2_evaluations = runner.displacement_evaluations
        self.ifc2_probes = runner.probe_evaluations
        return self.fc2_data

    def run(self) -> AnharmonicResult:
        """
        Master execution pipeline orchestrating pre-relaxation, IFC3 extraction,
        S3+ASR projection, 3-phonon BTE solving, and publication deliverable export.

        Returns
        -------
        AnharmonicResult
            Encapsulated IFC3 and three-phonon transport observables container.
        """
        validate_execution_support(self.params, "anharmonic")
        protected = {
            Path(self.params[key]).expanduser().resolve()
            for key in ("input_fc2_file", "input_fc3_file", "input_fc4_file",
                        "fc2_supercell_file", "fc3_supercell_file")
            if self.params[key]
        }
        outputs = [
            Path(self.params[key]).expanduser().resolve()
            for key in ("output_fc2_file", "output_fc3_file") if self.params[key]
        ]
        if any(path in protected for path in outputs) or len(set(outputs)) != len(outputs):
            raise ValueError("Force-constant output paths must be distinct from inputs and one another.")
        if self.auto_relax:
            self._pre_relax()

        # Share one immutable model across the two displacement schedules.
        # Close the force pool before allocating the scattering worker tables.
        with _force_worker_session(self.potential):
            ifc3, asr_before, asr_after = self.extract_ifc3()
            assert self.supercell is not None
            assert self.prim_indices is not None
            assert self.r_shifts is not None
            cached_fc2 = self.fc2_data is not None
            if self.calculate_scattering or self.params["output_fc2_file"]:
                fc2 = self._ensure_harmonic_fc2()

        scattering_data: Dict[str, Any] = {}
        if self.calculate_scattering:
            scat_engine = ThreePhononScatteringEngine(
                fc2_data=fc2,
                ifc3=ifc3,
                prim_indices_3rd=self.prim_indices,
                r_shifts_3rd=self.r_shifts,
                supercell_3rd=self.supercell,
                q_mesh=self.q_mesh,
                q_grid_type=self.q_grid_type,
                temperatures=self.temperatures,
                smearing_width=self.smearing_width,
                freq_cutoff_thz=self.freq_cutoff_thz,
                freq_regularization_thz=self.freq_reg_thz,
                calc_sparse_tol=self.calc_sparse_tol,
                triplet_cutoff=self.triplet_cutoff,
            )
            scat_engine.configure_transport(
                **{key: self.params[key] for key in TRANSPORT_OPTIONS}
            )
            scat_engine._execution_params = current_execution(self.params)
            scattering_data = scat_engine.run()

        # Build standardized result data container conforming to SSOT
        result = AnharmonicResult(
            primitive=self.primitive,
            supercell=self.supercell,
            supercell_matrix=self.supercell_scaling,
            prim_indices=self.prim_indices,
            r_shifts=self.r_shifts,
            ifc3=ifc3,
            cutoff=self.cutoff,
            displacement_step=self.h,
            asr_violation_before=asr_before,
            asr_violation_after=asr_after,
            fc2_data=self.fc2_data,
            q_frac=scattering_data.get("q_frac", np.zeros((0, 3))),
            q_cart=scattering_data.get("q_cart", np.zeros((0, 3))),
            frequencies_thz=scattering_data.get("frequencies_thz", np.zeros((0, 0))),
            group_velocities_kms=scattering_data.get(
                "group_velocities_kms", np.zeros((0, 0, 3))
            ),
            w_plus_thz_inv=scattering_data.get("w_plus_thz_inv", np.zeros((0, 0))),
            w_minus_thz_inv=scattering_data.get("w_minus_thz_inv", np.zeros((0, 0))),
            total_phase_space=float(scattering_data.get("total_phase_space", 0.0)),
            mean_phase_space=float(scattering_data.get("mean_phase_space", 0.0)),
            sum_phase_space=float(scattering_data.get("sum_phase_space", 0.0)),
            temperatures=scattering_data.get(
                "temperatures", np.asarray(self.temperatures, dtype=np.float64)
            ),
            reference_temperature=self.reference_temperature,
            linewidths_thz=scattering_data.get("linewidths_thz", np.zeros((0, 0, 0))),
            lifetimes_ps=scattering_data.get("lifetimes_ps", np.zeros((0, 0, 0))),
            kappa_tensors=scattering_data.get("kappa_tensors", np.zeros((0, 3, 3))),
            triplet_cutoff=self.triplet_cutoff,
        )

        result.asr_mode = self.asr_mode
        result.s3_symmetrize = self.s3_symmetrize
        for name in (
            "three_phonon_linewidths_thz", "isotope_linewidths_thz",
            "ifc3_interpolation", "mass_variances", "integration_method",
            "rta_kappa_tensors",
            "bte_solver", "bte_iterations", "bte_residuals",
            "normal_linewidths_thz", "umklapp_linewidths_thz",
            "boundary_linewidths_thz", "boundary_mfp_nm",
            "mode_kappa_tensors", "atom_weights", "mean_free_paths_nm",
            "transport_direction", "transport_vectors_nm", "four_phonon_channels_thz",
        ):
            if name in scattering_data:
                setattr(result, name, scattering_data[name])
        stats = result.symmetry_statistics
        stats.update(scattering_data.get("symmetry_statistics", {}))
        if hasattr(self, "_symmetry"):
            stats.update(
                space_group=self._symmetry.space_group,
                space_group_number=self._symmetry.space_group_number,
                point_group=self._symmetry.point_group,
                symmetry_operations=len(self._symmetry.rotations),
            )
        generated = not cached_fc2 and hasattr(self, "ifc2_evaluations")
        stats.update(
            symmetry_prec=self.params["symmetry_prec"],
            displacement_symmetry=self.params["displacement_symmetry"],
            full_ifc2=6 * self.primitive.num_atoms if generated else 0,
            reduced_ifc2=self.ifc2_evaluations if generated else 0,
            sampled_pair_count=(
                len(self.pairs) if not self.params["input_fc3_file"] else None
            ),
            half_min_plane_spacing=(
                AnharmonicTripletEngine.compute_supercell_inradius(self.supercell)
            ),
            triplet_support_count=getattr(self, "_triplet_support_count", None),
            full_ifc3=getattr(self, "ifc3_full_evaluations", 0),
            reduced_ifc3=getattr(self, "ifc3_evaluations", 0),
            derivative_method=getattr(self, "actual_method", "imported"),
            equilibrium=int(getattr(self, "actual_method", "") == "finite_difference"),
            probes=(self.ifc2_probes if generated else 0)
            + getattr(self, "ifc3_probes", 0),
            resumed=getattr(self, "ifc3_resumed", 0),
        )
        stats["full_calls"] = (
            stats["full_ifc2"] + stats["full_ifc3"] + stats["equilibrium"]
        )
        stats["planned_calls"] = (
            stats["reduced_ifc2"] + stats["reduced_ifc3"] + stats["equilibrium"]
        )
        stats["actual_calls"] = (
            stats["planned_calls"] + stats["probes"] - stats["resumed"]
        )
        print(result._symmetry_summary(), end="")

        # Standard multi-format serialization
        p = f"{self.output_prefix}_" if self.output_prefix else ""
        native_fc3 = f"{p}force_constants_3rd.npz"
        if Path(native_fc3).resolve() not in protected:
            result.save_ifc3_npz(native_fc3)
        text_fc3 = f"{p}force_constants_3rd.txt"
        if Path(text_fc3).resolve() not in protected:
            result.save_ifc3_txt(text_fc3, threshold=self.sparse_threshold)

        if self.params["output_fc3_file"]:
            result.save_phono3py(self.params["output_fc3_file"])
        if self.params["output_fc2_file"]:
            result.fc2_data.save_phonopy(self.params["output_fc2_file"])

        if result.has_scattering:
            result.save_scattering_dat(f"{p}scattering.dat")
            result.save_conductivity_dat(f"{p}conductivity.dat")
            if result.mode_kappa_tensors is not None:
                result.save_modal_data(p)

        report_file = self.params.get("output_report") or f"{p}report.txt"
        plot_file = self.params.get("output_plot") or f"{p}summary.pdf"
        result.save_report(report_file)
        if self.params.get("auto_plot", True):
            result.plot(plot_file)

        return result


# Backward compatibility alias
IFC3Engine = AnharmonicEngine

__all__ = ["AnharmonicEngine", "IFC3Engine"]
