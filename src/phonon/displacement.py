"""CANVAS harmonic phonon finite-displacement and restart-safe IFC2 evaluation.

This module preserves the existing public ``DisplacementRunner`` API.

For a reference atom (kappa, alpha), the harmonic force constants are

    Phi[kappa, alpha, j, beta] = -d F[j, beta] / d u[kappa, alpha]

and are estimated by the symmetric Cartesian finite difference

    Phi = -(F(+h) - F(-h)) / (2 h).

Each completed *pair* of force calls is checkpointed atomically. Restart data
are reused only when the structure, periodic cell, supercell construction,
finite-displacement step, and potential identity match the current calculation.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path
import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from canvas.core.execution import current_execution, force_evaluator
from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.core.progress import report_progress
from canvas.io.checkpoint import reconstruct_structure, resolve_checkpoint_read_path
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint, sanitize_for_json
from canvas.phonon.force_constants import StrictForceConstants
from canvas.potentials.base import BasePotential
from canvas.potentials._compat import checkpoint_class

_CHECKPOINT_VERSION = 3


def _sha256_file(path: Path) -> str:
    """Hash model bytes in chunks without loading a large checkpoint into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_array(values: Any, decimals: int = 12) -> list:
    """Create a deterministic, JSON-compatible representation of geometry."""
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("Structure contains non-finite coordinates or lattice vectors")
    return np.round(array, decimals=decimals).tolist()


class DisplacementRunner:
    """Compute compact harmonic IFC2 by central finite differences.

    Public constructor and ``run()`` signature intentionally match the original
    implementation. All additional routines are private implementation details.
    """

    def __init__(
        self,
        primitive: Structure,
        potential: BasePotential,
        supercell_scaling: Any,
        disp_delta: float = 0.01,
        asr_mode: str = "simple",
        resume_calc: bool = False,
        checkpoint_file: str = "checkpoint.json",
    ) -> None:
        self.primitive = primitive
        self.potential = potential
        self.supercell_scaling = supercell_scaling
        self.disp_delta = disp_delta
        self.asr_mode = asr_mode
        self.resume_calc = resume_calc
        self.checkpoint_file = Path(checkpoint_file)

    def _potential_identity(self) -> Dict[str, Any]:
        """Fingerprint a calculator using its class and known model attributes.

        For file-backed calculators this includes the actual model SHA-256 digest,
        so replacing a model at the same filesystem path invalidates old results.
        Non-file calculators may expose a stable ``checkpoint_fingerprint`` string
        or property. A calculator without either an identifiable model file or a
        custom fingerprint is conservatively marked non-resumable: such a restart
        is refused rather than silently reusing incompatible forces.
        """
        cls = type(self.potential)
        identity: Dict[str, Any] = {"class": checkpoint_class(cls)}
        custom = getattr(self.potential, "checkpoint_fingerprint", None)
        if custom is not None:
            custom = custom() if callable(custom) else custom
            if not isinstance(custom, (str, int, float, bool)):
                raise TypeError("checkpoint_fingerprint must be a stable scalar")
            identity["custom_fingerprint"] = str(custom)
            return identity

        model = getattr(self.potential, "model_path", None)
        if model is None:
            model = getattr(self.potential, "model_file", None)
        if isinstance(model, (str, Path)):
            model_path = Path(model).expanduser().resolve()
            if model_path.is_file():
                identity["model_sha256"] = _sha256_file(model_path)
                identity["configuration"] = sanitize_for_json(
                    {
                        key: getattr(self.potential, key)
                        for key in ("dataset_type", "dtype", "calculator_kwargs")
                        if hasattr(self.potential, key)
                    }
                )
                calculator = getattr(self.potential, "_calculator", None)
                if calculator is not None and hasattr(calculator, "head"):
                    identity["resolved_head"] = str(calculator.head)
                return identity

        # The bundled LJ calculator has no model file. Bind its actual
        # parameters and implementation. A subclass may implement a different
        # force law and must supply its own fingerprint.
        from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

        if cls is LennardJonesPotential:
            from canvas.io.checkpoint import calculation_identity

            identity["lj_sha256"] = calculation_identity(
                [], self.potential, {}, "phonon_lj"
            )
            return identity
        identity["unverified"] = True
        return identity

    def _calculation_fingerprint(
        self,
        sc_struct: Structure,
        prim_idx: np.ndarray,
        r_shifts: np.ndarray,
        m_mat: np.ndarray,
        ref_indices: List[int],
    ) -> Tuple[str, Dict[str, Any]]:
        """Build a deterministic snapshot of everything that controls raw IFC2."""
        periodic = np.asarray(self.primitive.pbc, dtype=bool)
        primitive_frac = self.primitive.frac_coords.copy()
        supercell_frac = sc_struct.frac_coords.copy()
        primitive_frac[:, periodic] %= 1.0
        supercell_frac[:, periodic] %= 1.0
        details: Dict[str, Any] = {
            "algorithm_version": _CHECKPOINT_VERSION,
            "primitive": {
                "elements": list(self.primitive.elements),
                "lattice": _canonical_array(self.primitive.lattice),
                "fractional_coords": _canonical_array(primitive_frac),
            },
            "supercell": {
                "elements": list(sc_struct.elements),
                "lattice": _canonical_array(sc_struct.lattice),
                "fractional_coords": _canonical_array(supercell_frac),
                "primitive_indices": np.asarray(prim_idx, dtype=int).tolist(),
                "lattice_shifts": _canonical_array(r_shifts),
                "reference_indices": list(ref_indices),
            },
            "supercell_matrix": m_mat.tolist(),
            "displacement_angstrom": float(self.disp_delta),
            "potential": self._potential_identity(),
        }
        # Raw force derivatives do not depend on isotope masses. A resumed
        # deck does, through D_ij = Phi_ij / sqrt(m_i m_j). Bind an explicit
        # amu override in primitive atom order without invalidating ordinary
        # pre-MPI checkpoints or changing standalone force-constant imports.
        masses = getattr(self, "atomic_masses", None)
        if masses is not None:
            details["atomic_masses"] = np.asarray(masses, dtype=float).tolist()
        if not np.all(periodic):
            details["periodic_axes"] = periodic.tolist()
        serialized = json.dumps(
            details, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        return fingerprint, details

    @staticmethod
    def _validate_force_array(forces: Any, count: int, label: str) -> np.ndarray:
        """Reject silently broadcastable or malformed calculator output."""
        data = np.asarray(forces, dtype=np.float64)
        if data.shape != (count, 3):
            raise ValueError(
                f"{label} forces have shape {data.shape}; expected ({count}, 3)"
            )
        if not np.all(np.isfinite(data)):
            raise FloatingPointError(f"{label} forces contain NaN or infinity")
        return data

    @staticmethod
    def _parse_completed(raw: Any, num_prim: int) -> Set[Tuple[int, int]]:
        """Validate checkpoint task keys before using them to skip calculations."""
        if not isinstance(raw, list):
            raise ValueError(
                "Invalid checkpoint: completed_displacements must be a list"
            )
        completed: Set[Tuple[int, int]] = set()
        for item in raw:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"Invalid checkpoint displacement key: {item!r}")
            kp, alpha = item
            if not isinstance(kp, int) or not isinstance(alpha, int):
                raise ValueError(f"Invalid checkpoint displacement indices: {item!r}")
            if not (0 <= kp < num_prim and 0 <= alpha < 3):
                raise ValueError(f"Out-of-range checkpoint displacement key: {item!r}")
            pair = (kp, alpha)
            if pair in completed:
                raise ValueError(f"Duplicate checkpoint displacement key: {item!r}")
            completed.add(pair)
        return completed

    def run(self) -> StrictForceConstants:
        """Return IFC2 for a periodic supercell (eV/Angstrom**2).

        Each completed displacement consists of both +h and -h evaluations. A
        failed or incomplete pair is never added to the restart checkpoint.
        Checkpoint tensors always contain *raw* IFC2; the ASR is applied only to
        a separate result object after all required displacements are available.
        """
        h = float(self.disp_delta)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError("disp_delta must be a strictly positive finite number")

        m_mat = np.asarray(self.supercell_scaling)
        if m_mat.ndim == 1 and m_mat.shape == (3,):
            m_mat = np.diag(m_mat)
        if m_mat.shape != (3, 3):
            raise ValueError(
                "supercell_scaling must be three repetitions or a 3x3 matrix"
            )
        if not np.all(np.isfinite(m_mat)) or not np.all(m_mat == np.rint(m_mat)):
            raise ValueError("supercell_scaling must contain finite integer entries")
        m_mat = np.asarray(m_mat, dtype=int)
        if round(np.linalg.det(m_mat)) == 0:
            raise ValueError("supercell_scaling must be non-singular")

        sc_struct, prim_idx, r_shifts = StructureBuilder.make_supercell(
            self.primitive, self.supercell_scaling
        )
        num_prim = int(self.primitive.num_atoms)
        num_sc = int(sc_struct.num_atoms)
        if num_prim < 1 or num_sc < num_prim:
            raise ValueError("Invalid primitive or supercell atom count")
        prim_idx = np.asarray(prim_idx, dtype=int)
        r_shifts = np.asarray(r_shifts, dtype=np.float64)
        if prim_idx.shape != (num_sc,) or r_shifts.shape != (num_sc, 3):
            raise ValueError("Supercell builder returned malformed atom mappings")
        if not np.all((prim_idx >= 0) & (prim_idx < num_prim)):
            raise ValueError(
                "Supercell builder returned out-of-range primitive indices"
            )

        # Exactly one home-cell image must exist for each primitive basis atom.
        ref_sc_indices: List[int] = []
        for kp in range(num_prim):
            matches = np.flatnonzero(
                (prim_idx == kp) & np.all(np.isclose(r_shifts, 0.0, atol=1e-6), axis=1)
            )
            if len(matches) != 1:
                raise RuntimeError(
                    f"Primitive atom {kp}: expected one home-cell image, found {len(matches)}"
                )
            ref_sc_indices.append(int(matches[0]))

        fingerprint, fingerprint_details = self._calculation_fingerprint(
            sc_struct, prim_idx, r_shifts, m_mat, ref_sc_indices
        )
        from canvas.potentials.derivatives import (
            _site_products, hessian_rows, requested_method, select_method,
        )

        self.actual_method = select_method(self.potential, vars(self))
        ad = self.actual_method == "autodiff"
        resources = current_execution(getattr(self, "execution_params", None))
        if ad and (resources["num_workers"] > 1
                   or resources["parallel_backend"] == "mpi"):
            raise ValueError("FC2 autodiff requires num_workers=1")
        symmetry_plan = None
        self.probe_evaluations = 0
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file,
                legacy_names=("CHECKPOINT_PHONON.json", "CHECKPOINT.json"),
            )
            if self.resume_calc
            else self.checkpoint_file
        )
        ckpt = None
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if not isinstance(ckpt, dict) or ckpt.get("task_type") != "phonon":
                raise ValueError("Invalid phonon checkpoint format")

        # Direct runner users can opt into the same automatic planning as
        # PhononEngine. An explicit symmetry opt-out always takes precedence.
        automatic = ad and requested_method(vars(self)) == "auto"
        reduce = getattr(self, "displacement_symmetry", automatic) and getattr(
            self.potential, "ifc3_space_group", True
        )
        if ad and reduce:
            from canvas.phonon.displacement_symmetry import _supports_symmetry

            # Never rotate a fixed external field. A pre-existing full AD
            # checkpoint must retain its Cartesian row basis on restart.
            previous = None if ckpt is None else ckpt.get("fingerprint_details")
            reduce = (
                _supports_symmetry(self.potential)
                and np.dtype(self.potential.dtype) == np.dtype(np.float64)
                and (ckpt is None or (
                    isinstance(previous, dict) and "displacement_symmetry" in previous
                ))
            )
        if reduce:
            from canvas.phonon.displacement_symmetry import (
                DisplacementSymmetry, _HessianSymmetry,
            )

            symprec = float(getattr(self, "symmetry_prec", 1e-5))
            if not math.isfinite(symprec) or symprec <= 0:
                raise ValueError("symmetry_prec must be finite and positive")
            try:
                if ad:
                    symprec = min(symprec, 1e-10)
                    plan = _HessianSymmetry(sc_struct, ref_sc_indices, symprec)
                    # If the orbit saves no reverse sweeps, keep exact rows.
                    if len(plan.tasks) < 3 * num_prim:
                        symmetry_plan = plan
                else:
                    symmetry_plan = DisplacementSymmetry(
                        sc_struct, ref_sc_indices, symprec
                    )
            except (ValueError, np.linalg.LinAlgError) as exc:
                warnings.warn(
                    f"IFC2 symmetry planning failed. Using full displacements. {exc}",
                    RuntimeWarning, stacklevel=2,
                )
            if symmetry_plan is not None and getattr(self, "symmetry_check", False):
                from canvas.phonon.displacement_symmetry import _check_force_covariance

                passed, self.probe_evaluations = _check_force_covariance(
                    sc_struct, self.potential, symmetry_plan.operations, h
                )
                if not passed:
                    symmetry_plan = None
        if symmetry_plan is not None:
            fingerprint_details["displacement_symmetry"] = {
                "version": 2,
                "symmetry_prec": symprec,
                "tasks": symmetry_plan.tasks,
                "directions": [
                    symmetry_plan.directions[key].tolist()
                    for key in symmetry_plan.tasks
                ],
            }
        if ad:
            fingerprint_details["derivative_method"] = self.actual_method
        if ad or symmetry_plan is not None:
            serialized = json.dumps(
                fingerprint_details, sort_keys=True, separators=(",", ":"),
                allow_nan=False,
            )
            fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        selected_pairs = set(
            symmetry_plan.tasks
            if symmetry_plan is not None
            else [(atom, axis) for atom in range(num_prim) for axis in range(3)]
        )
        total_disp_pairs = len(selected_pairs)
        if automatic and symmetry_plan is None:
            print(f">>> [Hessian auto] Keeping all {3 * num_prim} Cartesian rows.")
        if ad and symmetry_plan is not None:
            print(
                f">>> [Hessian symmetry] {3 * num_prim} Cartesian rows -> "
                f"{total_disp_pairs} independent products "
                f"({self.probe_evaluations} force checks)."
            )
        elif symmetry_plan is not None:
            sys.stdout.write(
                f">>> [Displacement symmetry] {6 * num_prim} -> "
                f"{2 * total_disp_pairs} force evaluations "
                f"({100*(1-total_disp_pairs/(3*num_prim)):.2f}% saved, "
                f"{self.probe_evaluations} extra checks).\n"
            )
        total_evals = 0 if ad else total_disp_pairs * 2
        self.displacement_evaluations = total_evals
        ifc = np.zeros((num_prim, 3, num_sc, 3), dtype=np.float64)
        completed_pairs: Set[Tuple[int, int]] = set()

        if ckpt is not None:
            if fingerprint_details["potential"].get("unverified"):
                raise RuntimeError(
                    "Cannot safely resume: calculator has no model file or stable "
                    "checkpoint_fingerprint; restarting with old forces is unsafe"
                )
            if ckpt.get("fingerprint") != fingerprint:
                raise RuntimeError(
                    "Checkpoint does not match the current geometry, boundary flags, "
                    "potential, masses, supercell, displacement step or symmetry plan. "
                    "Use a different checkpoint_file "
                    "or deliberately start a fresh run with resume_calc=False."
                )
            saved_structure = reconstruct_structure(ckpt["primitive"])
            open_axes = ~np.asarray(self.primitive.pbc, dtype=bool)
            if (not np.array_equal(saved_structure.pbc, self.primitive.pbc)
                    or not np.allclose(
                        saved_structure.frac_coords[:, open_axes],
                        self.primitive.frac_coords[:, open_axes], atol=1e-12, rtol=0,
                    )):
                raise RuntimeError("Checkpoint boundary flags or nonperiodic coordinates do not match.")
            state = ckpt.get("engine_state")
            if not isinstance(state, dict):
                raise ValueError("Invalid checkpoint: missing engine_state")
            raw_ifc = state.get("ifc")
            if raw_ifc is None:
                raise ValueError("Invalid checkpoint: missing raw IFC2 tensor")
            saved_ifc = np.asarray(raw_ifc, dtype=np.float64)
            if saved_ifc.shape != ifc.shape or not np.all(np.isfinite(saved_ifc)):
                raise ValueError(
                    "Checkpoint IFC2 has incorrect shape or non-finite entries"
                )
            completed_pairs = self._parse_completed(
                state.get("completed_displacements", []), num_prim
            )
            if not completed_pairs.issubset(selected_pairs):
                raise ValueError("Checkpoint contains tasks outside displacement plan")
            if len(completed_pairs) != int(ckpt.get("completed_step", -1)):
                raise ValueError("Checkpoint completion count is inconsistent")
            if (
                ckpt.get("status") == "completed"
                and len(completed_pairs) != total_disp_pairs
            ):
                raise ValueError(
                    "Checkpoint reports completed but contains missing tasks"
                )
            # For external VASP jobs, replay the verified raw forces. The
            # derived IFC checkpoint alone cannot certify the electronic jobs.
            from canvas.potentials.dft.vasp import VASPPotential

            if isinstance(self.potential, VASPPotential):
                completed_pairs.clear()
            else:
                ifc[:] = saved_ifc
            sys.stdout.write(
                f"\n>>> [PhononEngine] Restored {len(completed_pairs)}/{total_disp_pairs} "
                f"validated displacement pairs from '{self.checkpoint_file.name}'.\n"
            )

        def build_result() -> StrictForceConstants:
            # Copy so the ASR projector can never mutate restartable raw IFC2.
            result = StrictForceConstants(
                primitive=self.primitive,
                supercell=sc_struct,
                supercell_matrix=m_mat,
                ifc=(
                    symmetry_plan.reconstruct(ifc)
                    if symmetry_plan is not None else ifc.copy()
                ),
                prim_indices=prim_idx,
                r_lattice_shifts=r_shifts,
            )
            if str(self.asr_mode).strip().lower() not in ("none", "off", "false"):
                result.apply_asr(mode=self.asr_mode)
            result.derivative_method = self.actual_method
            return result

        def progress():
            report_progress(
                "phonon_displacements", completed_pairs=len(completed_pairs),
                total_pairs=total_disp_pairs, checkpoint_step=len(completed_pairs),
                checkpoint_file=str(self.checkpoint_file.resolve()) if completed_pairs else None,
            )


        if len(completed_pairs) == total_disp_pairs:
            progress()
            return build_result()

        base_cart = np.asarray(sc_struct.cartesian_coords, dtype=np.float64)
        if base_cart.shape != (num_sc, 3) or not np.all(np.isfinite(base_cart)):
            raise ValueError("Invalid equilibrium supercell Cartesian coordinates")
        dir_names = ("x", "y", "z")
        w = 80
        amplitude = "AD" if ad else f"+/-{h:.4f} Å"
        sys.stdout.write(f"{'=' * w}\n")
        sys.stdout.write(
            "  CANVAS PHONON IFC ENGINE\n"
            f"  Supercell Multiplicity: {num_sc // num_prim} "
            f"(matrix={m_mat.tolist()})\n"
            f"  Supercell Atoms       : {num_sc} atoms (Primitive: {num_prim})\n"
            f"  Displacement Amplitude: {amplitude}\n"
            f"  Total Single Points   : {total_evals} evaluations ({total_disp_pairs} rows)\n"
            f"  Checkpoint File       : {self.checkpoint_file.name}\n"
            f"{'=' * w}\n"
            f"{'Pair':^6} | {'Atom':^6} | {'Elem':^6} | {'Axis':^6} | "
            f"{'Displacement':^18} | {'Status':^14}\n"
            f"{'-' * w}\n"
        )
        sys.stdout.flush()

        progress()
        cached_pairs = set(completed_pairs)

        def displaced_structures():
            for kp in range(num_prim):
                ref_idx = ref_sc_indices[kp]
                for alpha in range(3):
                    if (kp, alpha) not in selected_pairs:
                        continue
                    if (kp, alpha) in cached_pairs:
                        continue
                    for sign in (1.0, -1.0):
                        displaced = sc_struct.copy()
                        coordinates = base_cart.copy()
                        direction = (
                            symmetry_plan.directions[kp, alpha]
                            if symmetry_plan is not None
                            else np.eye(3)[alpha]
                        )
                        coordinates[ref_idx] += sign * h * direction
                        displaced.cartesian_coords = coordinates
                        yield displaced

        from contextlib import nullcontext

        if ad:
            pending = sorted(selected_pairs - completed_pairs)
            if symmetry_plan is not None:
                seeds = (
                    (ref_sc_indices[k], symmetry_plan.directions[k, slot])
                    for k, slot in pending
                )
                rows = _site_products(self.potential, sc_struct, seeds)
            else:
                indices = [3 * ref_sc_indices[k] + axis for k, axis in pending]
                rows = hessian_rows(
                    self.potential, sc_struct, indices,
                    batch_size=resources["inference_batch"],
                )
            context = nullcontext()
        else:
            context = force_evaluator(self.potential, resources)
        with context as evaluate:
            if not ad:
                # Keep the original pair IDs across partial restarts. Each
                # signed pair is an indivisible unit even with scalar inference.
                if resources["parallel_backend"] == "mpi":
                    pair_ids = [
                        i for i, pair in enumerate(sorted(selected_pairs))
                        if pair not in cached_pairs
                    ]
                    force_results = evaluate(displaced_structures(), pair_ids=pair_ids)
                else:
                    force_results = evaluate(displaced_structures())
            pair_number = 0
            for kp in range(num_prim):
                ref_idx = ref_sc_indices[kp]
                elem = self.primitive.elements[kp]
                for alpha in range(3):
                    if (kp, alpha) not in selected_pairs:
                        continue
                    pair_key = (kp, alpha)
                    pair_number += 1
                    axis_label = (
                        "d" + str(alpha + 1)
                        if symmetry_plan is not None
                        else dir_names[alpha]
                    )
                    disp_label = amplitude
                    if pair_key in completed_pairs:
                        status = "FROM CKPT"
                    else:
                        if ad:
                            derivative = next(rows).reshape(num_sc, 3)
                        else:
                            f_pos = self._validate_force_array(
                                next(force_results), num_sc, "+h"
                            )
                            f_neg = self._validate_force_array(
                                next(force_results), num_sc, "-h"
                            )

                            derivative = -(f_pos - f_neg) / (2.0 * h)
                            if not np.all(np.isfinite(derivative)):
                                raise FloatingPointError(
                                    "Non-finite IFC2 produced by force differences"
                                )
                        ifc[kp, alpha, :, :] = derivative
                        completed_pairs.add(pair_key)

                        payload = {
                            "canvas_version": "0.1.0",
                            "checkpoint_algorithm_version": _CHECKPOINT_VERSION,
                            "task_type": "phonon",
                            "status": (
                                "completed"
                                if len(completed_pairs) == total_disp_pairs
                                else "running"
                            ),
                            "completed_step": len(completed_pairs),
                            "total_steps": total_disp_pairs,
                            "fingerprint": fingerprint,
                            "fingerprint_details": fingerprint_details,
                            # Preserve previously serialized metadata for consumers
                            # that inspect the checkpoint outside DisplacementRunner.
                            "primitive": sanitize_for_json(self.primitive),
                            "supercell_matrix": m_mat.tolist(),
                            "engine_state": {
                                "completed_displacements": [
                                    list(p) for p in sorted(completed_pairs)
                                ],
                                "ifc": ifc.tolist(),
                            },
                        }
                        atomic_dump_json(payload, self.checkpoint_file)
                        progress()
                        status = "COMPLETED"
                    sys.stdout.write(
                        f"{pair_number:6d} | {kp + 1:6d} | {elem:^6} | {axis_label:^6} | "
                        f"{disp_label:^18} | {status:^14}\n"
                    )
                    sys.stdout.flush()

        sys.stdout.write(f"{'=' * w}\n\n")
        sys.stdout.flush()
        return build_result()
