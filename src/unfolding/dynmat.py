"""Periodic phonon matrices and a common internal gauge for unfolding.

Three input contracts are supported:
* Host compact IFCs: exact pristine reconstruction, or mass-only substitution
  using the same host force constants and the actual site masses.
* Intact periodic defect IFCs plus mapper.reference_primitive: the IFC primitive
  is the actual defect motif, and IFC supercell is its displacement sampling cell.
* Legacy square defect Hessians: Gamma only. A Gamma Hessian cannot uniquely
  determine image-resolved intercell couplings at arbitrary K.

All returned eigenvectors use e_internal(i)=exp(-i K.R_i)*e_cell(i).
This agrees with the pristine Bloch basis exp(i G.R_i) and the projector.
"""
from __future__ import annotations

import copy
import warnings
from typing import Tuple
import numpy as np

from canvas.core.execution import ordered_map
from canvas.phonon.gamma import signed_frequencies, translation_eigensystem
from canvas.phonon.solver import StrictPhononSolver
from canvas.unfolding.mapper import UnfoldingMapper


class SupercellDynamicalMatrixSolver:
    """Construct matrices without inventing missing periodic force constants."""

    def __init__(self, mapper: UnfoldingMapper, herm_tol: float = 1e-4,
                 enforce_asr: bool = True, *, asr_mode: str = "simple") -> None:
        self.mapper = mapper
        self.fc = mapper.fc
        self.herm_tol = float(herm_tol)
        if not np.isfinite(self.herm_tol) or self.herm_tol <= 0:
            raise ValueError("herm_tol must be positive and finite")
        asr_mode = str(asr_mode).strip().lower()
        self.enforce_asr = bool(enforce_asr) and asr_mode != "none"
        if not self.enforce_asr:
            asr_mode = "none"
        if asr_mode not in ("none", "simple", "reciprocal", "stress_free"):
            raise ValueError(f"Unsupported unfolding ASR mode: {asr_mode!r}")
        self.num_sc = mapper.num_sc
        self.dim_sc = 3 * self.num_sc
        self.num_prim = mapper.num_prim
        self.dim_prim = 3 * self.num_prim
        self.comm_points = np.asarray(mapper.commensurate_points)
        self.num_comm = len(self.comm_points)
        self._resolve_primitive_mapping()
        masses = getattr(mapper, "_atomic_masses", None)
        nac = getattr(mapper, "_nac", None)
        if masses is not None:
            masses = np.asarray(masses, dtype=float)
            if (masses.shape != (self.fc.primitive.num_atoms,)
                    or np.any(masses <= 0) or not np.all(np.isfinite(masses))):
                raise ValueError("atomic_masses must contain one positive mass per IFC primitive atom")
        self.masses = np.asarray(mapper.supercell.masses, dtype=float)
        if np.any(self.masses <= 0) or not np.all(np.isfinite(self.masses)):
            raise ValueError("Actual site masses must be positive and finite")
        self.mass_weight = 1 / np.sqrt(np.outer(self.masses, self.masses))
        self.prim_solver = None
        self.periodic_solver = None
        self.gamma_only = False
        self.mass_disorder = False
        self._prefer_dense_host_solve = False
        raw = np.asarray(self.fc.ifc)
        if not np.all(np.isfinite(raw)):
            raise ValueError("IFCs contain NaN or infinity")

        if mapper.periodic_fc:
            # Preserve primitive, supercell, translations, indices and expansion
            # matrix of the ORIGINAL compact IFC container as a single contract.
            fc = copy.copy(self.fc)
            fc.ifc = np.array(raw, copy=True)
            self.gamma_only = (fc.supercell.num_atoms == fc.primitive.num_atoms)
            if self.gamma_only and asr_mode == "stress_free":
                raise ValueError("stress_free requires periodic image-resolved IFC2, not a Gamma-only Hessian.")
            fc.apply_asr(asr_mode)
            self.periodic_solver = StrictPhononSolver(fc, hermitian_tol=self.herm_tol,
                                                     fatal_tol=self.herm_tol, masses=masses, nac=nac)
            self.use_direct_sc_ifc = True
        elif raw.shape == (self.num_sc, 3, self.num_sc, 3) and (
                self.num_sc != self.num_prim or mapper.is_defective):
            if masses is not None:
                raise ValueError("atomic_masses requires a compact IFC with known primitive sites")
            if nac is not None:
                raise ValueError("Non-analytic corrections require periodic IFC data, not a legacy Gamma Hessian.")
            self.gamma_only = True
            self.use_direct_sc_ifc = True
            if asr_mode == "stress_free":
                raise ValueError("stress_free requires periodic image-resolved IFC2, not a Gamma-only Hessian.")
            self._build_defective_supercell_ifc_tensor()
        else:
            if (mapper.vacancy_sites or mapper.interstitial_indices or mapper.relaxed_indices):
                raise ValueError(
                    "Host compact IFCs cannot describe missing, interstitial or relaxed atoms. "
                    "Compute IFCs with the actual defect motif as fc.primitive, retain its "
                    "sampling supercell and translations, and pass reference_primitive=host "
                    "to PhononUnfoldingEngine.")
            if raw.shape != (self.num_prim, 3, self.num_sc, 3):
                raise ValueError("IFC shape does not match host compact or native defect input")
            fc = copy.copy(self.fc)
            fc.ifc = np.array(raw, copy=True)
            fc.apply_asr(asr_mode)
            self.prim_solver = StrictPhononSolver(fc, hermitian_tol=self.herm_tol,
                                                 fatal_tol=self.herm_tol, masses=masses, nac=nac)
            self._build_bloch_projector()
            reference_masses = np.asarray(mapper.primitive.masses if masses is None else masses)
            reference_masses = reference_masses[self.prim_map]
            if masses is not None:
                host_species = np.asarray(mapper.primitive.elements)[self.prim_map]
                self.masses = np.where(host_species == np.asarray(mapper.supercell.elements),
                                       reference_masses, self.masses)
            self.mass_scale = np.repeat(np.sqrt(reference_masses / self.masses), 3)
            self.mass_disorder = not np.allclose(self.mass_scale, 1, atol=1e-12, rtol=0)
            self.use_direct_sc_ifc = self.mass_disorder
            if mapper.substitution_indices:
                warnings.warn(
                    "Substitution with host compact IFCs uses actual masses but unchanged host "
                    "force constants (mass-only model). For chemical force-constant disorder, "
                    "supply periodic defect IFCs and reference_primitive.", RuntimeWarning,
                    stacklevel=2)

    def _resolve_primitive_mapping(self) -> None:
        self.prim_map = np.asarray(self.mapper.sc_to_prim_map, dtype=int)

    def _build_bloch_projector(self) -> None:
        """Unitary host Fourier basis; lattice representatives match the mapper."""
        shifts = self.mapper.lattice_shifts_cart @ np.linalg.inv(
            self.mapper.primitive.lattice
        )
        self.bloch_basis = np.exp(2j * np.pi * (shifts @ self.comm_points.T)) / np.sqrt(
            self.num_comm
        )
        self.u_mat = np.zeros((self.dim_sc, self.dim_sc), dtype=complex)
        axes = np.arange(3)
        rows = 3 * np.arange(self.num_sc)[:, None, None] + axes
        columns = (
            np.arange(self.num_comm)[None, :, None] * self.dim_prim
            + 3 * self.prim_map[:, None, None]
            + axes
        )
        self.u_mat[rows, columns] = self.bloch_basis[:, :, None]
        self._basis_atoms = [
            np.flatnonzero(self.prim_map == basis) for basis in range(self.num_prim)
        ]
        # Cartesian/basis sectors have disjoint support. Their smaller Gram
        # matrices certify the same unitarity without a full cubic product.
        for atoms in self._basis_atoms:
            coefficients = self.bloch_basis[atoms]
            if len(atoms) != self.num_comm or not np.allclose(
                coefficients.conj().T @ coefficients,
                np.eye(self.num_comm),
                atol=1e-9,
            ):
                raise ValueError("Host topology does not produce a unitary Bloch basis")
        self._native_u_mat = self.u_mat
        self._native_bloch_basis = self.bloch_basis

    def _check_hermiticity(self, matrix: np.ndarray) -> None:
        residual = np.linalg.norm(matrix - matrix.conj().T) / max(np.linalg.norm(matrix), 1e-12)
        if residual > self.herm_tol:
            raise ValueError(f"Raw dynamical matrix Hermiticity residual {residual:.3e} "
                             f"exceeds {self.herm_tol:.1e}")

    def _build_defective_supercell_ifc_tensor(self) -> None:
        """Legacy Gamma Hessian, with symmetric translation-nullspace ASR."""
        hessian = np.asarray(self.fc.ifc).reshape(self.dim_sc, self.dim_sc)
        self._check_hermiticity(hessian)
        hessian = .5 * (hessian + hessian.T)
        if self.enforce_asr:
            translation_projector = np.eye(self.dim_sc) - np.kron(
                np.ones((self.num_sc, self.num_sc)) / self.num_sc, np.eye(3))
            hessian = translation_projector @ hessian @ translation_projector
        self.ifc_tensor = hessian.reshape(self.num_sc, 3, self.num_sc, 3).transpose(0, 2, 1, 3)

    def _uses_native_bloch_transform(self) -> bool:
        """Keep custom solver/basis hooks on the original dense transform."""
        return (
            # Small dense BLAS products are faster than basis-pair setup.
            self.num_prim * self.num_comm**3 >= 16384
            and type(self) is SupercellDynamicalMatrixSolver
            and self.u_mat is getattr(self, "_native_u_mat", None)
            and self.bloch_basis is getattr(self, "_native_bloch_basis", None)
            and type(self.prim_solver) is StrictPhononSolver
            and self.prim_solver._supports_batch_sampling()
        )

    def _dense_host_matrix(self, k: np.ndarray) -> np.ndarray:
        """Preserve the original transform for hooks and ambiguous eigenspaces."""
        b_prim = self.mapper.primitive.reciprocal_lattice
        kp = k @ np.linalg.inv(b_prim)
        blocks = np.zeros((self.dim_sc, self.dim_sc), complex)
        for g_index, g in enumerate(self.comm_points):
            start = g_index * self.dim_prim
            blocks[start : start + self.dim_prim, start : start + self.dim_prim] = (
                self.prim_solver.dynamical_matrix((kp + g) @ b_prim)
            )
        matrix = self.u_mat @ blocks @ self.u_mat.conj().T
        return self.mass_scale[:, None] * matrix * self.mass_scale[None, :]

    def _host_matrix(self, k: np.ndarray) -> np.ndarray:
        if not self._uses_native_bloch_transform():
            return self._dense_host_matrix(k)
        b_prim = self.mapper.primitive.reciprocal_lattice
        kp = k @ np.linalg.inv(b_prim)
        sectors = np.empty((self.num_comm, self.dim_prim, self.dim_prim), dtype=complex)
        for index, g in enumerate(self.comm_points):
            sectors[index] = self.prim_solver.dynamical_matrix((kp + g) @ b_prim)
        matrix = np.empty((self.dim_sc, self.dim_sc), dtype=complex)
        axes = np.arange(3)
        for a, left_atoms in enumerate(self._basis_atoms):
            for b, right_atoms in enumerate(self._basis_atoms):
                block = sectors[:, 3 * a : 3 * a + 3, 3 * b : 3 * b + 3]
                right = self.bloch_basis[right_atoms].conj().T
                columns = (3 * right_atoms[:, None] + axes).ravel()
                # Include the contiguous scatter copy in the 8 MiB workspace.
                size = max(
                    1,
                    (8 * 1024**2) // (16 * 9 * (self.num_comm + 2 * len(right_atoms))),
                )
                for start in range(0, len(left_atoms), size):
                    atoms = left_atoms[start : start + size]
                    left = (
                        self.bloch_basis[atoms, None, None, :]
                        * block.transpose(1, 2, 0)[None, :, :, :]
                    )
                    transformed = left.reshape(-1, self.num_comm) @ right
                    values = transformed.reshape(len(atoms), 3, 3, -1)
                    rows = (3 * atoms[:, None] + axes).ravel()
                    matrix[np.ix_(rows, columns)] = values.transpose(
                        0, 1, 3, 2
                    ).reshape(len(rows), -1)
                    del left, transformed, values
        if getattr(self.mass_scale, "dtype", None) == np.dtype(np.float64):
            matrix *= self.mass_scale[:, None]
            matrix *= self.mass_scale[None, :]
            return matrix
        return self.mass_scale[:, None] * matrix * self.mass_scale[None, :]

    def build_matrix(self, k_sc_cart: np.ndarray) -> np.ndarray:
        """Return D in the internal unfolding gauge, checking before cleanup."""
        k = np.asarray(k_sc_cart, dtype=float)
        if k.shape != (3,) or not np.all(np.isfinite(k)):
            raise ValueError("K must be a finite Cartesian 3-vector")
        if self.gamma_only:
            k_fractional = k @ np.linalg.inv(self.mapper.supercell.reciprocal_lattice)
            if not np.allclose(k_fractional, 0, atol=1e-10, rtol=0):
                raise ValueError(
                    "A square defect Hessian contains Gamma-only IFCs; non-Gamma "
                    "dispersion requires periodic image-resolved IFCs. Keep the original "
                    "defect fc.primitive and its larger displacement supercell, and pass "
                    "reference_primitive=host instead of overwriting fc.primitive.")
        if self.periodic_solver is not None:
            matrix = self.periodic_solver.dynamical_matrix(k)
            gauge = np.repeat(np.exp(-1j * (self.mapper.lattice_shifts_cart @ k)), 3)
            matrix = gauge[:, None] * matrix * gauge.conj()[None, :]
        elif self.gamma_only:
            blocks = self.ifc_tensor * self.mass_weight[:, :, None, None]
            matrix = blocks.transpose(0, 2, 1, 3).reshape(self.dim_sc, self.dim_sc)
        else:
            matrix = self._host_matrix(k)
        self._check_hermiticity(matrix)
        return .5 * (matrix + matrix.conj().T)

    @staticmethod
    def _frequencies(eigenvalues: np.ndarray) -> np.ndarray:
        return signed_frequencies(eigenvalues)

    def _ordered_solutions(self, points):
        """Solve independent folded K points before ordered Bloch projection.

        Mass-only disorder can switch the eigenspace gauge after a degeneracy.
        Keep that prefix sequential until the dense route is fixed, so worker
        assignment never determines the gauge of later channel projections.
        """
        iterator = iter(points)
        if self.mass_disorder and not self._prefer_dense_host_solve:
            for point in iterator:
                yield self.solve(point)
                if self._prefer_dense_host_solve:
                    break
        yield from ordered_map(
            self.solve, iterator, getattr(self, "_execution_params", None)
        )

    def solve(self, k_sc_cart: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Preserve pure G sectors for a pristine crystal even when eigenvalues
        # from distinct sectors coincide; generic eigh can rotate those sectors.
        if self.prim_solver is not None and not self.mass_disorder:
            k = np.asarray(k_sc_cart, dtype=float)
            if k.shape != (3,) or not np.all(np.isfinite(k)):
                raise ValueError("K must be a finite Cartesian 3-vector")
            b = self.mapper.primitive.reciprocal_lattice
            kp = k @ np.linalg.inv(b)
            frequencies, vectors = [], []
            for gi, g in enumerate(self.comm_points):
                q = (kp + g) @ b
                matrix = self.prim_solver.dynamical_matrix(q)
                freq, vec = self.prim_solver._diagonalize_at_q(q, matrix)
                frequencies.extend(freq)
                block = self.u_mat[:, gi*self.dim_prim:(gi+1)*self.dim_prim]
                vectors.append(block @ vec)
            freqs = np.asarray(frequencies)
            order = np.argsort(freqs)
            return freqs[order], np.concatenate(vectors, axis=1)[:, order]
        if self.enforce_asr and np.all(np.asarray(k_sc_cart) == 0):
            k = np.asarray(k_sc_cart, dtype=float)
            # Keep the dense Gamma construction used by the mass-disorder path.
            matrix = (self._dense_host_matrix(k) if self._uses_native_bloch_transform()
                      else self.build_matrix(k))
            self._check_hermiticity(matrix)
            matrix = 0.5 * (matrix + matrix.conj().T)
            if self.periodic_solver is not None:
                return self.periodic_solver._diagonalize_at_q(k, matrix)
            raw = np.abs(self.fc.ifc)
            scale = float(raw.sum(axis=(2, 3)).max() / np.min(self.masses))
            result = translation_eigensystem(matrix, self.masses, scale, raw.shape[2])
            if result is not None:
                return result
            warnings.warn("Unfolding Gamma translation residual exceeds assembly roundoff; "
                          "retaining the original signed frequencies.", stacklevel=2)
            values, vectors = np.linalg.eigh(matrix)
            return self._frequencies(values), vectors
        if self.prim_solver is not None and self._uses_native_bloch_transform():
            k = np.asarray(k_sc_cart, dtype=float)
            if k.shape != (3,) or not np.all(np.isfinite(k)):
                raise ValueError("K must be a finite Cartesian 3-vector")
            if self._prefer_dense_host_solve or np.all(k == 0):
                matrix = self._dense_host_matrix(k)
                self._check_hermiticity(matrix)
                val, vec = np.linalg.eigh(0.5 * (matrix + matrix.conj().T))
                return self._frequencies(val), vec
        val, vec = np.linalg.eigh(self.build_matrix(k_sc_cart))
        if self.prim_solver is not None and self._uses_native_bloch_transform():
            # Mode-resolved channel products depend on the chosen basis inside
            # a degenerate subspace. Retain the old eigenspace representative
            # where roundoff could otherwise rotate it appreciably.
            scale = max(1.0, float(np.max(np.abs(val))))
            if np.any(
                np.diff(val)
                <= np.sqrt(np.finfo(float).eps) * self.dim_sc * scale
            ):
                matrix = self._dense_host_matrix(np.asarray(k_sc_cart, dtype=float))
                self._check_hermiticity(matrix)
                val, vec = np.linalg.eigh(0.5 * (matrix + matrix.conj().T))
                # A route preference, never a cached matrix or eigensystem.
                # Avoid repeated double solves on spectrally degenerate hosts.
                self._prefer_dense_host_solve = True
        return self._frequencies(val), vec


__all__ = ["SupercellDynamicalMatrixSolver"]
