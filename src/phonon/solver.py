"""CANVAS harmonic phonon solver (public API compatible revision).

Units and gauge
---------------
* IFC2: eV / Angstrom**2, masses: atomic mass units (amu).
* ``q_cart``: Cartesian wave vector in inverse Angstrom, including the 2*pi
  convention through the reciprocal lattice in ``Structure``.
* The lattice-periodic (cell-periodic) gauge used here is

  D_(a alpha,b beta)(q) = 1/sqrt(m_a*m_b) sum_R Phi_(a alpha,R b beta)
                           exp(i q . R).

  The phase contains the Bravais translation R only. Basis-coordinate phases
  are deliberately excluded; changing gauge requires transforming eigenvectors
  and their q-derivatives consistently throughout CANVAS.

* A finite supercell aliases several infinite-lattice images to one IFC2 block.
  Wigner-Seitz interpolation averages the phases of equally shortest images.
  The image search is bounded rigorously for arbitrary non-singular 3D lattices,
  rather than relying on 27 images which can fail for skewed cells.

Important distinction
---------------------
Wigner-Seitz interpolation does NOT impose point-group symmetry on IFC2, nor
can it repair unconverged force constants. Raw non-Hermitian drift is measured
before any numerical cleanup. Severe inconsistency is reported as an error.
"""
from __future__ import annotations

import math
import warnings
from typing import List, Tuple

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ
from canvas.core import _native
from canvas.core.execution import current_execution, ordered_q_map
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.gamma import signed_frequencies, translation_eigensystem
from canvas.phonon.nac import SheetNAC, WangNAC


class StrictPhononSolver:
    """Fourier interpolation, eigensolutions, and analytical group velocities.

    All pre-existing public method names, signatures, and attributes are kept.
    ``dynamical_matrix`` returns a Hermitian matrix, but only after explicitly
    checking the underlying unmodified Fourier interpolation.
    """

    _global_warned_hermitian: bool = False

    def __init__(
        self,
        fc_data: StrictForceConstants,
        hermitian_tol: float = 5e-3,
        fatal_tol: float = 0.20,
        quiet: bool = False,
        *,
        nac: WangNAC | SheetNAC = None,
        masses=None,
    ) -> None:
        self.fc = fc_data
        self.nac = nac
        self._mass_override = None if masses is None else np.array(masses, dtype=float, copy=True)
        self.herm_tol = float(hermitian_tol)
        # An explicit fatal threshold must never be silently enlarged.
        self.fatal_tol = float(fatal_tol)
        self.quiet = bool(quiet)
        if not np.isfinite(self.herm_tol) or self.herm_tol <= 0:
            raise ValueError("hermitian_tol must be positive and finite")
        if not np.isfinite(self.fatal_tol) or self.fatal_tol <= 0:
            raise ValueError("fatal_tol must be positive and finite")

        self.num_prim = int(self.fc.primitive.num_atoms)
        self.num_sc = int(self.fc.supercell.num_atoms)
        self.dim = 3 * self.num_prim
        self._warned_hermitian = False
        self._warned_gamma = False

        if np.shape(self.fc.ifc) != (self.num_prim, 3, self.num_sc, 3):
            raise ValueError("Invalid compact IFC2 array shape")
        if not np.all(np.isfinite(self.fc.ifc)):
            raise ValueError("IFC2 contains NaN or infinity")
        if np.shape(self.fc.r_lattice_shifts) != (self.num_sc, 3):
            raise ValueError("Invalid lattice-translation array shape")
        if np.shape(self.fc.prim_indices) != (self.num_sc,):
            raise ValueError("Invalid supercell-to-primitive index shape")
        prim_indices = np.asarray(self.fc.prim_indices, dtype=int)
        if np.any((prim_indices < 0) | (prim_indices >= self.num_prim)):
            raise ValueError("Invalid primitive basis index")
        masses = self._masses()
        if masses.shape != (self.num_prim,) or np.any(masses <= 0) or not np.all(np.isfinite(masses)):
            raise ValueError("Atomic masses must be positive and finite")

        if self.nac is not None:
            if self.nac.born.shape != (self.num_prim, 3, 3):
                raise ValueError("Born tensors must match the primitive structure atom count.")
            if isinstance(self.nac, SheetNAC):
                if (sum(self.fc.primitive.pbc) != 2
                        or not np.array_equal(self.fc.primitive.pbc, self.fc.supercell.pbc)):
                    raise ValueError("Sheet NAC requires matching 2D periodic cells.")
            else:
                if not all(self.fc.primitive.pbc) or not all(self.fc.supercell.pbc):
                    raise ValueError("Wang NAC requires a 3D bulk periodic cell.")
                self._nac_reciprocal = self.fc.primitive.reciprocal_lattice
                self._nac_scale = (4 * np.pi * self.nac.factor * self.num_prim
                                   / (self.fc.primitive.volume * self.num_sc))

        self.ws_shifts: List[List[np.ndarray]] = self._precompute_wigner_seitz_shifts()

        # Cache geometry only. IFC values, masses and basis indices remain live,
        # as in the original solver (e.g. an in-place IFC correction is visible).
        vectors = [v for row in self.ws_shifts for v in row]
        self._ws_counts = np.asarray([len(v) for v in vectors], dtype=np.intp)
        self._ws_starts = np.concatenate(([0], np.cumsum(self._ws_counts[:-1])))
        self._ws_vectors = np.concatenate(vectors, axis=0)
        self._pair_sources = np.repeat(np.arange(self.num_prim), self.num_sc)

    def _masses(self):
        if self._mass_override is not None:
            return self._mass_override
        return np.asarray(self.fc.primitive.masses, dtype=float)

    @staticmethod
    def _validate_q(q_cart: np.ndarray) -> np.ndarray:
        """Normalize and validate a Cartesian reciprocal vector (1/Angstrom)."""
        q = np.asarray(q_cart, dtype=float)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("q_cart must be a finite Cartesian 3-vector")
        return q

    def _precompute_wigner_seitz_shifts(self) -> List[List[np.ndarray]]:
        """Find all minimum-length periodic images for each IFC2 pair.

        For relative vector ``delta = r_b + R - r_a``, each periodic image is
        ``delta + n @ A_sc`` with integer n. Starting with n=0 supplies an
        upper bound d0 for the shortest image. Any image shorter than d0 must
        satisfy, for each component of f = delta @ inv(A_sc),

            |f_i + n_i| <= d0 * ||inv(A_sc)[:, i]||.

        This produces a *provably complete* finite integer enumeration box,
        including skew supercells. All images with distances equal to the
        shortest distance to within a geometric tolerance are retained.
        Open boundaries restrict the corresponding component of n to zero.

        ``ws_shifts[a][s]`` contains Bravais translations R (Angstrom), not
        physical pair displacement vectors or supercell fractional positions.
        """
        prim_cart = np.asarray(self.fc.primitive.cartesian_coords, dtype=float)
        sc_lat = np.asarray(self.fc.supercell.lattice, dtype=float)
        shifts = np.asarray(self.fc.r_lattice_shifts, dtype=float)
        pidx = np.asarray(self.fc.prim_indices, dtype=int)
        if sc_lat.shape != (3, 3) or not np.all(np.isfinite(sc_lat)):
            raise ValueError("Invalid supercell lattice")
        if not np.all(np.isfinite(prim_cart)) or not np.all(np.isfinite(shifts)):
            raise ValueError("Non-finite atomic coordinates or lattice translations")
        try:
            inv_lat = np.linalg.inv(sc_lat)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular supercell lattice") from exc

        dual_norm = np.linalg.norm(inv_lat, axis=0)
        periodic = np.asarray(self.fc.supercell.pbc, dtype=bool)
        result: List[List[np.ndarray]] = []
        for a in range(self.num_prim):
            row: List[np.ndarray] = []
            for s in range(self.num_sc):
                b = int(pidx[s])
                base = shifts[s]
                delta = prim_cart[b] - prim_cart[a] + base
                d0 = float(np.linalg.norm(delta))
                frac = delta @ inv_lat
                # Include a small absolute geometric tolerance in the bound.
                radius = (d0 + 1e-7) * dual_norm + 1e-9
                lo = np.ceil(-frac - radius).astype(int)
                hi = np.floor(-frac + radius).astype(int)
                lo = np.minimum(lo, 0)
                hi = np.maximum(hi, 0)
                lo[~periodic] = 0
                hi[~periodic] = 0
                n_total = int(np.prod(hi - lo + 1, dtype=np.int64))
                if n_total > 2_000_000:
                    raise ValueError(
                        "Wigner-Seitz image enumeration is excessive; "
                        "check the supercell geometry and lattice conditioning"
                    )
                integers = np.array(
                    [(i, j, k) for i in range(lo[0], hi[0] + 1)
                     for j in range(lo[1], hi[1] + 1)
                     for k in range(lo[2], hi[2] + 1)],
                    dtype=np.int64,
                )
                r_candidates = base[None, :] + integers @ sc_lat
                distances = np.linalg.norm(
                    prim_cart[b] - prim_cart[a] + r_candidates, axis=1
                )
                minimum = float(np.min(distances))
                tol = max(1e-8, 1e-8 * minimum)
                selected = r_candidates[np.abs(distances - minimum) <= tol]
                if selected.size == 0:
                    raise RuntimeError("No Wigner-Seitz translation was identified")
                row.append(np.asarray(selected, dtype=np.float64))
            result.append(row)
        return result

    def _raw_dynamical_matrix(self, q_cart: np.ndarray) -> np.ndarray:
        """Unmodified Fourier sum, allowing independent Hermiticity checks."""
        q = self._validate_q(q_cart)
        phases = np.exp(1j * (self._ws_vectors @ q))
        means = np.add.reduceat(phases, self._ws_starts) / self._ws_counts
        masses = self._masses()
        pidx = np.asarray(self.fc.prim_indices, dtype=int)
        prefactors = means.reshape(self.num_prim, self.num_sc)
        prefactors /= np.sqrt(masses[:, None] * masses[pidx][None, :])
        contributions = (
            self.fc.ifc.transpose(0, 2, 1, 3) * prefactors[:, :, None, None]
        )
        if self.nac is not None and not isinstance(self.nac, SheetNAC):
            effective = self.nac.effective_charges(q, self._nac_reciprocal)
            if effective is not None:
                charges, screening = effective
                # Distribute the Wang term over the IFC supercell before the
                # Fourier sum: $4\pi e^2 (Z_a^T\hat q)(Z_b^T\hat q)^T /
                # (N V \hat q^T\epsilon_\infty\hat q)$.
                correction = charges[:, None, :, None] * charges[pidx][None, :, None, :]
                contributions += correction * (self._nac_scale / screening
                                               * prefactors[:, :, None, None])
        blocks = np.zeros(
            (self.num_prim, self.num_prim, 3, 3), dtype=np.complex128
        )
        # Repeated target indices must accumulate, in supercell atom order.
        # Advanced-indexed += would silently lose these repeated contributions.
        np.add.at(
            blocks,
            (self._pair_sources, np.tile(pidx, self.num_prim)),
            contributions.reshape(-1, 3, 3),
        )
        raw = blocks.transpose(0, 2, 1, 3).reshape(self.dim, self.dim)
        if isinstance(self.nac, SheetNAC):
            raw += self.nac.correction(self.fc.primitive, q, masses)
        return raw

    def _supports_batch_sampling(self):
        """Keep custom solvers and instance-level solver hooks on the old path."""
        return self.nac is None and type(self) is StrictPhononSolver and not any(
            name in self.__dict__
            for name in (
                "dynamical_matrix", "_raw_dynamical_matrix", "_diagonalize",
                "solve_eigenvalues", "_solve_frequencies",
            )
        )

    def _matrix_batch_size(self):
        """Bound temporary Fourier arrays to about 8 MiB, or one q point."""
        pairs = self.num_prim * self.num_sc
        per_point = 32 * len(self._ws_vectors) + 176 * pairs + 64 * self.dim**2
        size = max(1, min(64, (8 * 1024**2) // per_point))
        # Very small blocks do not amortize broadcast/scatter setup.
        return size if size >= 4 else 1

    def _iter_dynamical_matrices(self, q_points):
        """Yield bounded batches with the same per-matrix Hermiticity checks."""
        points = np.asarray(q_points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("q_points must have shape (N, 3)")
        if not np.all(np.isfinite(points)):
            raise ValueError("q_points must contain finite Cartesian vectors")
        size = 1 if self.nac is not None else self._matrix_batch_size()
        for start in range(0, len(points), size):
            chunk = points[start:start + size]
            count = len(chunk)
            if count == 1:
                yield start, self.dynamical_matrix(chunk[0])[None]
                continue
            phases = np.exp(1j * (self._ws_vectors @ chunk.T))
            means = np.add.reduceat(phases, self._ws_starts, axis=0)
            means /= self._ws_counts[:, None]
            masses = self._masses()
            pidx = np.asarray(self.fc.prim_indices, dtype=int)
            prefactors = means.reshape(self.num_prim, self.num_sc, count)
            prefactors /= np.sqrt(masses[:, None] * masses[pidx][None, :])[
                :, :, None
            ]
            blocks = np.zeros(
                (self.num_prim, self.num_prim, 3, 3, count), dtype=complex
            )
            native = _native.select("dynamical", prefactors.size >= 4096)
            if (native and self.fc.ifc.dtype == np.float64
                    and prefactors.dtype == np.complex128
                    and self.fc.ifc.shape == (self.num_prim, 3, self.num_sc, 3)
                    and pidx.shape == (self.num_sc,) and pidx.dtype == np.int64):
                native(self.num_prim, self.num_sc, count, np.ascontiguousarray(pidx),
                       np.ascontiguousarray(self.fc.ifc),
                       np.ascontiguousarray(prefactors), blocks)
            else:
                contributions = (
                    self.fc.ifc.transpose(0, 2, 1, 3)[..., None]
                    * prefactors[:, :, None, None, :]
                )
                np.add.at(
                    blocks,
                    (self._pair_sources, np.tile(pidx, self.num_prim)),
                    contributions.reshape(-1, 3, 3, count),
                )
            matrices = blocks.transpose(4, 0, 2, 1, 3).reshape(
                count, self.dim, self.dim
            )
            for matrix in matrices:
                self._check_hermiticity(matrix, "D(q)")
            yield start, 0.5 * (matrices + matrices.conj().swapaxes(-1, -2))

    def _iter_eigensolutions(self, q_points, eigenvectors=True, imaginary_tol=0.05):
        """Batch native solves, retaining serial gauges for sensitive spectra."""
        points = np.asarray(q_points, dtype=float)
        params = current_execution(getattr(self, "_execution_params", None))
        size = 1 if self.nac is not None else self._matrix_batch_size()
        if ((params["num_workers"] == 1 and params["parallel_backend"] != "mpi")
                or len(points) <= size):
            yield from self._solve_mesh_chunk(points, eigenvectors, imaginary_tol)
            return
        # Preserve the same Fourier block boundaries as the serial solver.
        # Only wavevector slices and bounded outputs pass through the queue.
        chunks = (
            (start, points[start:start + size], eigenvectors, imaginary_tol)
            for start in range(0, len(points), size)
        )
        yield from ordered_q_map(self._solve_mesh_job, chunks, params)

    def _solve_mesh_job(self, job):
        """One bounded block of Cartesian q points, in inverse angstroms."""
        start, points, vectors, tolerance = job
        (_, frequencies, modes), = self._solve_mesh_chunk(points, vectors, tolerance)
        return start, frequencies, modes

    def _solve_mesh_chunk(self, points, eigenvectors, imaginary_tol):
        """Retain the scalar treatment of Gamma and degenerate or soft modes."""
        for start, matrices in self._iter_dynamical_matrices(points):
            if len(matrices) == 1:
                value, vector = self._diagonalize_at_q(points[start], matrices[0], eigenvectors)
                yield start, value[None], vector[None] if eigenvectors else None
                continue
            frequencies, vectors = self._diagonalize(matrices, eigenvectors)
            # Reassemble sensitive points in the original scalar order. This
            # preserves zero/imaginary classification and degenerate gauges.
            sensitive = self._serial_gauge_mask(
                frequencies, matrices, eigenvectors, imaginary_tol
            )
            sensitive |= np.all(points[start:start + len(matrices)] == 0, axis=1)
            for local in np.flatnonzero(sensitive):
                matrix = self.dynamical_matrix(points[start + local])
                value, vector = self._diagonalize_at_q(points[start + local], matrix, eigenvectors)
                frequencies[local] = value
                if eigenvectors:
                    vectors[local] = vector
            yield start, frequencies, vectors

    def _serial_gauge_mask(
        self, frequencies, matrices, eigenvectors, imaginary_tol=0.05
    ):
        """Identify points needing original zero/threshold and projection gauges."""
        # This guard follows the caller's stability threshold; it never clips
        # frequencies or changes the accepted spectrum or its cutoff.
        guard = max(1e-6, 1.1 * imaginary_tol)
        sensitive = np.any(abs(frequencies) < guard, axis=1)
        if eigenvectors and self.num_prim > 1:
            values = (
                np.sign(frequencies) * (frequencies / EV_AMU_ANG2_TO_THZ)**2
            )
            scales = np.maximum(np.linalg.norm(matrices, axis=(1, 2)), 1e-30)
            sensitive |= np.any(
                np.diff(values, axis=1) < 1e-5 * scales[:, None], axis=1
            )
        return sensitive

    def _check_hermiticity(self, raw: np.ndarray, label: str) -> None:
        """Reject severe non-Hermitian drift before harmless symmetrization.

        The relative error is ||D-D^dagger||_F / max(||D||_F, eps).
        The absolute floor avoids false positives for an exactly zero matrix.
        """
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"[PhononSolver] {label} contains NaN or infinity")
        error = float(np.linalg.norm(raw - raw.conj().T) /
                      max(float(np.linalg.norm(raw)), 1e-12))
        if error > self.fatal_tol:
            raise ValueError(
                f"[PhononSolver] {label} has fatal non-Hermitian drift "
                f"({error:.3e} > {self.fatal_tol:.3e}); check IFC2 pair "
                "symmetry, supercell mapping, and force convergence."
            )
        if error > self.herm_tol and not self._warned_hermitian:
            self._warned_hermitian = True
            if not self.quiet:
                warnings.warn(
                    f"[PhononSolver] {label}: raw non-Hermitian drift "
                    f"{error:.3e}; applying (D+D^dagger)/2. "
                    "Inspect IFC2 exchange symmetry.",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def dynamical_matrix(self, q_cart: np.ndarray) -> np.ndarray:
        """Return the mass-weighted dynamical matrix (eV / amu / Angstrom**2).

        As in the original public API, the output is explicitly Hermitian.
        Unlike the old implementation, fatal violations are *not* hidden.
        """
        raw = self._raw_dynamical_matrix(q_cart)
        self._check_hermiticity(raw, "D(q)")
        return 0.5 * (raw + raw.conj().T)

    def d_dynamical_matrix_dq(self, q_cart: np.ndarray) -> np.ndarray:
        """Return the Cartesian derivative dD/dq, shape (3, dim, dim).

        d/dq_gamma exp(i q.R) = i R_gamma exp(i q.R).
        The q component is in inverse Angstrom; derivatives therefore carry an
        extra Angstrom factor relative to D. The derivative is the exact
        derivative of the Hermitian matrix returned by ``dynamical_matrix``.
        """
        if self.nac is not None:
            raise ValueError("Analytical group velocities with NAC are not supported.")
        q = self._validate_q(q_cart)
        # Enforce the same fatal-drift contract as dynamical_matrix().
        self._check_hermiticity(self._raw_dynamical_matrix(q), "D(q)")
        phases = np.exp(1j * (self._ws_vectors @ q))
        gradient = (
            np.add.reduceat(
                1j * self._ws_vectors * phases[:, None], self._ws_starts, axis=0
            )
            / self._ws_counts[:, None]
        )
        masses = self._masses()
        pidx = np.asarray(self.fc.prim_indices, dtype=int)
        gradient = gradient.reshape(self.num_prim, self.num_sc, 3)
        gradient /= np.sqrt(masses[:, None] * masses[pidx][None, :])[:, :, None]
        result = np.empty((3, self.dim, self.dim), dtype=np.complex128)
        for gamma in range(3):
            blocks = np.zeros((self.num_prim, self.num_prim, 3, 3), dtype=complex)
            contributions = (
                self.fc.ifc.transpose(0, 2, 1, 3) * gradient[:, :, gamma, None, None]
            )
            np.add.at(
                blocks,
                (self._pair_sources, np.tile(pidx, self.num_prim)),
                contributions.reshape(-1, 3, 3),
            )
            matrix = blocks.transpose(0, 2, 1, 3).reshape(self.dim, self.dim)
            result[gamma] = 0.5 * (matrix + matrix.conj().T)
        return result

    def group_velocities(
        self,
        q_cart: np.ndarray,
        frequencies: np.ndarray,
        eigenvectors: np.ndarray,
    ) -> np.ndarray:
        """Compute modal group velocities in m/s.

        For a non-degenerate positive eigenvalue lambda of D(q),

           v_gamma = (e^dagger dD/dq_gamma e) / (2 sqrt(lambda))
                     * (2*pi * EV_AMU_ANG2_TO_THZ * 100.0).

        Imaginary and zero-frequency modes receive zero, consistent with the
        legacy numeric return type. At an exact degeneracy, individual branch
        derivatives are gauge-dependent unless derivatives are diagonalized in
        the degenerate eigenspace. Thus these results must not be interpreted
        as directional acoustic sound velocities at the Gamma point.
        """
        frequencies = np.asarray(frequencies, dtype=float)
        eigenvectors = np.asarray(eigenvectors, dtype=np.complex128)
        if frequencies.shape != (self.dim,) or eigenvectors.shape != (self.dim, self.dim):
            raise ValueError("Invalid frequencies or eigenvector dimensions")
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(eigenvectors)):
            raise ValueError("Non-finite eigenmodes")
        deriv = self.d_dynamical_matrix_dq(q_cart)
        result = np.zeros((self.dim, 3), dtype=float)
        c = float(EV_AMU_ANG2_TO_THZ)
        factor = 2.0 * math.pi * c * 100.0
        for mode in range(self.dim):
            # Signed negative frequency represents imaginary mode: never treat
            # abs(freq) as a real branch frequency.
            nu = frequencies[mode]
            if nu <= 1e-4:
                continue
            e = eigenvectors[:, mode]
            root_lambda = nu / c
            for gamma in range(3):
                slope = float(np.real(np.vdot(e, deriv[gamma] @ e)))
                result[mode, gamma] = slope * factor / (2.0 * root_lambda)
        return result

    @staticmethod
    def _diagonalize(matrix, eigenvectors=True):
        """Share signed-frequency conversion across full and reduced meshes."""
        if eigenvectors:
            eigenvalues, vectors = np.linalg.eigh(matrix)
        else:
            eigenvalues = np.linalg.eigvalsh(matrix)
            vectors = None
        frequencies = signed_frequencies(eigenvalues)
        return np.asarray(frequencies, dtype=np.float64), vectors

    def _diagonalize_at_q(self, q_cart, matrix, eigenvectors=True):
        """Apply the certified translation split only at exact Cartesian Gamma."""
        if getattr(self.fc, "_asr_applied", False) and np.all(np.asarray(q_cart) == 0):
            masses = self._masses()
            targets = masses[np.asarray(self.fc.prim_indices)]
            mass_factor = np.sqrt(masses[:, None] * targets[None, :])
            scaled = np.abs(self.fc.ifc) / mass_factor[:, None, :, None]
            scale = float(scaled.sum(axis=(2, 3)).max())
            result = translation_eigensystem(
                matrix, masses, scale, self.num_sc, eigenvectors,
            )
            if result is not None:
                return result
            if not self._warned_gamma:
                warnings.warn("Gamma translation residual exceeds assembly roundoff; "
                              "retaining the original signed frequencies.", stacklevel=2)
                self._warned_gamma = True
        return self._diagonalize(matrix, eigenvectors)

    def _solve_frequencies(self, q_cart: np.ndarray) -> np.ndarray:
        """Return signed frequencies without allocating normal-mode vectors."""
        return self._diagonalize_at_q(q_cart, self.dynamical_matrix(q_cart), False)[0]

    def solve_eigenvalues(self, q_cart: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return signed ordinary frequencies in THz and eigenvectors as columns.

        A negative returned frequency encodes an imaginary mode: the actual
        harmonic angular frequency is imaginary rather than a negative real
        frequency. Only certified rigid translations at Gamma are exact
        zeros. Other eigenvalues retain their signs.
        """
        return self._diagonalize_at_q(q_cart, self.dynamical_matrix(q_cart))


__all__ = ["StrictPhononSolver"]
