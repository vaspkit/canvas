"""CANVAS harmonic vibrational density-of-states integration.

This module preserves the original public API of ``PhononDosIntegrator``.

Conventions
-----------
* All frequencies are *cyclic* frequencies in THz, not angular frequencies.
* DOS and atom-projected DOS are states / THz / primitive cell.
* The default grid is Gamma-origin; qpoint_shift optionally offsets its nodes.
* Frequencies below -0.05 THz are treated as significant imaginary modes.
* The positive-frequency DOS of an unstable crystal is not normalized to 3N:
  the missing weight corresponds to imaginary-frequency branches.

Important limitation
--------------------
The Bloechl implementation is delegated to ``canvas.phonon.tetrahedron``.
This module checks its numerical output and conservation, but cannot certify
that its curvature correction or vertex-resolved weights are mathematically
identical to established implementations. Benchmark it independently.
"""

from __future__ import annotations

import math
import sys
import warnings
from typing import Optional, Tuple

import numpy as np

from canvas.constants import HBAR_PLANCK_EV_PER_THZ
from canvas.core.execution import ordered_q_map
from canvas.phonon.nac import SheetNAC
from canvas.phonon.solver import StrictPhononSolver
from canvas.phonon.tetrahedron import mesh_dos


def _project_degenerate_vertices(frequencies, weights, imaginary_tol):
    """Use the trace per mode at each degenerate tetrahedron vertex.

    At a crossing, a basis rotation can move all atomic character from one
    band to another. Only Tr(P_atom P_block) is invariant. Assign its mean
    to the tied bands before interpolating to neighboring vertices. Weights
    have shape (nq, modes, atoms). Signed frequencies (THz) are read-only.
    """
    if weights.shape[-1] == 1:
        return
    # Treat only roundoff-scale relative splittings as ties. Compare with
    # the first mode, so chains of small gaps cannot bridge a real splitting.
    for start in range(0, len(frequencies), 1024):
        f = frequencies[start:start + 1024]
        gaps = np.abs(np.diff(f, axis=1))
        close = gaps <= 1e-12 * np.abs(f[:, :-1])
        unstable = f < -imaginary_tol
        close &= unstable[:, 1:] == unstable[:, :-1]
        for q in np.flatnonzero(close.any(axis=1)):
            end = 0
            for first in np.flatnonzero(close[q]):
                if first < end:
                    continue
                anchor = f[q, first]
                end = first + 2
                while (
                    end < f.shape[1]
                    and unstable[q, end] == unstable[q, first]
                    and abs(f[q, end] - anchor) <= 1e-12 * abs(anchor)
                ):
                    end += 1
                block = weights[start + q, first:end]
                block[:] = block.mean(axis=0)


class PhononDosIntegrator:
    """Compute vibrational DOS, atomic PDOS, and harmonic zero-point energy.

    The constructor and the two original public methods retain their signatures.
    No renormalization of tetrahedron DOS is performed to conceal integration
    or topology errors. Stable systems must pass the physical mode-count audit.
    """

    _METHODS = frozenset(("tetrahedron", "blochl", "ltm", "gaussian", "lorentzian"))
    _IMAGINARY_TOL_THZ = 0.05

    def __init__(
        self,
        solver: StrictPhononSolver,
        mesh: Tuple[int, int, int] = (20, 20, 20),
        smearing: float = 0.035,
        smearing_method: str = "tetrahedron",
    ) -> None:
        """Initialize sampling and broadening controls without changing the API.

        Parameters
        ----------
        solver : StrictPhononSolver
            Initialized phonon solver with a valid primitive cell.
        mesh : tuple of int
            Three positive reciprocal sampling counts. The integration code
            uses q_i = j_i / mesh_i for j_i in [0, mesh_i - 1].
        smearing : float
            Positive Gaussian standard deviation or Lorentzian FWHM in THz.
        smearing_method : str
            'tetrahedron' / 'blochl', 'ltm', 'gaussian', or 'lorentzian'.
        """
        self.solver = solver
        raw_mesh = np.asarray(mesh)
        if raw_mesh.shape != (3,) or not np.all(np.isfinite(raw_mesh)):
            raise ValueError("mesh must contain three finite positive integers")
        if np.any(raw_mesh < 1) or not np.all(raw_mesh == np.floor(raw_mesh)):
            raise ValueError("mesh must contain three positive integers")
        pbc = getattr(solver.fc.primitive, "pbc", (True, True, True))
        self.mesh = tuple(int(n) if active else 1 for n, active in zip(raw_mesh, pbc))
        self.smearing = float(smearing)
        if not np.isfinite(self.smearing) or self.smearing <= 0.0:
            raise ValueError("smearing must be a positive finite frequency width (THz)")
        self.smearing_method = str(smearing_method).strip().lower()
        if self.smearing_method not in self._METHODS:
            raise ValueError(
                f"Unsupported smearing_method={smearing_method!r}; "
                f"expected one of {sorted(self._METHODS)}"
            )
        self.num_prim = int(self.solver.num_prim)
        if self.num_prim < 1:
            raise ValueError("The primitive cell must contain at least one atom")
        self.total_modes = 3 * self.num_prim

    def verify_dos_normalization(
        self,
        dos_w: np.ndarray,
        total_dos: np.ndarray,
        tol: float = 0.005,
        is_stable: bool = True,
    ) -> float:
        """Check the 3N sum rule on the represented non-negative spectrum.

        For dynamically unstable crystals, this function *only reports* the
        physical positive-frequency spectral weight. It must not force an
        unstable crystal to obey the stable-crystal 3N normalization.

        Integration uses trapezoidal quadrature with the actual grid spacing,
        rather than assuming perfectly uniform frequency samples.
        """
        return self._mode_count(dos_w, total_dos, self.total_modes, tol, is_stable)

    @staticmethod
    def _mode_count(dos_w, total_dos, total_modes, tol, is_stable):
        """Evaluate the physical DOS integral for live and archived spectra."""
        w = np.asarray(dos_w, dtype=np.float64)
        d = np.asarray(total_dos, dtype=np.float64)
        if w.ndim != 1 or d.shape != w.shape or w.size < 2:
            raise ValueError("DOS frequency and weight arrays must be equal-length 1D arrays")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(d))):
            raise ValueError("DOS frequency and weight arrays contain NaN or Inf")
        if np.any(np.diff(w) <= 0):
            raise ValueError("DOS frequency grid must be strictly increasing")
        if not (np.isfinite(tol) and tol > 0):
            raise ValueError("tol must be finite and strictly positive")
        if np.any(d < -1e-8):
            raise ValueError("DOS contains appreciably negative spectral weight")
        mask = w >= 0.0
        integrated = float(np.trapz(d[mask], w[mask])) if np.count_nonzero(mask) > 1 else 0.0
        error = abs(integrated - total_modes) / total_modes
        if is_stable and error >= tol:
            raise AssertionError(
                f"[PhononDosIntegrator] DOS normalization failed: "
                f"{integrated:.6g} versus {total_modes} modes "
                f"(relative error {error:.3%}, allowed {tol:.3%}). "
                "Check tetrahedron integration, flat-mode handling, "
                "spectral-grid spacing, and the frequency range."
            )
        if not is_stable:
            warnings.warn(
                f"[PhononDosIntegrator] Dynamically unstable: integrated "
                f"positive-frequency DOS = {integrated:.6g}/{total_modes} modes. "
                "This is not a stable-system mode-count test.",
                RuntimeWarning,
                stacklevel=2,
            )
        return integrated

    @staticmethod
    def _positive_kernel(
        grid: np.ndarray, frequencies: np.ndarray, width: float, method: str
    ) -> np.ndarray:
        """Return finite-grid normalized line shapes for nonnegative modes.

        Analytic Gaussian/Lorentzian profiles are sampled on the output grid.
        Each profile is normalized *numerically on that grid* so a zero or
        near-zero acoustic mode does not lose half its weight at w=0. This is
        an explicitly finite-window representation, not a physical change of
        the oscillator spectral weight. An impossible-to-resolve delta-like
        profile is deposited to adjacent grid nodes instead.

        Returns an array of shape (n_frequencies, n_omega) in 1/THz.
        """
        dw = grid[1] - grid[0]
        x = grid[None, :] - frequencies[:, None]
        if method == "gaussian":
            profile = np.exp(-0.5 * (x / width) ** 2)
        else:
            hwhm = 0.5 * width
            profile = hwhm / (math.pi * (x * x + hwhm * hwhm))
        area = np.trapz(profile, grid, axis=1)
        good = area > 1e-250
        profile[good] /= area[good, None]
        if np.any(~good):
            profile[~good] = 0.0
            for index, f in zip(np.flatnonzero(~good), frequencies[~good]):
                j = int(np.clip(np.searchsorted(grid, f), 1, grid.size - 1))
                a = float(np.clip((f - grid[j - 1]) / dw, 0.0, 1.0))
                # The trapezoid measure at the first/last node is dw/2.
                w0 = 0.5 if j - 1 == 0 else 1.0
                w1 = 0.5 if j == grid.size - 1 else 1.0
                profile[index, j - 1] = (1.0 - a) / (dw * w0)
                profile[index, j] = a / (dw * w1)
        return profile

    def _sample_full_mesh(self, q_points):
        """Use the legacy complete-mesh path, including custom solver support."""
        if (
            type(self.solver) is StrictPhononSolver
            and self.solver._supports_batch_sampling()
            and self.solver._matrix_batch_size() > 1
        ):
            return self._sample_batched_mesh(q_points)
        total_q = len(q_points)
        dim = self.total_modes
        all_freqs = np.empty((total_q, dim), dtype=float)
        weights = np.empty((total_q, dim, self.num_prim), dtype=float)
        frequency_solver = getattr(self.solver, "_solve_frequencies", None)
        # One atom carries unit modal weight exactly; no eigenvectors are
        # needed even though the public return value still includes its PDOS.
        # Keep compatibility with solvers implementing only the public API.
        frequencies_only = self.num_prim == 1 and callable(frequency_solver)
        solve = frequency_solver if frequencies_only else self.solver.solve_eigenvalues
        solutions = ordered_q_map(
            solve, q_points, getattr(self.solver, "_execution_params", None)
        )
        for iq, result in enumerate(solutions):
            if frequencies_only:
                frequencies = result
            else:
                frequencies, eigenvectors = result
            frequencies = np.asarray(frequencies, dtype=float)
            if frequencies.shape != (dim,):
                raise ValueError(f"Unexpected eigenproblem dimensions at q index {iq}")
            if not np.all(np.isfinite(frequencies)):
                raise ValueError(f"Non-finite phonon eigensolution at q index {iq}")
            all_freqs[iq] = frequencies
            if frequencies_only:
                weights[iq] = 1.0
                continue
            eigenvectors = np.asarray(eigenvectors)
            if eigenvectors.shape != (dim, dim):
                raise ValueError(f"Unexpected eigenproblem dimensions at q index {iq}")
            if not np.all(np.isfinite(eigenvectors)):
                raise ValueError(f"Non-finite phonon eigensolution at q index {iq}")
            # Eigenvectors are mass-weighted normal-mode vectors. Atomic modal
            # participation is the Cartesian squared amplitude summed by atom.
            w = np.abs(eigenvectors.reshape(self.num_prim, 3, dim)) ** 2
            atomic = np.transpose(w.sum(axis=1), (1, 0))
            sums = atomic.sum(axis=1)
            if np.any(sums <= 0):
                raise ValueError(f"Zero eigenvector norm at q index {iq}")
            if np.max(np.abs(sums - 1.0)) > 1e-5:
                raise ValueError(f"Unnormalized eigenvectors at q index {iq}")
            weights[iq] = atomic / sums[:, None]

        return all_freqs, weights

    def _sample_batched_mesh(self, q_points):
        """Retain the complete mesh and all atomic projections in bounded blocks."""
        dim = self.total_modes
        all_freqs = np.empty((len(q_points), dim), dtype=float)
        weights = np.empty((len(q_points), dim, self.num_prim), dtype=float)
        vectors_needed = self.num_prim > 1
        for start, frequencies, vectors in self.solver._iter_eigensolutions(
            q_points, vectors_needed, self._IMAGINARY_TOL_THZ
        ):
            count = len(frequencies)
            if frequencies.shape != (count, dim) or not np.all(
                np.isfinite(frequencies)
            ):
                raise ValueError("Non-finite or malformed mesh frequencies")
            all_freqs[start:start + count] = frequencies
            if not vectors_needed:
                weights[start:start + count] = 1.0
                continue
            if vectors.shape != (count, dim, dim) or not np.all(np.isfinite(vectors)):
                raise ValueError("Non-finite or malformed mesh eigenvectors")
            atomic = abs(vectors.reshape(count, self.num_prim, 3, dim))**2
            atomic = atomic.sum(axis=2).transpose(0, 2, 1)
            sums = atomic.sum(axis=2)
            if np.any(sums <= 0) or np.max(abs(sums - 1)) > 1e-5:
                raise ValueError("Unnormalized mesh eigenvectors")
            weights[start:start + count] = atomic / sums[:, :, None]
        return all_freqs, weights

    def integrate(
        self, num_omega: int = 600
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[float], bool]:
        """Integrate frequencies and atom-resolved spectral weights over the BZ.

        Returns
        -------
        (omega_grid, total_dos, pdos, zpe_ev, is_stable)
            Same five-element tuple and array orientation as the legacy API.
            Tetrahedron spectra use conservative bins around num_omega nodes.
            The physical mode-count audit remains active.
            zpe_ev is None if significant imaginary frequencies are found.
        """
        if (
            isinstance(num_omega, (bool, np.bool_))
            or int(num_omega) != num_omega
            or num_omega < 3
        ):
            raise ValueError("num_omega must be an integer >= 3")
        num_omega = int(num_omega)
        n1, n2, n3 = self.mesh
        total_q = n1 * n2 * n3
        dim = self.total_modes
        primitive = self.solver.fc.primitive
        b_recip = np.asarray(primitive.reciprocal_lattice, dtype=float)
        if isinstance(getattr(self.solver, "nac", None), SheetNAC):
            b_recip = SheetNAC.reciprocal(primitive)
        if b_recip.shape != (3, 3) or not np.all(np.isfinite(b_recip)):
            raise ValueError("Primitive reciprocal lattice must be a finite 3x3 matrix")

        # Gamma-origin uniform reciprocal mesh; flattening order matches the
        # tetrahedron topology's (i,j,k) lexicographic vertex indexing.
        shift = np.asarray(getattr(self, "qpoint_shift", (0, 0, 0)), dtype=float)
        if (
            shift.shape != (3,)
            or not np.all(np.isfinite(shift))
            or np.any((shift < 0) | (shift >= 1))
        ):
            raise ValueError("qpoint_shift must contain three finite values in [0, 1).")
        periodic = np.asarray(getattr(primitive, "pbc", (True, True, True)), dtype=bool)
        if np.any(shift[~periodic] != 0):
            raise ValueError("Nonperiodic mesh directions cannot be shifted.")
        fractions = np.stack(
            np.meshgrid(
                (np.arange(n1) + shift[0]) / n1,
                (np.arange(n2) + shift[1]) / n2,
                (np.arange(n3) + shift[2]) / n3,
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        q_points = fractions @ b_recip

        self._mesh_plan = None
        self.mesh_info = dict(
            full_points=total_q,
            candidate_points=total_q,
            eigensolutions=total_q,
            reused=0,
            fallback_points=0,
            time_reversal=False,
        )
        if (
            getattr(self, "mesh_symmetry", False)
            and getattr(self, "_mesh_projection_supported", True)
            and type(self.solver) is StrictPhononSolver
        ):
            from canvas.phonon.mesh import MeshSymmetry

            self._mesh_plan = MeshSymmetry(
                primitive,
                self.mesh,
                shift,
                fractions,
                float(getattr(self, "symmetry_prec", 1e-5)),
            )
            all_freqs, weights, self.mesh_info = self._mesh_plan.sample(
                self.solver, fractions, q_points, self._IMAGINARY_TOL_THZ
            )
        else:
            all_freqs, weights = self._sample_full_mesh(q_points)

        significant_imag = all_freqs < -self._IMAGINARY_TOL_THZ
        is_stable = not bool(np.any(significant_imag))
        if is_stable:
            # Sub-threshold negative frequencies are numerical acoustic noise,
            # not physically negative contributions to the zero-point energy.
            positive_freqs = np.maximum(all_freqs, 0.0)
            zpe_ev = float(0.5 * HBAR_PLANCK_EV_PER_THZ * positive_freqs.sum() / total_q)
        else:
            nbad = int(significant_imag.sum())
            sys.stdout.write(
                f">>> [WARNING] {nbad}/{total_q * dim} phonon modes are "
                f"significantly imaginary on the reciprocal mesh; ZPE undefined.\n"
            )
            zpe_ev = None
            positive_freqs = all_freqs.copy()  # Keep signs for tetrahedral crossing interpolation.
            positive_freqs[(positive_freqs < 0) & (~significant_imag)] = 0.0

        max_positive = float(max(np.max(all_freqs), 0.0))
        upper = max(1.0, 1.08 * max_positive)
        if self.smearing_method in ("gaussian", "lorentzian"):
            # Ensure the finite spectrum includes the tails of the chosen kernel.
            upper = max(upper, max_positive + 12.0 * self.smearing)
        omega_grid = np.linspace(0.0, upper, num_omega, dtype=float)
        if self.smearing_method in ("tetrahedron", "blochl", "ltm"):
            name = "blochl" if self.smearing_method == "blochl" else "ltm"
            _project_degenerate_vertices(all_freqs, weights, self._IMAGINARY_TOL_THZ)
            total_dos, pdos = mesh_dos(
                b_recip, self.mesh, periodic, positive_freqs, omega_grid, name, weights
            )
            mismatch = np.abs(pdos.sum(axis=1) - total_dos)
            if np.max(mismatch) > 1e-7 * max(float(np.max(total_dos)), 1e-12):
                raise FloatingPointError(
                    "Tetrahedron total DOS and sum of atomic PDOS disagree"
                )
        else:
            # Imaginary modes are excluded, rather than incorrectly converted
            # into positive-frequency spectral delta functions.
            valid = all_freqs >= -self._IMAGINARY_TOL_THZ
            f = np.maximum(all_freqs[valid], 0.0)
            a = weights[valid]
            total_dos = np.zeros(num_omega, dtype=float)
            pdos = np.zeros((num_omega, self.num_prim), dtype=float)
            # Chunk the kernel to avoid allocating nq*nmodes*num_omega at once.
            for left in range(0, f.size, 256):
                right = min(left + 256, f.size)
                lines = self._positive_kernel(
                    omega_grid, f[left:right], self.smearing, self.smearing_method
                )
                total_dos += lines.sum(axis=0) / total_q
                pdos += (lines.T @ a[left:right]) / total_q

        total_dos = np.asarray(total_dos, dtype=float)
        pdos = np.asarray(pdos, dtype=float)
        if total_dos.shape != (num_omega,) or pdos.shape != (num_omega, self.num_prim):
            raise RuntimeError("Unexpected DOS/PDOS array shapes from integration engine")
        if not (np.all(np.isfinite(total_dos)) and np.all(np.isfinite(pdos))):
            raise FloatingPointError("Integration produced NaN/Inf DOS values")
        if np.min(total_dos) < -1e-8:
            raise FloatingPointError("Integration produced significant negative total DOS")
        total_dos = np.maximum(total_dos, 0.0)
        if self.smearing_method == "blochl":
            # The Blöchl correction applies to integrated vertex-projected
            # observables. Its spectral derivative may exhibit small signed
            # lobes even when every input atomic projection is nonnegative.
            # Clipping these lobes would invalidate the exact projector-sum
            # cancellation and turn the correction into an uncontrolled fit.
            # Keep the signed corrected values and clearly warn the user.
            min_pdos = float(np.min(pdos))
            if min_pdos < -1e-8:
                scale = max(float(np.max(total_dos)), 1e-12)
                warnings.warn(
                    f"Blöchl projected DOS has negative spectral contributions "
                    f"(minimum={min_pdos:.3e} THz^-1; "
                    f"relative={abs(min_pdos)/scale:.3e}). "
                    "This is possible for differentiated occupation-weight "
                    "corrections, especially on coarse frequency/q meshes. "
                    "Do not interpret signed PDOS as a probability density; "
                    "increase the frequency/q mesh or select 'tetrahedron' "
                    "for nonnegative linear-tetrahedron projections.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            if np.min(pdos) < -1e-8:
                raise FloatingPointError("Integration produced significant negative projected DOS")
            pdos = np.maximum(pdos, 0.0)

        integrated = self.verify_dos_normalization(
            omega_grid, total_dos, tol=0.005, is_stable=is_stable
        )
        sys.stdout.write(
            f">>> [PhononDosIntegrator] {self.smearing_method.upper()} "
            f"physical DOS integral: {integrated:.6f}/{self.total_modes} modes\n"
        )
        return omega_grid, total_dos, pdos, zpe_ev, is_stable


__all__ = ["PhononDosIntegrator"]
