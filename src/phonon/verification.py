"""Independent validation of CANVAS harmonic lattice dynamics.

Public compatibility
--------------------
The class ``PhononVerificationSuite`` and its sole original public entry point
``run_all_tests(solver) -> None`` are unchanged.  All extra functionality is
implemented as private static helper methods.

The audit deliberately inspects *unmodified* IFC2 and Fourier matrices.  Using
``solver.dynamical_matrix()`` alone for the Hermiticity test would be circular:
that method explicitly replaces its Fourier sum by (D + D^dagger)/2.

Units: IFC2 in eV/Angstrom^2; q in inverse Angstrom; eigenfrequencies in THz.
The solver uses the lattice-periodic gauge exp(i q.R), where R is a Bravais
translation (basis-position phases are absent).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from canvas.phonon.nac import SheetNAC
from canvas.phonon.solver import StrictPhononSolver


class PhononVerificationSuite:
    """Check IFC2 sum rules, pair symmetry, D(q), and acoustic zero modes.

    This suite raises ``AssertionError`` on any failed physical invariant,
    matching the original entry point's behavior.  It never alters IFC2,
    eigenvectors, or Wigner-Seitz image tables.
    """

    @staticmethod
    def _assert_finite(name: str, value: np.ndarray) -> None:
        """Fail explicitly on NaNs/Infs, which can evade comparison-based tests."""
        if not np.all(np.isfinite(value)):
            raise AssertionError(f"{name} contains NaN or infinity")

    @staticmethod
    def _raw_matrix(solver: StrictPhononSolver, q: np.ndarray) -> np.ndarray:
        """Reconstruct an untouched Convention-1 Fourier matrix.

        Prefer the optional private helper in a revised solver.  Reconstructing
        the matrix locally also supports the *original* StrictPhononSolver API,
        which did not expose an unmodified dynamical matrix.
        """
        if callable(getattr(solver, "_raw_dynamical_matrix", None)):
            return np.asarray(solver._raw_dynamical_matrix(q), dtype=complex)

        fc = solver.fc
        masses = np.asarray(fc.primitive.masses, dtype=float)
        pidx = np.asarray(fc.prim_indices, dtype=int)
        raw = np.zeros((solver.dim, solver.dim), dtype=np.complex128)
        for a in range(solver.num_prim):
            for s in range(solver.num_sc):
                b = int(pidx[s])
                rs = np.asarray(solver.ws_shifts[a][s], dtype=float)
                factor = np.mean(np.exp(1j * (rs @ q))) / math.sqrt(masses[a] * masses[b])
                raw[3*a:3*a+3, 3*b:3*b+3] += fc.ifc[a, :, s, :] * factor
        return raw

    @staticmethod
    def _pair_symmetry_error(solver: StrictPhononSolver) -> float:
        """Calculate the real-space second-derivative exchange-symmetry residual.

        Translational invariance implies

          Phi[a,alpha; (R,b),beta] = Phi[b,beta; (-R,a),alpha].

        We map -R to an existing *periodic supercell* translation of the same
        primitive species/basis index.  Comparison is therefore done between
        IFC2 blocks already represented in the compact supercell tensor.
        Unlike the Hermiticity test, this also detects errors masked by the
        Wigner-Seitz phase averaging at isolated wave vectors.
        """
        fc = solver.fc
        shifts = np.asarray(fc.r_lattice_shifts, dtype=float)
        pidx = np.asarray(fc.prim_indices, dtype=int)
        sc_lat = np.asarray(fc.supercell.lattice, dtype=float)
        inv_sc = np.linalg.inv(sc_lat)
        nprim, nsc = solver.num_prim, solver.num_sc
        if np.shape(fc.ifc) != (nprim, 3, nsc, 3):
            raise AssertionError("IFC2 has an invalid compact tensor shape")
        if shifts.shape != (nsc, 3) or pidx.shape != (nsc,):
            raise AssertionError("Inconsistent IFC2 supercell mappings")

        # Translation matching in Cartesian space avoids making any assumption
        # about the conventional/non-diagonal supercell replication matrix.
        max_error = 0.0
        for a in range(nprim):
            for s in range(nsc):
                b = int(pidx[s])
                if not (0 <= b < nprim):
                    raise AssertionError("Primitive atom mapping is out of range")
                target = -shifts[s]
                delta_frac = (shifts - target) @ inv_sc
                residual = delta_frac - np.rint(delta_frac)
                candidates = np.where(
                    (pidx == a) & (np.max(np.abs(residual), axis=1) < 1e-6)
                )[0]
                if len(candidates) != 1:
                    raise AssertionError(
                        f"Non-unique reverse IFC2 mapping for primitive {a}, "
                        f"supercell atom {s}: {len(candidates)} matches"
                    )
                other = fc.ifc[b, :, int(candidates[0]), :].T
                error = float(np.max(np.abs(fc.ifc[a, :, s, :] - other)))
                max_error = max(max_error, error)
        return max_error

    @staticmethod
    def _translation_basis(solver: StrictPhononSolver) -> np.ndarray:
        """Return the three mass-weighted normalized rigid translations.

        In a mass-weighted dynamical matrix, the Cartesian acoustic eigenvectors
        are proportional to sqrt(m_a), not identical Cartesian displacements.

          t_gamma[a,alpha] = sqrt(m_a/M_total) delta(alpha,gamma).

        The columns are orthonormal.  A physically correct Gamma matrix has
        D(0)@t_gamma = 0, irrespective of mode ordering or optical instabilities.
        """
        masses = solver._masses()
        if masses.shape != (solver.num_prim,) or np.any(masses <= 0):
            raise AssertionError("Atomic masses must be strictly positive")
        basis = np.zeros((solver.dim, 3), dtype=np.float64)
        weights = np.sqrt(masses / np.sum(masses))
        for a, weight in enumerate(weights):
            basis[3*a:3*a+3, :] = weight * np.eye(3)
        return basis

    @staticmethod
    def run_all_tests(solver: StrictPhononSolver) -> None:
        """Run the legacy suite plus independent IFC2 and raw-matrix checks.

        The original four checks and their return/exception contract remain:
          1. Translational acoustic sum rule.
          2. Hermiticity at an incommensurate q (now the unmodified matrix).
          3. Acoustic Gamma-point behavior (now rigid-translation based).
          4. Reciprocal periodicity in the lattice-periodic Fourier gauge.

        An additional check audits real-space IFC2 pair-exchange symmetry.
        Tests are meaningful even if the phonon spectrum contains genuinely
        unstable optical modes: acoustic identification is not based on assuming
        that the first three *sorted* eigenvalues are the acoustic branches.
        """
        if not isinstance(solver, StrictPhononSolver):
            raise TypeError("run_all_tests requires a StrictPhononSolver")
        fc = solver.fc
        ifc = np.asarray(fc.ifc, dtype=float)
        PhononVerificationSuite._assert_finite("IFC2", ifc)

        print("\n" + "=" * 80)
        print(" CANVAS PHONON INDEPENDENT MATHEMATICAL VERIFICATION SUITE")
        print("=" * 80)

        # 1. ASR: force invariance under a uniform translation.
        # Sum over *all* supercell atoms at fixed primitive site and Cartesian
        # component pair.  The signed maximum residual retains units eV/A^2.
        residual = np.sum(ifc, axis=2)
        asr_err = float(np.max(np.abs(residual)))
        print(f"[TEST 1] IFC2 translational ASR (eV/A^2) : {asr_err:.4e}")
        assert asr_err < 1e-6, "Fatal: IFC2 acoustic sum rule violated"

        # 2. Unmodified D(q) Hermiticity.  This avoids a false PASS caused by
        # checking a matrix that the solver has already made Hermitian.
        reciprocal = np.asarray(fc.primitive.reciprocal_lattice, dtype=float)
        if reciprocal.shape != (3, 3) or not np.all(np.isfinite(reciprocal)):
            raise AssertionError("Invalid reciprocal lattice")
        if isinstance(getattr(solver, "nac", None), SheetNAC):
            # Both the generic probe and its reciprocal translation must
            # lie in the physical plane, regardless of which axis is open.
            reciprocal = SheetNAC.reciprocal(fc.primitive)
            reciprocal[~np.asarray(fc.primitive.pbc, dtype=bool)] = 0.0
        q = np.array([0.173, 0.281, 0.419]) @ reciprocal
        raw = PhononVerificationSuite._raw_matrix(solver, q)
        PhononVerificationSuite._assert_finite("Raw dynamical matrix", raw)
        herm_err = float(np.linalg.norm(raw - raw.conj().T) /
                         max(np.linalg.norm(raw), 1e-12))
        print(f"[TEST 2] Raw D(q) relative Hermiticity   : {herm_err:.4e}")
        assert herm_err < 1e-6, "Fatal: raw Fourier matrix is non-Hermitian"

        # 3. Rigid translation eigenvectors.  Testing three *lowest sorted*
        # phonon frequencies is unreliable in a dynamically unstable crystal.
        # D(0) @ T = 0 directly checks the three physical acoustic directions.
        d_gamma = PhononVerificationSuite._raw_matrix(solver, np.zeros(3))
        PhononVerificationSuite._assert_finite("Gamma dynamical matrix", d_gamma)
        translation = PhononVerificationSuite._translation_basis(solver)
        rigid_residual = float(np.linalg.norm(d_gamma @ translation, axis=0).max())
        reference_scale = max(float(np.linalg.norm(d_gamma)), 1.0)
        rigid_relative = rigid_residual / reference_scale
        projected = translation.T @ d_gamma @ translation
        rigid_eigenvalues = np.linalg.eigvalsh(0.5 * (projected + projected.conj().T))
        print(f"[TEST 3] Gamma rigid-translation residual : {rigid_relative:.4e} (relative)")
        print(f"         Gamma acoustic Rayleigh eigvals  : {np.array2string(rigid_eigenvalues, precision=3)}")
        assert rigid_relative < 1e-6, "Fatal: Gamma rigid translations are not zero modes"

        # 4. Gauge-periodic Fourier matrix.  A pure Bravais lattice phase means
        # exp(i (q+G).R) == exp(i q.R). Check *raw* D before any symmetrization.
        g = np.array([1., -1., 2.]) @ reciprocal
        raw_shifted = PhononVerificationSuite._raw_matrix(solver, q + g)
        PhononVerificationSuite._assert_finite("Shifted raw dynamical matrix", raw_shifted)
        periodicity_err = float(np.max(np.abs(raw - raw_shifted)))
        print(f"[TEST 4] D(q+G)-D(q) maximum absolute    : {periodicity_err:.4e}")
        assert periodicity_err < 1e-8, "Fatal: Fourier matrix is not reciprocal periodic"

        # 5. Pair exchange symmetry on original real-space force constants.
        # This is mathematically independent of checking Hermiticity at q.
        pair_err = PhononVerificationSuite._pair_symmetry_error(solver)
        print(f"[TEST 5] IFC2 exchange residual (eV/A^2): {pair_err:.4e}")
        assert pair_err < 1e-6, "Fatal: IFC2 violates pair-exchange symmetry"

        print("=" * 80)
        print(" ALL PHONON INVARIANT TESTS PASSED.")
        print("=" * 80 + "\n")


__all__ = ["PhononVerificationSuite"]
