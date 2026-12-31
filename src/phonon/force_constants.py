"""CANVAS harmonic second-order interatomic force constants (IFC2).

The public dataclass fields and methods match the original CANVAS API.
The optional ``apply_asr(mode='simple')`` operation now enforces both:

* Pair permutation: Phi(0 a, R b) = Phi(0 b, -R a)^T.
* Translational acoustic sum rule: sum_(R,b) Phi(0 a, R b) = 0.

Both identities are expressed in the original compact representation
``ifc[a, alpha, k_sc, beta]``; no full supercell IFC is constructed.
All array units remain eV / Angstrom**2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

from canvas.core.structure import Structure


@dataclass
class StrictForceConstants:
    """Compact IFC2 data and its periodic supercell-to-primitive mapping.

    Public fields (unchanged):
        primitive: Primitive reference Structure.
        supercell: Displacement supercell Structure.
        supercell_matrix: Integer (3, 3) or diagonal repetitions.
        prim_indices: Basis index for every supercell atom, shape (N_sc,).
        r_lattice_shifts: Bravais translation of each supercell atom, in Angstrom.
        ifc: Real-space IFC2, shape (N_prim, 3, N_sc, 3).
    """

    primitive: Structure
    supercell: Structure
    supercell_matrix: np.ndarray
    prim_indices: np.ndarray
    r_lattice_shifts: np.ndarray
    ifc: np.ndarray

    def _validate_and_opposite_map(self) -> np.ndarray:
        """Find the exchanged atom's index in the periodically repeated supercell.

        For a block (0,a) -> (R,b), the reversed block has reference atom
        b in its home cell and target atom a at translation -R. Since -R may
        lie outside the chosen supercell representative domain, it must be
        reduced modulo the *supercell lattice*, never by naive array reversal.

        Returns:
            Array opposite[a, k_sc] holding the supercell index of (-R,a).

        Raises:
            ValueError: On malformed tensor, mapping, or ambiguous positions.
        """
        n_prim = int(self.primitive.num_atoms)
        n_sc = int(self.supercell.num_atoms)
        if np.shape(self.ifc) != (n_prim, 3, n_sc, 3):
            raise ValueError(
                f"IFC2 shape {np.shape(self.ifc)} != {(n_prim, 3, n_sc, 3)}"
            )
        if not np.all(np.isfinite(self.ifc)):
            raise ValueError("IFC2 contains NaN or infinity")

        prim_idx = np.asarray(self.prim_indices, dtype=int)
        shifts = np.asarray(self.r_lattice_shifts, dtype=float)
        lattice = np.asarray(self.supercell.lattice, dtype=float)
        if prim_idx.shape != (n_sc,) or shifts.shape != (n_sc, 3):
            raise ValueError("Incorrect prim_indices or r_lattice_shifts shape")
        if not np.all(np.isfinite(shifts)) or not np.all(np.isfinite(lattice)):
            raise ValueError("Non-finite supercell geometry")
        if np.any((prim_idx < 0) | (prim_idx >= n_prim)):
            raise ValueError("Primitive atom index is outside the primitive cell")
        if abs(np.linalg.det(lattice)) < 1e-12:
            raise ValueError("Singular supercell lattice")

        # Coordinates of lattice translations in the *supercell* basis.
        # R and R + n*A_supercell are the same discrete periodic image.
        shifts_frac = shifts @ np.linalg.inv(lattice)
        shifts_frac = np.mod(shifts_frac, 1.0)
        tolerance = 1e-6
        opposite = np.empty((n_prim, n_sc), dtype=int)

        for a in range(n_prim):
            candidates = np.where(prim_idx == a)[0]
            for k_sc in range(n_sc):
                # Desired image: (-R_k, atom a).
                desired = np.mod(-shifts_frac[k_sc], 1.0)
                residual = shifts_frac[candidates] - desired
                residual -= np.rint(residual)
                matching = candidates[np.max(np.abs(residual), axis=1) < tolerance]
                if len(matching) != 1:
                    raise ValueError(
                        "Periodic IFC2 mapping must be unique: "
                        f"reference atom={a}, supercell atom={k_sc}, "
                        f"matches={matching.tolist()}"
                    )
                opposite[a, k_sc] = int(matching[0])

        # Each primitive species/basis index must possess exactly one home image.
        for a in range(n_prim):
            home = np.where(prim_idx == a)[0]
            residual = shifts_frac[home].copy()
            residual -= np.rint(residual)
            if np.count_nonzero(np.max(np.abs(residual), axis=1) < tolerance) != 1:
                raise ValueError(f"Cannot uniquely locate home-cell atom {a}")

        # The periodic exchange must be an involution, P(P(Phi)) = Phi.
        for a in range(n_prim):
            for k in range(n_sc):
                b = prim_idx[k]
                opposite_k = opposite[a, k]
                if prim_idx[opposite_k] != a or opposite[b, opposite_k] != k:
                    raise ValueError("Non-involutive periodic pair exchange mapping")
        return opposite

    def _project_pair_symmetry(self, opposite: np.ndarray) -> None:
        """Orthogonally average every block with its translated transposed partner."""
        idx = np.asarray(self.prim_indices, dtype=int)
        n_prim, n_sc = opposite.shape
        # Read from a snapshot: the projector must not depend on traversal order.
        old = np.asarray(self.ifc, dtype=float).copy()
        new = np.empty_like(old)
        for a in range(n_prim):
            for k in range(n_sc):
                b = int(idx[k])
                rev = int(opposite[a, k])
                new[a, :, k, :] = 0.5 * (
                    old[a, :, k, :] + old[b, :, rev, :].T
                )
        self.ifc[...] = new

    def _project_translational_asr(self) -> None:
        """Orthogonally remove row sum drift, without privileging an onsite block.

        Row ASR constraints act on the third tensor index k_sc, for fixed
        reference atom a and Cartesian indices alpha, beta. Equal-subtraction
        is the minimum Frobenius-norm correction for this constraint alone.
        It may disturb pair symmetry, hence the alternating projectors.
        """
        row_means = np.mean(self.ifc, axis=2, keepdims=True)
        self.ifc[...] -= row_means

    def _project_reciprocal_asr(self, opposite: np.ndarray) -> None:
        """Project the unweighted Gamma IFC block and invert its zero Fourier mode.

        Uniform Cartesian translations are removed from both atom indices.
        The Gamma correction is shared equally across each basis atom's
        supercell images. Non-Gamma commensurate Fourier blocks of the
        pair-symmetric IFC are unchanged.
        """
        sites = np.asarray(self.prim_indices, dtype=int)
        n_prim, n_sc = opposite.shape
        repeats = n_sc // n_prim
        if not np.all(np.bincount(sites, minlength=n_prim) == repeats):
            raise ValueError("Reciprocal ASR requires equal supercell multiplicities.")

        self._project_pair_symmetry(opposite)
        gamma = np.stack(
            [self.ifc[:, :, sites == site, :].sum(axis=2) for site in range(n_prim)],
            axis=2,
        )
        correction = (gamma.mean(axis=0, keepdims=True)
                      + gamma.mean(axis=2, keepdims=True)
                      - gamma.mean(axis=(0, 2), keepdims=True))
        projected = self.ifc - correction[:, :, sites, :] / repeats
        scale = max(1.0, float(np.max(np.abs(self.ifc))))
        residual = float(np.max(np.abs(projected.sum(axis=2))))
        if not np.isfinite(residual) or residual > 1e-11 * scale:
            raise RuntimeError(f"Reciprocal IFC2 ASR failed (residual={residual:.3e}).")
        self.ifc[...] = projected

    def _project_stress_free(self) -> None:
        """Project compact IFC2 onto the stress-free harmonic constraints."""
        from itertools import combinations, product

        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import lsmr

        from canvas.phonon.solver import StrictPhononSolver

        opposite = self._validate_and_opposite_map()
        primitive_indices = np.asarray(self.prim_indices, dtype=int)
        columns = np.arange(self.ifc.size).reshape(self.ifc.shape)
        exchanged = np.empty_like(columns)
        first_moment = np.empty((*opposite.shape, 3))
        second_moment = np.empty((*opposite.shape, 3, 3))
        positions = self.primitive.cartesian_coords
        images = StrictPhononSolver(self, quiet=True).ws_shifts
        for a, k in np.ndindex(opposite.shape):
            b = primitive_indices[k]
            exchanged[a, :, k, :] = columns[b, :, opposite[a, k], :].T
            vectors = images[a][k] + positions[b] - positions[a]
            first_moment[a, k] = vectors.mean(axis=0)
            second_moment[a, k] = vectors.T @ vectors / len(vectors)

        rows, indices, coefficients = [], [], []

        def add_constraint(*terms):
            row = len(rows)
            index = np.concatenate([index.ravel() for index, _ in terms])
            values = np.concatenate([values.ravel() for _, values in terms])
            rows.append(np.full(index.size, row))
            indices.append(index)
            coefficients.append(values)

        unit = np.ones(opposite.shape[1])
        for a, alpha in product(range(opposite.shape[0]), range(3)):
            for beta in range(3):
                add_constraint((columns[a, alpha, :, beta], unit))
            # Born–Huang: exchange the displacement and position indices.
            for beta, gamma in combinations(range(3), 2):
                add_constraint(
                    (columns[a, alpha, :, beta], first_moment[a, :, gamma]),
                    (columns[a, alpha, :, gamma], -first_moment[a, :, beta]),
                )
        # Huang: interchange the two index pairs of the second moment.
        for (alpha, beta), (gamma, delta) in combinations(product(range(3), repeat=2), 2):
            add_constraint(
                (columns[:, alpha, :, beta], second_moment[:, :, gamma, delta]),
                (columns[:, gamma, :, delta], -second_moment[:, :, alpha, beta]),
            )

        constraints = coo_matrix(
            (np.concatenate(coefficients), (np.concatenate(rows), np.concatenate(indices))),
            shape=(len(rows), self.ifc.size),
        ).tocsr()
        partner = exchanged.ravel()
        original = self.ifc.ravel()
        symmetric = 0.5 * (original + original[partner])
        # Restrict corrections to the pair-symmetric subspace. Solving the
        # consistent underdetermined system from zero gives the minimum-norm change.
        projected = 0.5 * (constraints + constraints[:, partner])
        scale = np.sqrt(np.asarray(projected.power(2).sum(axis=1)).ravel())
        active = scale > 1e-12
        projected = projected[active].multiply(1.0 / scale[active, None]).tocsr()
        correction = lsmr(
            projected, -(projected @ symmetric), atol=1e-14, btol=1e-14,
            conlim=0.0, maxiter=10 * projected.shape[0],
        )[0]
        fitted = symmetric + 0.5 * (correction + correction[partner])
        residual = float(np.max(np.abs(projected @ fitted)))
        if not np.isfinite(residual) or residual > 1e-11 * max(1.0, np.max(np.abs(original))):
            raise RuntimeError(f"Stress-free IFC2 projection did not converge (residual={residual:.3e}).")
        self.ifc[...] = fitted.reshape(self.ifc.shape)

    def apply_asr(self, mode: str = "simple") -> None:
        """Enforce translational ASR and exact periodic IFC2 pair permutation.

        Args:
            mode: ``'simple'`` (legacy default) or ``'iterative'`` apply
                alternating orthogonal projections onto the pair-symmetric
                and ASR subspaces. "reciprocal" projects the Gamma block after
                pair symmetrization. "stress_free" also imposes Born–Huang
                rotational invariance and Huang zero-stress equilibrium.
                Use it for a stress-free reference. ``'none'``/``'off'``/``'false'`` leaves IFC2
                untouched. Unsupported options raise ValueError.

        Notes:
            This operation mutates ``self.ifc`` in place, as in the original API.
            A compact periodic force-constant array has no independent "first
            atom" translational sum: the pair-exchange operation handles the
            corresponding constraints under lattice translations.

            Numerical convergence is determined by *both* ASR and pair-
            symmetry residuals. A failed convergence raises RuntimeError;
            silently outputting an inconsistent matrix is unsafe.
        """
        self._asr_applied = False
        normalized = str(mode).strip().lower()
        if normalized in ("none", "off", "false"):
            return
        if normalized == "stress_free":
            self._project_stress_free()
            self._asr_applied = True
            return
        if normalized not in ("simple", "iterative", "reciprocal"):
            raise ValueError(f"Unsupported IFC2 ASR mode: {mode!r}")

        opposite = self._validate_and_opposite_map()
        if normalized == "reciprocal":
            self._project_reciprocal_asr(opposite)
            self._asr_applied = True
            return
        idx = np.asarray(self.prim_indices, dtype=int)
        original = np.asarray(self.ifc, dtype=float).copy()
        scale = max(float(np.max(np.abs(original))), 1.0)
        atol = 1e-11 * scale
        n_prim, n_sc = opposite.shape

        for _ in range(2000):
            self._project_pair_symmetry(opposite)
            self._project_translational_asr()

            asr_err = float(np.max(np.abs(np.sum(self.ifc, axis=2))))
            pair_err = 0.0
            for a in range(n_prim):
                for k in range(n_sc):
                    err = np.max(np.abs(
                        self.ifc[a, :, k, :] -
                        self.ifc[idx[k], :, opposite[a, k], :].T
                    ))
                    pair_err = max(pair_err, float(err))
            if max(asr_err, pair_err) <= atol:
                # End in the pair-symmetric subspace and validate the ASR again.
                self._project_pair_symmetry(opposite)
                rows = self.ifc.sum(axis=2)
                final_asr = float(np.max(np.abs(rows)))
                if final_asr > 2 * atol:
                    continue

                # Finish the geometric tail of the same alternating projections.
                # For pair-symmetric A, the limit is (I - T) A (I - T), with
                # T the uniform site average in the expanded supercell. Each
                # compact R[a] = sum_s Phi[a,s] is a 3x3 block in eV/Angstrom^2.
                # Residuals allowed by atol can exceed Gamma assembly roundoff.
                floor = 4 * np.finfo(float).eps * np.max(np.abs(self.ifc))
                if final_asr > floor:
                    mean = rows.mean(axis=0)
                    mean = 0.5 * (mean + mean.T)
                    columns = rows[idx].transpose(2, 0, 1)
                    for a in range(n_prim):
                        delta = rows[a, :, None, :] + columns - mean[:, None, :]
                        self.ifc[a] -= delta / n_sc
                    if np.max(np.abs(self.ifc.sum(axis=2))) > 2 * atol:
                        continue
                self._asr_applied = True
                return

        raise RuntimeError(
            "IFC2 symmetry/ASR alternating projection did not converge "
            f"in 2000 steps (ASR={asr_err:.3e}, pair={pair_err:.3e})"
        )

    def save_phonopy_format(self, filename: Union[str, Path] = "force_constants.txt") -> None:
        """Write the legacy CANVAS compact text layout.

        Preserves the existing ordering, index convention, and method return
        value. Entries are in eV / Angstrom**2.
        """
        out_path = Path(filename).expanduser().resolve()
        num_prim = self.primitive.num_atoms
        num_sc = self.supercell.num_atoms
        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"{num_sc:8d} {num_prim:8d}\n")
            for i_sc in range(num_sc):
                for kp in range(num_prim):
                    f_out.write(f"{i_sc + 1:5d} {kp + 1:5d}\n")
                    block = self.ifc[kp, :, i_sc, :]
                    for alpha in range(3):
                        f_out.write(
                            f"  {block[alpha, 0]:22.15e} "
                            f"{block[alpha, 1]:22.15e} "
                            f"{block[alpha, 2]:22.15e}\n"
                        )
        print(f">>> [StrictForceConstants] Phonopy-compatible IFC saved to: '{out_path}'")

    def save_phonopy(self, filename: Union[str, Path], *, compact: bool = True) -> None:
        """Write official Phonopy FC2 text or HDF5 in eV/Angstrom²."""
        from canvas.phonon.interchange import write_force_constants

        write_force_constants(filename, self, compact=compact)

    def save_npz(self, filename: Union[str, Path] = "phonon_fc.npz") -> None:
        """Save raw IFC2 and mappings using the original compressed NPZ keys."""
        out_path = Path(filename).expanduser().resolve()
        from canvas.phonon.interchange import _npz_geometry

        np.savez_compressed(
            out_path,
            ifc=self.ifc,
            **_npz_geometry(self.primitive, self.supercell, 2),
            supercell_matrix=self.supercell_matrix,
            prim_indices=self.prim_indices,
            r_lattice_shifts=self.r_lattice_shifts,
            primitive_lattice=self.primitive.lattice,
            supercell_lattice=self.supercell.lattice,
        )
        print(f">>> [StrictForceConstants] Raw IFC array serialized to: '{out_path}'")

    def to_dict(self) -> Dict[str, Any]:
        """Return the original serializable public dictionary representation."""
        return {
            "supercell_matrix": self.supercell_matrix.tolist(),
            "prim_indices": self.prim_indices.tolist(),
            "r_lattice_shifts": self.r_lattice_shifts.tolist(),
            "ifc": self.ifc.tolist(),
        }


__all__ = ["StrictForceConstants"]
