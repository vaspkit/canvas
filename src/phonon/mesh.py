"""Spatial mesh orbits with IFC covariance certification and safe PDOS fallback."""

from functools import partial

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ
from canvas.core.execution import ordered_q_map
from canvas.phonon.displacement_symmetry import symmetry_operations


def _reference_solution(solver, point):
    """Return the reference matrix for covariance checks and its spectrum."""
    matrix = solver.dynamical_matrix(point)
    values, vectors = solver._diagonalize_at_q(point, matrix, solver.num_prim > 1)
    return matrix, values, vectors


class MeshSymmetry:
    """Map a shifted regular mesh without assuming time-reversal symmetry."""

    def __init__(self, primitive, mesh, shift, fractions, symprec):
        self.operations = []
        self.mapping = np.full(len(fractions), -1, dtype=int)
        self.operation_indices = np.full(len(fractions), -1, dtype=int)
        maps = []
        mesh = np.asarray(mesh, dtype=int)
        shift = np.asarray(shift, dtype=float)
        for permutation, cart, rotation, translations in symmetry_operations(
            primitive, symprec, unique_rotations=True
        ):
            if not np.allclose(
                primitive.masses, primitive.masses[permutation], atol=0, rtol=0
            ):
                continue
            if np.linalg.norm(cart.T @ cart - np.eye(3)) > 256 * np.finfo(float).eps:
                continue
            transformed = fractions @ np.linalg.inv(rotation)
            indices = transformed * mesh - shift
            integers = np.rint(indices)
            if np.max(abs(indices - integers)) > 1e-8:
                continue
            indices = np.mod(integers.astype(int), mesh)
            target = np.ravel_multi_index(tuple(indices.T), tuple(mesh))
            if len(np.unique(target)) != len(fractions):
                continue
            self.operations.append((permutation, cart, translations))
            maps.append(target)
        for source in range(len(fractions)):
            if self.mapping[source] >= 0:
                continue
            self.mapping[source] = source
            for index, mapping in enumerate(maps):
                target = int(mapping[source])
                if self.mapping[target] < 0:
                    self.mapping[target] = source
                    self.operation_indices[target] = index
        self.representatives, self.weights = np.unique(self.mapping, return_counts=True)
        self.orbits = {int(rep): [] for rep in self.representatives}
        for target, rep in enumerate(self.mapping):
            self.orbits[int(rep)].append(target)
        if self.weights.sum() != len(fractions):
            raise RuntimeError("Incomplete reciprocal mesh orbit mapping.")
        self._permutations = np.asarray([operation[0] for operation in self.operations])
        self._rotations = np.asarray([operation[1] for operation in self.operations])
        self._translations = np.asarray([operation[2] for operation in self.operations])

    def _reuse_mask(self, reference, scale, targets, fractions, matrices):
        """Vectorize the original per-target covariance check, at its old tolerance."""
        indices = self.operation_indices[targets]
        permutations = self._permutations[indices]
        rotations = self._rotations[indices]
        atoms = permutations.shape[1]
        if atoms == 1:
            predicted = rotations @ reference @ rotations.transpose(0, 2, 1)
        else:
            translations = self._translations[indices]
            phases = np.exp(
                -2j * np.pi * np.einsum("bai,bi->ba", translations, fractions)
            )
            blocks = reference.reshape(atoms, 3, atoms, 3).transpose(0, 2, 1, 3)
            rotations = rotations[:, None, None]
            rotated = rotations @ blocks[None] @ rotations.swapaxes(-1, -2)
            rotated *= phases[:, :, None, None, None]
            rotated *= phases.conj()[:, None, :, None, None]
            predicted_blocks = np.empty_like(rotated)
            predicted_blocks[
                np.arange(len(targets))[:, None, None],
                permutations[:, :, None], permutations[:, None, :],
            ] = rotated
            predicted = predicted_blocks.transpose(0, 1, 3, 2, 4).reshape(
                matrices.shape
            )
        tolerance = (
            256 * np.finfo(float).eps
            * np.maximum(scale, np.linalg.norm(matrices, axis=(1, 2)))
        )
        return (
            np.linalg.norm(matrices - predicted, axis=(1, 2)) <= tolerance,
            permutations,
        )

    def sample(self, solver, fractions, q_points, imaginary_tol=0.05):
        """Expand scalar frequencies and atomic weights onto the FULL mesh.

        Every reused point is certified against its actual dynamical matrix.
        Multi-atom near-degenerate spectra use direct solutions, preserving the
        original eigensolver's atomic projections at tetrahedron vertices.
        """
        fractions = np.asarray(fractions, dtype=float)
        q_points = np.asarray(q_points, dtype=float)
        count = len(q_points)
        atoms = solver.num_prim
        dim = solver.dim
        frequencies = np.empty((count, dim))
        weights = np.empty((count, dim, atoms))
        info = dict(
            full_points=count,
            candidate_points=len(self.representatives),
            eigensolutions=0,
            reused=0,
            fallback_points=0,
            time_reversal=False,
        )

        def store(index, values, vectors):
            values = np.asarray(values, dtype=float)
            if values.shape != (dim,) or not np.all(np.isfinite(values)):
                raise ValueError("Non-finite or malformed mesh frequencies")
            frequencies[index] = values
            if atoms == 1:
                weights[index] = 1.0
            else:
                vectors = np.asarray(vectors)
                if vectors.shape != (dim, dim) or not np.all(np.isfinite(vectors)):
                    raise ValueError("Non-finite or malformed mesh eigenvectors")
                atomic = abs(vectors.reshape(atoms, 3, dim)) ** 2
                atomic = atomic.sum(axis=1).T
                norms = atomic.sum(axis=1)
                if np.any(norms <= 0) or np.max(abs(norms - 1)) > 1e-5:
                    raise ValueError("Unnormalized mesh eigenvectors")
                weights[index] = atomic / norms[:, None]

        solutions = ordered_q_map(
            partial(_reference_solution, solver),
            (q_points[source] for source in self.representatives),
            getattr(solver, "_execution_params", None),
        )
        for index, (reference, values, vectors) in enumerate(solutions):
            source = int(self.representatives[index])
            store(source, values, vectors)
            info["eigensolutions"] += 1
            eigenvalues = np.sign(values) * (values / EV_AMU_ANG2_TO_THZ) ** 2
            scale = max(float(np.linalg.norm(reference)), 1e-30)
            ambiguous = atoms > 1 and np.any(np.diff(eigenvalues) < 1e-5 * scale)
            # Do not transfer almost-zero or threshold-adjacent modes where a
            # tiny perturbation could change the stability classification.
            ambiguous = ambiguous or np.any(abs(values) < imaginary_tol)
            ambiguous = ambiguous or np.any(
                abs(abs(values) - imaginary_tol) < 0.1 * imaginary_tol
            )
            targets = np.asarray(
                [target for target in self.orbits[source] if target != source],
                dtype=int,
            )
            batched = not ambiguous and getattr(
                solver, "_supports_batch_sampling", lambda: False
            )() and solver._matrix_batch_size() > 1
            batches = (
                solver._iter_dynamical_matrices(q_points[targets])
                if batched else (
                    (i, solver.dynamical_matrix(q_points[t])[None])
                    for i, t in enumerate(targets)
                )
            )
            for start, matrices in batches:
                chunk = targets[start:start + len(matrices)]
                reuse = np.zeros(len(chunk), dtype=bool)
                if not ambiguous:
                    reuse, permutations = self._reuse_mask(
                        reference, scale, chunk, fractions[chunk], matrices
                    )
                for local, target in enumerate(chunk):
                    if reuse[local]:
                        frequencies[target] = values
                        weights[target][:, permutations[local]] = weights[source]
                        info["reused"] += 1
                    else:
                        matrix = matrices[local]
                        values_target, vectors_target = solver._diagonalize_at_q(
                            q_points[target], matrix, atoms > 1
                        )
                        if batched and solver._serial_gauge_mask(
                            values_target[None], matrix[None], atoms > 1,
                            imaginary_tol,
                        )[0]:
                            values_target, vectors_target = solver._diagonalize_at_q(
                                q_points[target], solver.dynamical_matrix(q_points[target]), atoms > 1
                            )
                        store(target, values_target, vectors_target)
                        info["eigensolutions"] += 1
                        info["fallback_points"] += 1
        if not (np.all(np.isfinite(frequencies)) and np.all(np.isfinite(weights))):
            raise ValueError("Non-finite reduced-mesh eigensolution.")
        return frequencies, weights, info
