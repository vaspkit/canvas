"""Certified spatial mesh orbits for supercell DOS and species projections."""

import numpy as np

from canvas.phonon.dos import PhononDosIntegrator
from canvas.phonon.mesh import MeshSymmetry


def _sample_mesh(mapper, solver, mesh, shift, fractions, channels, symprec,
                 restricted):
    """Return full vertex arrays and the subset of matrix-certified reuses."""
    count = len(fractions)
    reciprocal = mapper.supercell.reciprocal_lattice
    cartesian = fractions @ reciprocal
    modes = solver.dim_sc
    frequencies = np.empty((count, modes))
    projections = np.empty((count, modes, len(channels)))
    mapping = np.arange(count)
    operation_indices = np.full(count, -1, dtype=int)
    reason = ""
    plan = None
    if restricted:
        reason = "Explicit atom selections use independent full-mesh solutions."
    elif getattr(mapper, "_nac", None) is not None:
        reason = "Non-analytic corrections use independent full-mesh solutions."
    else:
        plan = MeshSymmetry(mapper.supercell, mesh, shift, fractions, symprec)

    def store(index, result):
        values, vectors = result
        frequencies[index] = values
        probabilities = np.abs(vectors) ** 2
        for channel, indices in enumerate(channels):
            projections[index, :, channel] = probabilities[indices].sum(axis=0)

    def cell_gauge_matrix(index):
        q = cartesian[index]
        gauge = np.repeat(np.exp(1j * (mapper.lattice_shifts_cart @ q)), 3)
        return gauge[:, None] * solver.build_matrix(q) * gauge.conj()[None, :]

    if plan is None:
        for index, result in enumerate(solver._ordered_solutions(cartesian)):
            store(index, result)
    else:
        channel_atoms = [np.unique(indices // 3) for indices in channels]
        invariant = [
            all(np.array_equal(np.sort(permutation[atoms]), atoms)
                for atoms in channel_atoms)
            for permutation, _, _ in plan.operations
        ]
        solutions = solver._ordered_solutions(
            cartesian[index] for index in plan.representatives
        )
        for sequence, result in enumerate(solutions):
            representative = int(plan.representatives[sequence])
            orbit = plan.orbits[representative]
            store(representative, result)
            values = frequencies[representative]
            # A degenerate eigenbasis is arbitrary for individual species
            # projections. A single all-site channel has no such ambiguity.
            degenerate = len(channels) > 1 and np.any(np.diff(values) < 1e-6)
            imaginary_tol = PhononDosIntegrator._IMAGINARY_TOL_THZ
            borderline = np.any(np.abs(values) < 1.1 * imaginary_tol)
            targets = [
                target for target in orbit
                if target != representative and not degenerate and not borderline
                and invariant[plan.operation_indices[target]]
            ]
            if targets:
                reference = cell_gauge_matrix(representative)
                scale = max(float(np.linalg.norm(reference)), 1e-30)
            accepted = set()
            for target in targets:
                matrix = cell_gauge_matrix(target)
                compatible, _ = plan._reuse_mask(
                    reference, scale, [target], fractions[[target]], matrix[None],
                )
                if compatible[0]:
                    accepted.add(target)
                    mapping[target] = representative
                    operation_indices[target] = plan.operation_indices[target]
                    frequencies[target] = values
                    projections[target] = projections[representative]
            for target in orbit:
                if target != representative and target not in accepted:
                    store(target, solver.solve(cartesian[target]))
        if not np.any(operation_indices >= 0):
            reason = "No spatial reuse passed the matrix and projection checks."

    representatives, weights = np.unique(mapping, return_counts=True)
    info = dict(mapping=mapping, representatives=representatives, weights=weights,
                operation_indices=operation_indices, fallback_reason=reason)
    if plan is not None and plan.operations:
        info["permutations"], info["cartesian_rotations"], info["cell_shifts"] = (
            map(np.asarray, zip(*plan.operations))
        )
    return frequencies, projections, info
