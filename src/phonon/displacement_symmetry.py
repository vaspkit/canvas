"""Boundary-preserving symmetry and well-conditioned central displacements."""

from itertools import combinations, product

import numpy as np
import spglib
from scipy.spatial import cKDTree


def symmetry_operations(structure, symprec, references=None, unique_rotations=False):
    """Return permutations, Cartesian/fractional rotations and cell shifts.

    Open coordinates are matched directly, allowing only a common shift of the
    symmetry centre. No atom is independently wrapped across an open boundary.
    An unresolved symmetry search safely retains the identity operation.
    """
    if not np.isfinite(symprec) or symprec <= 0:
        raise ValueError("symprec must be finite and positive")
    lattice = np.asarray(structure.lattice, dtype=float)
    positions = np.asarray(structure.frac_coords, dtype=float)
    periodic = np.asarray(structure.pbc, dtype=bool)
    species = np.asarray(structure.elements)
    numbers = np.unique(species, return_inverse=True)[1] + 1
    symmetry = spglib.get_symmetry(
        (lattice, positions, numbers), symprec=float(symprec)
    )
    identity = (
        np.arange(len(positions)),
        np.eye(3),
        np.eye(3, dtype=int),
        np.zeros_like(positions),
    )
    if symmetry is None:
        return [identity]
    operations = []
    seen_rotations = set()

    def match(mapped, targets):
        delta = mapped[:, None, :] - targets[None, :, :]
        delta[..., periodic] -= np.rint(delta[..., periodic])
        distances = np.linalg.norm(delta @ lattice, axis=-1)
        indices = distances.argmin(axis=1)
        return indices, distances[np.arange(len(mapped)), indices]

    for rotation, translation in zip(symmetry["rotations"], symmetry["translations"]):
        key = tuple(rotation.ravel())
        if unique_rotations and key in seen_rotations:
            continue
        if np.any(rotation[np.ix_(periodic, ~periodic)]) or np.any(
            rotation[np.ix_(~periodic, periodic)]
        ):
            continue
        mapped = positions @ rotation.T + translation
        mapped[:, ~periodic] += np.rint(
            positions[:, ~periodic].mean(axis=0) - mapped[:, ~periodic].mean(axis=0)
        )
        if references is not None:
            _, errors = match(mapped[references], positions[references])
            if not np.any(errors < symprec):
                continue
        permutation, errors = match(mapped, positions)
        if (
            np.any(errors >= symprec)
            or len(np.unique(permutation)) != len(positions)
            or np.any(species != species[permutation])
        ):
            continue
        cart_rotation = lattice.T @ rotation @ np.linalg.inv(lattice.T)
        if not np.allclose(
            cart_rotation.T @ cart_rotation, np.eye(3), atol=1e-8, rtol=0
        ):
            continue
        shifts = mapped - positions[permutation]
        shifts[:, periodic] = np.rint(shifts[:, periodic])
        shifts[:, ~periodic] = 0
        operations.append((permutation, cart_rotation, rotation, shifts))
        seen_rotations.add(key)
    return operations or [identity]


class DisplacementSymmetry:
    """Select central pairs with complete, well-conditioned symmetry orbits."""

    _signed_axes_only = False

    def __init__(self, supercell, reference_indices, symprec):
        self.references = np.asarray(reference_indices, dtype=int)
        self.operations = [
            (p, q)
            for p, q, _, _ in symmetry_operations(supercell, symprec, self.references)
            if not self._signed_axes_only or np.max(abs(q - np.rint(q))) < 1e-12
        ]
        candidates = list(np.eye(3))
        for integer in product((-1, 0, 1), repeat=3):
            nonzero = [x for x in integer if x]
            if len(nonzero) < 2 or nonzero[0] < 0:
                continue
            direction = np.asarray(integer, dtype=float)
            candidates.append(direction / np.linalg.norm(direction))
        self.tasks = []
        self.directions = {}
        covered = set()
        for atom, source in enumerate(self.references):
            if source in covered:
                continue
            rotations = [q for p, q in self.operations if p[source] == source]
            orbits = [np.asarray([q @ d for q in rotations]) for d in candidates]
            chosen = None
            for count in range(1, 4):
                best_condition = np.inf
                for selection in combinations(range(len(candidates)), count):
                    matrix = np.concatenate([orbits[i] for i in selection])
                    singular = np.linalg.svd(matrix, compute_uv=False)
                    if len(singular) != 3 or singular[-1] <= 1e-8 * singular[0]:
                        continue
                    condition = singular[0] / singular[-1]
                    if condition < best_condition and condition <= 10:
                        chosen = selection
                        best_condition = condition
                    if best_condition <= 1 + 1e-10:
                        break
                if chosen is not None:
                    break
            # The three Cartesian axes always span the identity site group.
            if chosen is None:
                chosen = (0, 1, 2)
            for slot, candidate in enumerate(chosen):
                self.tasks.append((atom, slot))
                self.directions[atom, slot] = candidates[candidate].copy()
            covered.update(p[source] for p, _ in self.operations)

        directions = [[] for _ in self.references]
        self._responses = [[] for _ in self.references]
        for atom, slot in self.tasks:
            for target, direction, permutation, rotation in self._images(atom, slot):
                directions[target].append(direction)
                self._responses[target].append((atom, slot, permutation, rotation))
        self.condition_numbers = []
        self._inverses = []
        for matrix in directions:
            singular = np.linalg.svd(matrix, compute_uv=False)
            if len(singular) != 3 or singular[-1] <= 1e-8 * singular[0]:
                raise ValueError("Displacement directions do not span all axes.")
            condition = float(singular[0] / singular[-1])
            if condition > 10 * (1 + 1e-8):
                raise ValueError("Ill-conditioned displacement reconstruction.")
            self.condition_numbers.append(condition)
            self._inverses.append(np.linalg.pinv(matrix, rcond=1e-10))

    def _images(self, atom, slot):
        """Yield target and the transformed displacement/force coordinates."""
        source = self.references[atom]
        for permutation, rotation in self.operations:
            for target in np.flatnonzero(self.references == permutation[source]):
                yield (
                    target,
                    rotation @ self.directions[atom, slot],
                    permutation,
                    rotation,
                )

    def reconstruct(self, raw_ifc):
        """Expand measured directional derivatives using cached pseudoinverses."""
        result = np.empty_like(raw_ifc)
        for target, responses in enumerate(self._responses):
            values = []
            for atom, slot, permutation, rotation in responses:
                transformed = np.empty_like(raw_ifc[atom, slot])
                transformed[permutation] = raw_ifc[atom, slot] @ rotation.T
                values.append(transformed.reshape(-1))
            result[target] = (self._inverses[target] @ values).reshape(
                result[target].shape
            )
        return result


class _HessianSymmetry(DisplacementSymmetry):
    """Restrict AD to Cartesian signed permutations of the actual cell.

    Mixing axes through general rotations can amplify small equivariance
    errors of learned models, even in float64. A subgroup still reconstructs
    every axis because the parent planner checks rank and conditioning.
    """

    _signed_axes_only = True


def _supercell_maps(supercell, homes, tolerance, operations):
    """Yield axis rotations and site maps that preserve the sampling cell.

    Row vectors transform by right multiplication. Only periodic coordinates
    wrap. Each action includes the translation returning the first displaced
    atom to its home image, including for nonsymmorphic operations.
    """
    lattice = np.asarray(supercell.lattice)
    inverse = np.linalg.inv(lattice)
    frac = np.asarray(supercell.frac_coords)
    labels = np.asarray(supercell.elements)
    periodic = np.asarray(supercell.pbc, dtype=bool)

    def wrap(values):
        result = values.copy()
        # The remainder of a tiny negative float may round to 1.
        result[:, periodic] = (values[:, periodic] % 1.0) % 1.0
        return result

    tree = cKDTree(wrap(frac), boxsize=periodic.astype(float))
    for permutation, rotation, fractional, _ in operations:
        matrix = rotation.T
        periods = lattice @ matrix @ inverse
        if not np.allclose(periods, np.rint(periods), atol=1e-10, rtol=0):
            continue
        rotated = frac @ np.rint(periods)
        if np.allclose(matrix, np.rint(matrix), atol=1e-12, rtol=0):
            matrix = np.rint(matrix).astype(int)
        site_maps = []
        for j, image in enumerate(permutation):
            target = int(image)
            mapped = rotated + frac[homes[target]] - rotated[homes[j]]
            _, indices = tree.query(wrap(mapped))
            error = mapped - frac[indices]
            error[:, periodic] -= np.rint(error[:, periodic])
            if (
                len(np.unique(indices)) != len(indices)
                or not np.array_equal(labels[indices], labels)
                or np.max(np.linalg.norm(error @ lattice, axis=1)) >= tolerance
            ):
                break
            site_maps.append(indices)
        else:
            yield permutation, matrix, fractional, np.array(site_maps)


def _supports_symmetry(potential, check=False):
    """Known force backends are covariant unless the caller opts out."""
    from canvas.potentials.empirical.eam import EAMPotential
    from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
    from canvas.potentials.mlip.mace import MACEPotential

    if hasattr(potential, "ifc3_space_group"):
        return bool(potential.ifc3_space_group)
    return check or type(potential) in (
        EAMPotential, LennardJonesPotential, MACEPotential
    )


def _check_force_covariance(supercell, potential, operations, step):
    """Probe up to three nontrivial operations on one asymmetric configuration.

    Each operation is a site permutation and a column-vector rotation. The
    test is a conservative diagnostic, not proof of exact force covariance.
    Failed force calls propagate. A mismatch disables the entire reduction.
    """
    import warnings

    probes = []
    for permutation, rotation in operations:
        if np.allclose(rotation, np.eye(3), atol=1e-12, rtol=0) and np.array_equal(
            permutation, np.arange(len(permutation))
        ):
            continue
        if not any(np.allclose(rotation, other[1]) for other in probes):
            probes.append((permutation, rotation))
    if not probes:
        return True, 0

    def forces(delta):
        structure = supercell.copy()
        structure.cartesian_coords = supercell.cartesian_coords + delta
        values = np.array(potential.compute(structure)[1], dtype=float, copy=True)
        if values.shape != delta.shape or not np.isfinite(values).all():
            raise ValueError("Invalid force array in displacement symmetry check.")
        return values

    displacement = np.random.default_rng(12345).normal(size=(supercell.num_atoms, 3))
    displacement *= step / np.linalg.norm(displacement, axis=1).max()
    reference = forces(displacement)
    count = 1
    for index in np.linspace(0, len(probes) - 1, min(3, len(probes)), dtype=int):
        count += 1
        permutation, rotation = probes[index]
        mapped = np.empty_like(displacement)
        mapped[permutation] = displacement @ rotation.T
        observed = forces(mapped)[permutation]
        predicted = reference @ rotation.T
        error = np.max(abs(observed - predicted))
        if error > 1e-8 + 1e-7 * np.max(abs(predicted)):
            warnings.warn(
                f"Force symmetry check failed ({error:.3e} eV/Angstrom). "
                "Using full finite displacements.", RuntimeWarning, stacklevel=2,
            )
            return False, count
    print(f">>> [Symmetry] Force covariance passed {count-1} probes.")
    return True, count
