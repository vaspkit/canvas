"""CANVAS phonon irreducible-representation classification.

Ordinary point-group character tables supply Mulliken labels where the Bloch
operators can be reduced to a little co-group. At Brillouin-zone boundaries
the classifier can instead use small representations of the space group.

PUBLIC API COMPATIBILITY
------------------------
The original function ``find_rotation_type`` and the constructor and public
methods of ``PhononIrrepsClassifier`` retain their signatures and result keys.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import warnings
import numpy as np
import spglib

from canvas.constants import ATOMIC_NUMBER_MAP
from canvas.core.structure import Structure
from canvas.phonon.irreps import (
    PhononIrrepsAnalyzer,
    _rotation_product_table,
    _small_representation_characters,
)
from canvas.phonon.character_tables import (
    character_tables,
    find_rotation_type_from_class_label,
)


def find_rotation_type(rotation: np.ndarray) -> int:
    """Identify a crystallographic point operation from trace and determinant.

    A type alone does NOT distinguish conjugacy classes (e.g., C2 vs C2').
    Unknown rotations must never silently be treated as the identity.
    """
    r = np.asarray(rotation)
    if r.shape != (3, 3):
        raise ValueError("Rotation must be a 3x3 matrix.")
    tr = int(round(float(np.trace(r))))
    det = int(round(float(np.linalg.det(r))))
    mapping = {(-2, -1): -6, (-1, -1): -4, (0, -1): -3,
               (1, -1): -2, (-3, -1): -1, (3, 1): 1,
               (-1, 1): 2, (0, 1): 3, (1, 1): 4, (2, 1): 6}
    if (tr, det) not in mapping:
        raise ValueError(f"Unrecognized crystallographic rotation: trace={tr}, determinant={det}")
    return mapping[(tr, det)]


class PhononIrrepsClassifier:
    """Classify degenerate phonon subspaces using little-group characters.

    Reciprocal vectors use ROW coordinates: q_cart = q_frac @ reciprocal_lattice.
    Real-space symmetry uses COLUMN convention: x' = R @ x + t.
    The dynamical-matrix eigenvectors are assumed to use the cell-periodic
    (Bravais-translation-only) gauge, as in StrictPhononSolver.
    """

    def __init__(self, primitive: Structure, symprec: float = 1e-3,
                 q_atol: float = 1e-2) -> None:
        self.primitive = primitive
        self.symprec = float(symprec)
        self.q_atol = float(q_atol)
        if self.symprec <= 0 or self.q_atol <= 0:
            raise ValueError("symprec and q_atol must be positive.")
        self.lattice = np.asarray(primitive.lattice, dtype=np.float64)
        self.b_recip = np.asarray(primitive.reciprocal_lattice, dtype=np.float64)
        self.num_prim = int(primitive.num_atoms)
        if np.linalg.det(self.lattice) == 0 or np.linalg.det(self.b_recip) == 0:
            raise ValueError("Lattice and reciprocal lattice must be nonsingular.")
        cell = (self.lattice, np.asarray(primitive.frac_coords, dtype=float),
                [ATOMIC_NUMBER_MAP[el] for el in primitive.elements])
        sym = spglib.get_symmetry(cell, symprec=self.symprec)
        if sym is None or len(sym["rotations"]) == 0:
            raise RuntimeError("spglib could not determine structure symmetry.")
        self.rotations = np.asarray(sym["rotations"], dtype=int)
        self.translations = np.asarray(sym["translations"], dtype=float)
        self._representation_analyzer = PhononIrrepsAnalyzer(primitive, symprec=self.symprec)

    def get_little_group(self, q_cart: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
        """Select operations with R^{-T} q = q + G in fractional coordinates.

        For row vectors the reciprocal transformation is q' = q @ inv(R).
        The invariant criterion is evaluated *modulo integer reciprocal vectors*;
        using the direct-space Cartesian rotation on q is incorrect for a
        nonorthogonal lattice if q is represented as a row vector.
        """
        q = np.asarray(q_cart, dtype=float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("q_cart must be a finite Cartesian 3-vector.")
        qf = q @ np.linalg.inv(self.b_recip)
        rots, trans = [], []
        for r, t in zip(self.rotations, self.translations):
            transformed = qf @ np.linalg.inv(r.astype(float))
            difference = transformed - qf
            difference -= np.rint(difference)
            if np.max(np.abs(difference)) <= min(self.q_atol, 1e-6):
                rots.append(r)
                trans.append(t)
        if not rots:
            raise RuntimeError("Little group is empty, including its identity operation.")
        ra = np.asarray(rots, dtype=int)
        ta = np.asarray(trans, dtype=float)
        try:
            pg = spglib.get_pointgroup(ra)
            symbol = str(pg[0]).strip() if pg is not None else "N/A"
        except Exception:
            symbol = "N/A"
        return ra, ta, symbol

    def _identify_pointgroup_from_operations(self, rotations: np.ndarray) -> str:
        """Use spglib rather than guessing a point group from its group order."""
        result = spglib.get_pointgroup(np.asarray(rotations, dtype=int))
        if result is None:
            raise RuntimeError("Unable to identify the symmetry point group.")
        return str(result[0]).strip()

    def _build_atom_mapping(self, r: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Return the unique atom permutation under (R|t), preserving species."""
        frac = np.asarray(self.primitive.frac_coords, dtype=float)
        elements = list(self.primitive.elements)
        r = np.asarray(r, dtype=int)
        t = np.asarray(t, dtype=float)
        mapping = np.full(self.num_prim, -1, dtype=int)
        for i in range(self.num_prim):
            transformed = frac[i] @ r.T + t
            differences = frac - transformed
            differences -= np.rint(differences)
            distances = np.linalg.norm(differences @ self.lattice, axis=1)
            candidates = [j for j in range(self.num_prim)
                          if elements[j] == elements[i] and distances[j] < self.symprec * 2]
            if len(candidates) != 1:
                raise RuntimeError(f"Non-unique symmetry mapping for atom {i}: {candidates}")
            mapping[i] = candidates[0]
        if len(set(mapping.tolist())) != self.num_prim:
            raise RuntimeError("Symmetry operation is not an atomic permutation.")
        return mapping

    def compute_space_representation(self, r: np.ndarray, t: np.ndarray,
                                     q_cart: np.ndarray) -> np.ndarray:
        """Use the same Convention-1 operator as PhononIrrepsAnalyzer.

        The source-to-target block is R_cart exp(-i q' . L_k), consistent
        with the solver's displacements u(l,k) = e(k) exp(+i q . R_l).
        """
        q = np.asarray(q_cart, dtype=float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("Invalid q vector.")
        return self._representation_analyzer.compute_transformation_matrix(
            r, t, q @ np.linalg.inv(self.b_recip)
        )

    @staticmethod
    def _unknown(frequencies: np.ndarray, pg: str,
                 reason: str = "unclassified") -> List[Dict[str, Any]]:
        # Zero means unresolved, not a claim of one-dimensional symmetry.
        return [{"mode": i + 1, "frequency": float(nu), "degeneracy": 0,
                 "pointgroup": pg, "ir_label": "N/A",
                 "irrep_status": "unresolved", "irrep_reason": reason}
                for i, nu in enumerate(frequencies)]

    @staticmethod
    def _standard_operation_classes(rotations: np.ndarray, table: dict
                                    ) -> Optional[List[int]]:
        """Match in the input setting first, then spglib's point-group setting.

        spglib returns P whose columns are standard basis vectors expressed
        in the input basis. Thus R_standard = inv(P) @ R_input @ P.
        This preserves the conventional distinction between sigma_v and
        sigma_d instead of guessing from their equal trace and class size.
        """
        classes = PhononIrrepsClassifier._operation_classes(rotations, table)
        if classes is not None:
            return classes
        pointgroup = spglib.get_pointgroup(rotations)
        if pointgroup is None:
            return None
        p = np.asarray(pointgroup[2], dtype=float)
        standard = np.linalg.inv(p) @ rotations @ p
        if not np.allclose(standard, np.rint(standard), atol=1e-7, rtol=0):
            return None
        return PhononIrrepsClassifier._operation_classes(
            np.rint(standard).astype(int), table
        )

    def _point_group_operators(self, bloch_operators: np.ndarray,
                               rotations: np.ndarray, translations: np.ndarray,
                               products: np.ndarray, q_frac: np.ndarray
                               ) -> Tuple[np.ndarray, float]:
        """Remove the scalar translation phase and verify the group law.

        For operations fixing q exactly, exp(+i q.t) U(R|t) is an ordinary
        little-co-group representation. At a boundary, first try that
        convention and then use the component of q fixed by all rotations.
        The latter removes the translation phase from that component while
        retaining the Bloch phase from the rest of q. Accept a reduction only
        when all products obey the point-group multiplication law.
        """
        def reduce_and_check(phase_q_frac: np.ndarray) -> Tuple[np.ndarray, float]:
            phases = np.exp(2j * np.pi * (translations @ phase_q_frac))
            matrices = phases[:, None, None] * bloch_operators
            residual = max(float(np.max(np.abs(matrices[i] @ matrices - matrices[indices])))
                           for i, indices in enumerate(products))
            return matrices, residual

        matrices, residual = reduce_and_check(q_frac)
        if residual <= 1e-6:
            return matrices, residual

        # The group average projects onto reciprocal vectors fixed exactly by
        # every rotation. For an order-two operation, its square translates
        # along that fixed subspace, so this cancels the phase of the square.
        q_fixed = (q_frac @ np.linalg.inv(rotations)).mean(axis=0)
        return reduce_and_check(q_fixed)

    @staticmethod
    def _operation_classes(rotations: np.ndarray, table: dict) -> Optional[List[int]]:
        """Map actual symmetry operations to character-table conjugacy classes.

        IMPORTANT: spglib expresses rotations in the *input primitive basis*.
        Matrix-by-matrix comparisons to character-table matrices, which are
        generally tabulated in a conventional basis, are not basis invariant.

        We instead compute actual conjugacy classes using A R A^{-1} within
        the finite point group.  For each class, the pair
        (rotation type, class cardinality) is invariant under a basis change.
        If that signature uniquely identifies a tabulated class, its assignment
        is exact.  Otherwise we only accept an explicit matrix match when the
        full set of operations agrees with that coordinate convention.

        Ambiguities are not resolved by guessing: groups with equal-size,
        equal-type classes can need additional invariant class identification.
        """
        rotations = np.asarray(rotations, dtype=int)
        keys = [tuple(r.ravel()) for r in rotations]
        if len(keys) != len(set(keys)):
            return None
        index = {key: i for i, key in enumerate(keys)}
        unassigned = set(range(len(rotations)))
        actual_classes = []
        while unassigned:
            i = min(unassigned)
            r = rotations[i]
            orbit = set()
            for a in rotations:
                # Inverse of a crystallographic integer unimodular rotation.
                inverse = np.rint(np.linalg.inv(a)).astype(int)
                conjugate = a @ r @ inverse
                j = index.get(tuple(conjugate.ravel()))
                if j is None:
                    return None  # The set is not closed: not a valid point group.
                orbit.add(j)
            if not orbit.issubset(unassigned):
                return None
            unassigned -= orbit
            actual_classes.append(sorted(orbit))

        labels = list(table['rotation_labels'])
        orders = list(table['class_order_list'])
        if sum(orders) != len(rotations):
            return None
        signatures = [(find_rotation_type_from_class_label(label), int(order))
                      for label, order in zip(labels, orders)]

        # Explicit matrices can disambiguate same-signature classes, but only
        # when they describe the very same lattice-coordinate convention.
        candidates = []
        for variant in table.get('class_to_rotations_list', []):
            mapping = {}
            for label, matrices in variant.items():
                if label in labels:
                    for mat in matrices:
                        mapping[tuple(np.asarray(mat, dtype=int).ravel())] = labels.index(label)
            if len(mapping) == len(keys) and all(key in mapping for key in keys):
                candidates.append(mapping)
        explicit = candidates[0] if candidates else None

        result = [-1] * len(rotations)
        used_labels = set()
        for members in actual_classes:
            signature = (find_rotation_type(rotations[members[0]]), len(members))
            options = [k for k, sig in enumerate(signatures) if sig == signature]
            if len(options) == 1:
                label_index = options[0]
            elif explicit is not None:
                assigned = {explicit[keys[i]] for i in members}
                if len(assigned) != 1 or next(iter(assigned)) not in options:
                    return None
                label_index = next(iter(assigned))
            else:
                return None
            if label_index in used_labels:
                return None
            used_labels.add(label_index)
            for i in members:
                result[i] = label_index
        return result if len(used_labels) == len(labels) else None

    def classify_modes(self, q_cart: np.ndarray, frequencies: np.ndarray,
                       eigenvectors: np.ndarray, degenerate_tol: float = 0.08
                       ) -> List[Dict[str, Any]]:
        """Decompose frequency-degenerate eigenspaces into point-group irreps.

        Integer multiplicities are accepted only if they agree with character
        orthogonality to numerical tolerance.  Accidental degeneracies may be
        reducible (e.g. A1 + B1). Character projectors identify individual
        eigenvectors only when their irrep weights are unambiguous; otherwise
        the reducible-subspace label is retained for the whole cluster.
        Non-Gamma Mulliken labels refer to the verified, translation-reduced
        little co-group in spglib's standard setting. Numbered small irreps
        refer to the space-group operation representatives in the input cell.
        Frequencies may follow connected bands; results keep the input mode order.
        """
        freqs = np.asarray(frequencies, dtype=float)
        eig = np.asarray(eigenvectors, dtype=complex)
        q = np.asarray(q_cart, dtype=float)
        if freqs.ndim != 1 or not len(freqs) or not np.isfinite(freqs).all():
            raise ValueError("frequencies must be a nonempty finite 1D array.")
        dim = len(freqs)
        if eig.shape != (dim, dim) or not np.isfinite(eig).all():
            raise ValueError("eigenvectors must have shape (3*N, 3*N) and finite entries.")
        if dim != 3 * self.num_prim or not np.isfinite(degenerate_tol) or degenerate_tol < 0:
            raise ValueError("Invalid mode count or degeneracy tolerance.")
        if np.linalg.norm(eig.conj().T @ eig - np.eye(dim), ord=np.inf) > 1e-5:
            raise ValueError("Phonon eigenvectors must be orthonormal.")

        rotations, translations, pg = self.get_little_group(q)
        table = character_tables.get(pg)
        if table is None:
            return self._unknown(freqs, pg, "missing_character_table")
        n_ops = len(rotations)
        # The primitive cell gives one Seitz representative per rotation.
        if len({tuple(r.flatten()) for r in rotations}) != n_ops:
            warnings.warn("Little group contains repeated rotations; irreps need small-group treatment.")
            return self._unknown(freqs, pg, "repeated_rotations_require_small_representations")
        if n_ops != int(np.sum(table["class_order_list"])):
            return self._unknown(freqs, pg, "character_table_order_mismatch")
        # Reduce reciprocal-equivalent Gamma points only. Component-wise
        # folding of a generic q into [-1/2, 1/2] can introduce G != 0 into
        # operations that originally fixed q exactly (e.g. Si's K-Gamma line),
        # needlessly changing the translation-reduced factor system.
        qf = q @ np.linalg.inv(self.b_recip)
        if np.max(np.abs(qf - np.rint(qf))) < 1e-7:
            qf -= np.rint(qf)
        q = qf @ self.b_recip
        products = _rotation_product_table(rotations)
        if products is None:
            return self._unknown(freqs, pg, "little_group_not_closed")
        bloch = np.asarray([self.compute_space_representation(r, t, q)
                            for r, t in zip(rotations, translations)])
        matrices, group_residual = self._point_group_operators(
            bloch, rotations, translations, products, qf
        )
        class_ids = self._standard_operation_classes(rotations, table) if group_residual <= 1e-6 else None
        use_small_irreps = class_ids is None
        if use_small_irreps:
            small_irreps = _small_representation_characters(rotations, translations, qf, products, bloch)
            if small_irreps is None:
                return self._unknown(freqs, pg, "small_representation_construction_failed")
            rep_chars, ir_dims = small_irreps
            labels = [f"ρ{i + 1}" for i in range(len(ir_dims))]
            matrices = bloch
        else:
            chars = np.asarray(table["character_table"], dtype=complex)
            labels = list(table["ir_labels"])
            rep_chars = chars[:, class_ids]
            identity = table["rotation_labels"].index("E")
            ir_dims = np.rint(chars[:, identity].real).astype(int)
        if np.any(ir_dims <= 0):
            return self._unknown(freqs, pg, "invalid_irrep_dimensions")
        frequency_order = np.argsort(freqs, kind="stable")
        clusters: List[List[int]] = []
        for i in frequency_order:
            if not clusters or abs(freqs[i] - freqs[clusters[-1][0]]) > degenerate_tol:
                clusters.append([i])
            else:
                clusters[-1].append(i)
        out = self._unknown(freqs, pg, "character_decomposition_failed")
        if use_small_irreps:
            for item in out:
                item["irrep_convention"] = "space_group_small_representation"
        for cluster in clusters:
            for mode in cluster:
                out[mode]["frequency_cluster_size"] = len(cluster)
                out[mode]["cluster_modes"] = sorted(int(i) + 1 for i in cluster)
                out[mode]["little_group_order"] = n_ops
        def decompose_basis(basis):
            # An individual eigenvector in a degenerate subspace is gauge
            # arbitrary; only this projected TRACE is gauge invariant.
            restricted = basis.conj().T @ matrices @ basis
            observed = np.trace(restricted, axis1=1, axis2=2)
            leakage = float(np.max(np.linalg.norm(
                matrices @ basis - basis @ restricted, axis=(1, 2)
            )) / np.sqrt(basis.shape[1]))
            multiplicities = (rep_chars.conj() @ observed) / n_ops
            rounded = np.rint(np.real(multiplicities)).astype(int)
            reconstructed = rounded @ rep_chars
            # Conservative validation, especially for nearly degenerate modes.
            valid = (leakage < 0.05
                     and np.max(np.abs(np.imag(multiplicities))) < 0.10
                     and np.max(np.abs(np.real(multiplicities) - rounded)) < 0.10
                     and np.all(rounded >= 0)
                     and int(rounded @ ir_dims) == basis.shape[1]
                     and np.max(np.abs(reconstructed - observed)) < 0.15)
            return restricted, leakage, rounded if valid else None

        for cluster in clusters:
            restricted, leakage, rounded = decompose_basis(eig[:, cluster])
            if rounded is None:
                for mode in cluster:
                    out[mode]["subspace_residual"] = leakage
                    if leakage >= 0.05:
                        out[mode]["irrep_reason"] = "subspace_not_invariant"
                continue
            # Character projectors resolve nearby branches without assigning
            # sorted labels to arbitrary eigenvector indices. If eigenvectors
            # mix inequivalent irreps in an exact accidental degeneracy, report
            # the whole reducible subspace instead of fabricating mode labels.
            diagonal = np.diagonal(restricted, axis1=1, axis2=2)
            weights = ir_dims[:, None] * (rep_chars.conj() @ diagonal) / n_ops
            assignments = np.argmax(weights.real, axis=0)
            ideal = np.eye(len(labels))[:, assignments]
            resolved = (np.max(np.abs(weights - ideal)) < 0.10
                        and np.array_equal(np.bincount(assignments, minlength=len(labels)),
                                           rounded * ir_dims))
            terms = [(f"{count}{labels[i]}" if count > 1 else labels[i])
                     for i, count in enumerate(rounded) if count]
            for j, mode in enumerate(cluster):
                ir = int(assignments[j])
                out[mode].update(
                    ir_label=labels[ir] if resolved else " + ".join(terms),
                    degeneracy=int(ir_dims[ir]) if resolved else len(cluster),
                    irrep_status="assigned" if resolved else "reducible_subspace",
                    irrep_reason="" if resolved else "eigenvectors_mix_inequivalent_irreps",
                    subspace_residual=leakage,
                )
        # Backwards-compatible enrichment: PhononResult reads these optional
        # fields when preparing Gamma-point acoustic/optical decompositions.
        if np.max(np.abs(qf - np.rint(qf))) < 1e-7:
            def decomposition(indices):
                # The character trace belongs to the whole selected subspace,
                # independent of arbitrary rotations of degenerate eigenvectors.
                # Do not count composite labels once per mode, or require each
                # vector to belong to a single irrep. A non-invariant subset
                # still fails the same leakage/character validation as above.
                indices = list(indices)
                if not indices:
                    return "N/A"
                _, _, counts = decompose_basis(eig[:, indices])
                if counts is None:
                    return "N/A"
                terms = [(f"{count}{label}" if count > 1 else label)
                         for label, count in zip(labels, counts) if count]
                return " + ".join(terms) or "N/A"
            # The three rigid translations are identified by their acoustic
            # eigenfrequency cluster only when the lowest three modes are zero.
            acoustic = frequency_order[:3]
            acoustic_valid = dim >= 3 and np.max(np.abs(freqs[acoustic])) < 0.10
            ac = decomposition(acoustic) if acoustic_valid else "N/A"
            op = decomposition(frequency_order[3:]) if acoustic_valid else "N/A"
            total = decomposition(range(dim))
            for i, item in enumerate(out):
                item["gamma_acoustic"] = ac
                item["gamma_optical"] = op
                item["gamma_total"] = total
                item["nature"] = (
                    "Acoustic" if acoustic_valid and i in acoustic else "Optical"
                )
                item["raw_ir_label"] = item["ir_label"]
        return out
