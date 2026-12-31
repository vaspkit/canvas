"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Supercell expansion factory and lattice translation vector indexing.
"""

from __future__ import annotations

from copy import deepcopy
import itertools
from typing import List, Tuple, Union

import numpy as np

from canvas.core.structure import Structure


class StructureBuilder:
    """
    Function:
        Provides geometric algorithms for constructing supercells and tracking
        Bravais lattice translation vectors required for Convention 1 dynamical
        matrix phase evaluations.
    Args:
        None
    Returns:
        None
    Usage:
        >>> sc, idx, r_shifts = StructureBuilder.make_supercell(prim, [2, 2, 2])
    """

    @staticmethod
    def make_supercell(
        struct: Structure,
        scaling_matrix: Union[List[int], Tuple[int, ...], np.ndarray],
    ) -> Tuple[Structure, np.ndarray, np.ndarray]:
        """
        Function:
            Constructs an integer supercell for arbitrary (diagonal or non-diagonal)
            transformation matrices M using exact bounding-box lattice enumeration:
                L_sc = M @ L_prim
            Computes exact primitive Bravais lattice translations R_l = n @ L_prim.
            Integer shifts are centered symmetrically around zero to ensure strict inversion pairing.
        Args:
            struct (Structure): Primitive crystal configuration.
            scaling_matrix (Union[List[int], Tuple[int, ...], np.ndarray]):
                Transformation matrix M of shape (3,) or (3, 3).
        Returns:
            Tuple[Structure, np.ndarray, np.ndarray]:
                - sc_struct (Structure): Expanded supercell structure.
                - sc_prim_idx (np.ndarray): 1D integer mapping of supercell
                  atoms back to primitive basis index kappa.
                - sc_translations (np.ndarray): Array of shape (N_sc, 3)
                  containing pure Cartesian Bravais translations R_l.
        Usage:
            >>> sc, prim_idx, r_vecs = StructureBuilder.make_supercell(p, [[0,1,1],[1,0,1],[1,1,0]])
        """
        struct = Structure.coerce(struct)
        raw = np.asarray(scaling_matrix, dtype=float)
        if not np.isfinite(raw).all() or not np.equal(raw, np.rint(raw)).all():
            raise ValueError("Supercell matrix must be finite and integer")
        m_mat = raw.astype(int)
        if m_mat.shape == (3,):
            m_mat = np.diag(m_mat)
        elif m_mat.shape != (3, 3):
            raise ValueError(f"Scaling matrix must be of shape (3,) or (3, 3), received {m_mat.shape}")

        flags = np.asarray(struct.pbc, dtype=bool)
        for axis in np.flatnonzero(~flags):
            if not np.array_equal(
                m_mat[axis], np.eye(3, dtype=int)[axis]
            ) or not np.array_equal(m_mat[:, axis], np.eye(3, dtype=int)[:, axis]):
                raise ValueError("Cannot replicate or mix a nonperiodic supercell axis")
        det_m = int(np.round(np.abs(np.linalg.det(m_mat))))
        if det_m < 1:
            raise ValueError(f"Singular or invalid scaling matrix. Determinant = {det_m}")

        new_lattice = m_mat.astype(np.float64) @ struct.lattice
        inv_m = np.linalg.inv(m_mat.astype(np.float64))

        # ---------------------------------------------------------------------
        # Universal Parallelepiped Bounding Box Search for Arbitrary M
        # ---------------------------------------------------------------------
        corners = np.array(list(itertools.product([0, 1], repeat=3)), dtype=np.float64)
        sc_corners_in_prim = corners @ m_mat

        min_bounds = np.floor(np.min(sc_corners_in_prim, axis=0)).astype(int) - 1
        max_bounds = np.ceil(np.max(sc_corners_in_prim, axis=0)).astype(int) + 1

        shifts_list: List[np.ndarray] = []
        for i in range(min_bounds[0], max_bounds[0] + 1):
            for j in range(min_bounds[1], max_bounds[1] + 1):
                for k in range(min_bounds[2], max_bounds[2] + 1):
                    shift = np.array([i, j, k], dtype=np.float64)
                    frac_in_sc = shift @ inv_m
                    # Test if fractional coordinate inside primary supercell unit interval [0, 1)
                    if np.all(frac_in_sc >= -1e-5) and np.all(frac_in_sc < 1.0 - 1e-5):
                        shifts_list.append(shift)

        if len(shifts_list) != det_m:
            # Fallback exact modulo reduction if boundary points alias on vertices
            shifts_list = []
            for i in range(min_bounds[0], max_bounds[0] + 1):
                for j in range(min_bounds[1], max_bounds[1] + 1):
                    for k in range(min_bounds[2], max_bounds[2] + 1):
                        shift = np.array([i, j, k], dtype=np.float64)
                        frac_in_sc = np.mod(shift @ inv_m, 1.0)
                        frac_in_sc[frac_in_sc >= 1.0 - 1e-9] = 0.0
                        if not any(np.allclose(frac_in_sc, s @ inv_m, atol=1e-5) for s in shifts_list):
                            shifts_list.append(shift)
                            if len(shifts_list) == det_m:
                                break
                    if len(shifts_list) == det_m:
                        break
                if len(shifts_list) == det_m:
                    break

        shifts_array = np.array(shifts_list, dtype=np.float64)

        # Center shifts symmetrically around zero for inversion pairing
        shifts_center_mass = np.mean(shifts_array, axis=0)
        shifts_array = shifts_array - np.round(shifts_center_mass)
        # The representative of the home cell can move to a nonzero
        # supercell translation when a skew cell is centered.
        supercell_shifts = shifts_array @ inv_m
        home = np.flatnonzero(np.all(
            np.abs(supercell_shifts - np.rint(supercell_shifts)) < 1e-8, axis=1,
        ))
        if len(home) != 1:
            raise ValueError("Supercell translations must contain exactly one home-cell image")
        shifts_array[home[0]] = 0.0

        sc_frac: List[np.ndarray] = []
        sc_elements: List[str] = []
        sc_prim_idx: List[int] = []
        sc_translations: List[np.ndarray] = []

        for i_prim, (s_p, el) in enumerate(zip(struct.frac_coords, struct.elements)):
            for shift in shifts_array:
                s_sc = (s_p + shift) @ inv_m
                s_sc[flags] %= 1.0
                s_sc[flags & (s_sc >= 1.0 - 1e-11)] = 0.0

                sc_frac.append(s_sc)
                sc_elements.append(el)
                sc_prim_idx.append(i_prim)
                sc_translations.append(shift @ struct.lattice)

        sc_struct = Structure._from_native(
            lattice=new_lattice,
            frac_coords=np.array(sc_frac, dtype=np.float64),
            elements=sc_elements,
            comment=f"{struct.comment} - Supercell ({det_m})",
            pbc_dimension=struct.pbc_dimension,
        )

        indices = np.asarray(sc_prim_idx, dtype=int)
        sc_struct._pbc = tuple(struct.pbc)
        sc_struct.selective_mask = struct.selective_mask[indices].copy()
        sc_struct.info = deepcopy(struct.info)
        stale = {
            "energy", "ref_energy", "force", "forces", "ref_forces", "stress",
            "ref_stress", "virial", "virials", "ref_virial",
        } if det_m > 1 else set()
        sc_struct.info = {key: value for key, value in sc_struct.info.items()
                          if key.lower() not in stale}
        for name, values in struct.site_properties.items():
            if name.lower() in stale:
                continue
            replicas = values[indices].copy()
            if name == "workflow_atom_id" and det_m > 1:
                # Keep the original IDs in the home cell. Each translated
                # image needs its own ID when exported as a workflow artifact.
                names = [str(value) for value in replicas]
                used = set(names)
                for index, atom_id in enumerate(names):
                    if index % det_m == home[0]:
                        continue
                    candidate = f"{atom_id}@{index + 1}"
                    while candidate in used:
                        candidate += "@"
                    names[index] = candidate
                    used.add(candidate)
                replicas = np.asarray(names)
            sc_struct.add_site_property(name, replicas)
        if getattr(struct, "velocities", None) is not None:
            sc_struct.velocities = np.asarray(struct.velocities)[indices].copy()
        return (
            sc_struct,
            np.array(sc_prim_idx, dtype=int),
            np.array(sc_translations, dtype=np.float64),
        )
