"""Scientific implementation for modeling: supercell; no HTTP or workspace state."""

from __future__ import annotations

from typing import Any, Dict, List, Union

import numpy as np

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.structures.model import Structure


class SupercellSearch(ModelGeometry):
    """Scientific search responsibilities for supercell."""

    @staticmethod
    def find_orthogonal_supercells(
        structure: "Structure",
        min_atoms: int = 1,
        max_atoms: int = 200,
        angle_tolerance: float = 5.0,
        max_strain: float = 0.05,
        target_shape: str = "cubic",
        deduplicate: bool = True,
    ) -> List[Dict[str, Any]]:
        """Function: Search a bounded integer grid including nonprimitive axes for
            orthogonal cells.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            min_atoms (int): Minimum total number of atoms in a returned candidate cell.
            max_atoms (int): Maximum total number of atoms in a returned candidate cell.
            angle_tolerance (float): Maximum deviation from a right angle in degrees.
            max_strain (float): Maximum permitted principal stretch deviation from unity
                after orthogonalization.
            target_shape (str): Candidate ranking preference, cubic or unrestricted.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = Supercell.find_orthogonal_supercells(structure, min_atoms,
                max_atoms, angle_tolerance, max_strain, target_shape)

        Notes:
            deduplicate=True filters complete eligible candidates before the20 result
            limit, retaining minimum generated atom counts and stable ties. False
            preserves legacy ranking/cutoff. Site decorations are verified; bounded
            uncertainty retains candidates. No new primitive cell is generated.
            This is a bounded search, not a proof that an arbitrary lattice has no
            commensurate orthogonal cell outside the searched integer range.
        """
        if not isinstance(deduplicate,(bool,np.bool_)):raise ValueError('deduplicate must be boolean.')
        lat_matrix = np.array(structure.lattice_vectors, dtype=float)
        periodic = np.asarray(getattr(structure, "pbc", [True]*3), dtype=bool)

        prim_species = np.array(structure.atomic_species)
        n_atoms_orig = len(prim_species)

        # 2. Topology Inspection: Automatically determine dimension and vacuum
        # orientation
        is_2d = getattr(structure, "dimension", 3) == 2
        vac_axes = getattr(structure, "vacuum_axes", (False, False, True))
        vac_x, vac_y, vac_z = vac_axes

        max_scale = (max_atoms / max(n_atoms_orig, 1)) ** (
            0.5 if is_2d else (1.0 / 3.0)
        )
        search_range = max(int(np.ceil(max_scale * 1.5)), 2)
        r_arr = np.arange(-search_range, search_range + 1)

        # 3. Construct candidate search grid based on topological system dimensionality
        if is_2d:
            if vac_z:
                gx, gy = np.meshgrid(r_arr, r_arr, indexing="ij")
                triplets = np.column_stack(
                    [gx.ravel(), gy.ravel(), np.zeros_like(gx.ravel())]
                )
            elif vac_y:
                gx, gz = np.meshgrid(r_arr, r_arr, indexing="ij")
                triplets = np.column_stack(
                    [gx.ravel(), np.zeros_like(gx.ravel()), gz.ravel()]
                )
            else:  # vac_x
                gy, gz = np.meshgrid(r_arr, r_arr, indexing="ij")
                triplets = np.column_stack(
                    [np.zeros_like(gy.ravel()), gy.ravel(), gz.ravel()]
                )
        else:
            gx, gy, gz = np.meshgrid(r_arr, r_arr, r_arr, indexing="ij")
            triplets = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        triplets = triplets[np.any(triplets != 0, axis=1)]
        candidates = np.dot(triplets, lat_matrix)
        lengths = np.linalg.norm(candidates, axis=1)

        # Opposite directions are equivalent; retain integer multiples.
        valid_mask = np.array([row[np.flatnonzero(row)[0]] > 0 for row in triplets])

        search_indices = triplets[valid_mask]
        search_vecs = candidates[valid_mask]
        search_lens = lengths[valid_mask]

        if len(search_vecs) == 0:
            raise ValueError(
                f"No primitive lattice vectors generated within search range. "
                f"Consider increasing max_atoms (currently {max_atoms})."
            )

        # 4. Vectorized pair selection for nearly orthogonal vectors v1 and v2
        cos_tol = np.sin(np.radians(angle_tolerance))
        dots = np.dot(search_vecs, search_vecs.T)
        lens_matrix = np.outer(search_lens, search_lens)
        cosines = np.clip(dots / lens_matrix, -1.0, 1.0)

        valid_pairs_mask = (np.abs(cosines) <= cos_tol + 1e-12) & np.triu(
            np.ones_like(cosines, dtype=bool), k=1
        )
        i_idx, j_idx = np.where(valid_pairs_mask)

        if len(i_idx) == 0:
            raise ValueError(
                f"No orthogonal vector pairs found within "
                f"angle_tolerance={angle_tolerance}°. "
                f"Try increasing angle_tolerance or max_atoms (currently {max_atoms})."
            )

        m1_batch = search_indices[i_idx]
        m2_batch = search_indices[j_idx]
        v1_batch = search_vecs[i_idx]
        v2_batch = search_vecs[j_idx]

        valid_solutions = []

        # 5. Derivation of the third orthogonal integer vector m3
        for k in range(len(m1_batch)):
            m1, m2 = m1_batch[k], m2_batch[k]
            v1, v2 = v1_batch[k], v2_batch[k]

            if is_2d:
                if vac_z:
                    m3_candidates = [np.array([0, 0, 1])]
                elif vac_y:
                    m3_candidates = [np.array([0, 1, 0])]
                else:
                    m3_candidates = [np.array([1, 0, 0])]
            else:
                products1 = np.abs(search_vecs @ v1) / (
                    search_lens * np.linalg.norm(v1)
                )
                products2 = np.abs(search_vecs @ v2) / (
                    search_lens * np.linalg.norm(v2)
                )
                m3_candidates = search_indices[
                    (products1 <= cos_tol + 1e-12) & (products2 <= cos_tol + 1e-12)
                ]

            for m3 in m3_candidates:
                p_matrix = np.array([m1, m2, m3])
                if not periodic.all() and (~np.any(p_matrix[:, ~periodic], axis=1)).sum() != periodic.sum():
                    continue
                det_raw = np.linalg.det(p_matrix)
                det_p = int(round(abs(det_raw)))

                if det_p == 0:
                    continue

                # Ensure right-handed coordinate system (positive determinant)
                if det_raw < 0:
                    p_matrix[2] = -p_matrix[2]

                num_atoms_new = n_atoms_orig * det_p
                if num_atoms_new < min_atoms or num_atoms_new > max_atoms:
                    continue

                v3 = np.dot(p_matrix[2], lat_matrix)
                vectors = [v1, v2, v3]
                angles, max_dev, valid_angles = [], 0.0, True

                for pair_idx in [(0, 1), (1, 2), (2, 0)]:
                    u_vec, v_vec = vectors[pair_idx[0]], vectors[pair_idx[1]]
                    cos_val = np.clip(
                        np.dot(u_vec, v_vec)
                        / (np.linalg.norm(u_vec) * np.linalg.norm(v_vec)),
                        -1.0,
                        1.0,
                    )
                    angle = float(np.degrees(np.arccos(cos_val)))
                    dev = abs(90.0 - angle)
                    if dev > angle_tolerance:
                        valid_angles = False
                        break
                    angles.append(angle)
                    max_dev = max(max_dev, dev)

                if valid_angles and (max_dev / 90.0) <= max_strain:
                    vec_lens = [float(np.linalg.norm(v)) for v in vectors]
                    mean_l = np.mean(vec_lens[:2]) if is_2d else np.mean(vec_lens)
                    anisotropy = float(
                        np.std(vec_lens[:2] if is_2d else vec_lens) / max(mean_l, 1e-8)
                    )
                    shape_score = max_dev + (
                        anisotropy * 10.0
                        if str(target_shape).lower() == "cubic"
                        else 0.0
                    )

                    valid_solutions.append(
                        {
                            "P": p_matrix,
                            "num_atoms": num_atoms_new,
                            "vectors": vectors,
                            "lengths": vec_lens,
                            "angles": angles,
                            "angle_deviation": max_dev,
                            "anisotropy": anisotropy,
                            "score": shape_score,
                        }
                    )

        if not valid_solutions:
            raise ValueError(
                f"No orthogonal supercell solution found within constraint limits "
                f"(min_atoms={min_atoms}, max_atoms={max_atoms}, "
                f"angle_tolerance={angle_tolerance}°). "
                f"Try increasing max_atoms or angle_tolerance."
            )

        # 6. Deduplicate solutions by total atom count and sorted vector lengths
        unique_solutions = []
        seen_keys = set()
        for sol in valid_solutions:
            lens = tuple(sorted([round(l, 3) for l in sol["lengths"]]))
            key = (sol["num_atoms"], lens)
            if key not in seen_keys:
                seen_keys.add(key)
                unique_solutions.append(sol)

        # Sort by angle deviation, cubic anisotropy (if target_shape=='cubic'), and atom
        # count
        if str(target_shape).lower() == "cubic":
            unique_solutions.sort(
                key=lambda s: (
                    round(s["angle_deviation"], 4),
                    round(s["anisotropy"], 4),
                    s["num_atoms"],
                )
            )
        else:
            unique_solutions.sort(
                key=lambda s: (round(s["angle_deviation"], 4), s["num_atoms"])
            )

        final_results = []

        # 7. Construct and populate orthogonal supercell structure objects
        for sol in (unique_solutions if deduplicate else unique_solutions[:20]):
            p_matrix = sol["P"]
            new_lengths = sol["lengths"]

            new_struct = ModelGeometry._create_supercell_from_matrix(
                structure, p_matrix
            )
            original_lattice = new_struct.lattice_vectors.copy()
            fractional = new_struct.frac_coords
            ortho_lattice = np.diag(new_lengths)
            deformation = np.linalg.solve(original_lattice, ortho_lattice)
            principal_stretches = np.linalg.svd(deformation, compute_uv=False)
            physical_strain = float(np.max(np.abs(principal_stretches - 1.0)))
            if physical_strain > max_strain + 1e-12:
                continue
            sol["physical_strain"] = physical_strain
            new_struct.lattice_vectors = ortho_lattice
            new_struct.frac_coords = fractional

            final_results.append(
                {
                    "structure": new_struct,
                    "transformation": (
                        p_matrix.tolist()
                        if isinstance(p_matrix, np.ndarray)
                        else p_matrix
                    ),
                    "num_atoms": sol["num_atoms"],
                    "atoms": sol["num_atoms"],  # Legacy API compatibility alias
                    "max_strain": sol["angle_deviation"] / 90.0,
                    "angle_deviation": sol["angle_deviation"],
                    "score": sol["score"],  # Legacy API compatibility alias
                    "lengths": new_lengths,
                }
            )

        if not final_results:
            raise ValueError(
                f"Failed to generate valid orthogonal supercells within atom limit "
                f"(max_atoms={max_atoms}, angle_tolerance={angle_tolerance}°)."
            )

        for res in final_results:
            if "structure" in res and hasattr(res["structure"], "record_history"):
                res["structure"].record_history(
                    "find_orthogonal_supercells",
                    {
                        "min_atoms": min_atoms,
                        "max_atoms": max_atoms,
                        "angle_tolerance": angle_tolerance,
                        "max_strain": max_strain,
                        "target_shape": target_shape,
                    },
                )

        if deduplicate:
            from canvas.geometry.geometry.generated_structure_matching import deduplicate_generated_structures
            # The search always writes the original vacuum vector as output row c.
            grouped = deduplicate_generated_structures(
                [entry["structure"] for entry in final_results],
                periodic="xy" if is_2d else "xyz",
            )
            final_results = [final_results[i] for i in grouped["unique_indices"][:20]]
        return final_results


    @staticmethod
    def create_optimal_supercell(
        structure: "Structure",
        target_size: int,
        target_shape: str = "sc",
        search_limit: int = 2,
    ) -> "Structure":
        """Fill a fixed-size integer supercell from a finite metric-shape search.

        Search all integer matrices within +/- search_limit of the rounded
        ideal transformation, restricted to abs(det(P)) == target_size. The
        rotationally invariant full Gram-matrix score includes lengths and
        angles for sc or primitive fcc. This is a local finite optimum, not a
        global guarantee. search_limit accepts integers 0..2 only; larger
        requests raise ValueError before allocating (2*limit+1)**9 matrices.
        The box bounds candidate selection; the search may negate the chosen matrix
        afterward to make its determinant positive. History records that final
        applied representative, which can lie outside the selection box.
        No cell strain or rotation is applied, and indexed data are replicated
        through CellGeometry's exact integer quotient construction.
        """
        from numbers import Integral



        if isinstance(target_size, (bool, np.bool_)) or not isinstance(target_size, Integral) or target_size < 1:
            raise ValueError("target_size must be a positive integer.")
        if isinstance(search_limit, (bool, np.bool_)) or not isinstance(search_limit, Integral) or not 0 <= search_limit <= 2:
            raise ValueError("search_limit must be an integer from 0 through 2.")
        if target_shape not in ("sc", "fcc"):
            raise ValueError("target_shape must be 'sc' or 'fcc'.")
        validated = CellGeometry._working_structure(structure)
        cell = validated.lattice_vectors
        target = np.eye(3) if target_shape == "sc" else 0.5 * (np.ones((3, 3)) - np.eye(3))
        norm = (target_size * abs(np.linalg.det(cell)) / np.linalg.det(target)) ** (-1.0 / 3.0)
        start = np.rint(target @ np.linalg.inv(norm * cell)).astype(np.int64)
        # Screen integer determinants before allocating candidate cells.
        offsets = np.indices((2 * search_limit + 1,) * 3).reshape(3, -1).T - search_limit
        rows = start[:, None, :] + offsets[None, :, :]
        determinants = np.cross(rows[0, :, None, :], rows[1, None, :, :]) @ rows[2].T
        if not np.any(np.abs(determinants) == target_size):
            raise ValueError("No transformation with target_size exists in the requested search.")
        indices=np.argwhere(np.abs(determinants)==target_size)
        candidates=rows[np.arange(3),indices]
        candidates[np.linalg.det(candidates)<0]*=-1
        metric=(candidates @ (norm*cell))
        gram=metric @ metric.transpose(0,2,1)
        length2=target[0] @ target[0]
        scores=np.sum(((gram-target@target.T)/length2)**2,axis=(1,2))
        ties=np.flatnonzero(scores < scores.min()+1e-6)
        ideal=target@np.linalg.inv(norm*cell)
        selected=ties[np.argmin(np.sum((candidates[ties]-ideal)**2,axis=(1,2)))]
        transform=candidates[selected]
        transform = np.asarray(transform)
        if (transform.shape != (3, 3) or not np.allclose(transform, np.rint(transform), atol=1e-10, rtol=0)
                or abs(round(np.linalg.det(transform))) != target_size):
            raise ValueError("Shape search did not produce an integer transformation of target_size.")
        transform = np.rint(transform).astype(np.int64)
        result = CellGeometry.apply_transformation(structure, transform)
        result.record_history("create_optimal_supercell", {
            "target_size": int(target_size), "target_shape": target_shape,
            "search_limit": int(search_limit), "score_key": "metric",
            "score": float(scores[selected]),
            "transformation_matrix": transform.tolist(),
            "candidate_matrix_count": (2 * int(search_limit) + 1) ** 9,
            "search_scope": "finite integer box around rounded ideal transformation",
        })
        return result

