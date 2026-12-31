"""Scientific implementation for geometry: model_geometry; no HTTP or workspace state."""

from __future__ import annotations

import itertools
import warnings
from typing import List

import numpy as np
import spglib

from canvas.geometry.geometry.periodic_geometry import minimum_image, unwrap_layer
from canvas.geometry.geometry.site_properties import site_properties
from canvas.geometry.structures.model import Structure


class ModelGeometry:
    """Related scientific operations with independent feature ownership."""

    @staticmethod
    def _pbc_distance_2d(p1: np.ndarray, p2: np.ndarray, cell_xy: np.ndarray) -> float:
        """Function: Calculate an exact in-plane periodic distance by QR sphere
            decoding.

        Args:
            p1 (np.ndarray): First in-plane Cartesian point.
            p2 (np.ndarray): Second in-plane Cartesian point.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.

        Returns:
            float: Closest in-plane image distance in Angstroms.

        Usage:
            result = ModelGeometry._pbc_distance_2d(p1, p2, cell_xy)
        """
        displacement = np.asarray(p1)[:2] - np.asarray(p2)[:2]
        return float(np.linalg.norm(minimum_image(displacement, cell_xy)))

    @classmethod
    def _find_unique_site_indices(
        cls, structure: Structure, symprec: float
    ) -> List[int]:
        """Function: Select one source atom from each decorated space-group site orbit.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.

        Returns:
            list[int]: Representative source atom indices.

        Usage:
            result = ModelGeometry._find_unique_site_indices(structure, symprec)
        """
        if spglib is None:
            warnings.warn("spglib not installed. Returning all atoms as unique.")
            return list(range(structure.num_atoms))

        cell = structure.get_spglib_cell()
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if dataset is None:
            return list(range(structure.num_atoms))
        return np.unique(dataset.equivalent_atoms).tolist()

    @staticmethod
    def _internal_make_supercell(structure: Structure, scaling: List[int]) -> Structure:
        """Function: Replicate a diagonal supercell and every indexed site property.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            scaling (List[int]): Three positive integer replication factors.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = ModelGeometry._internal_make_supercell(structure, scaling)
        """
        lat_vecs = structure.lattice_vectors
        cart_coords = structure.cart_coords
        species = structure.atomic_species

        new_coords = []
        new_species = []
        if len(scaling) != 3 or any(
            int(value) != value or value < 1 for value in scaling
        ):
            raise ValueError("Supercell repetitions must be three positive integers.")
        nx, ny, nz = map(int, scaling)

        for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
            translation = i * lat_vecs[0] + j * lat_vecs[1] + k * lat_vecs[2]
            for atom_idx in range(len(cart_coords)):
                new_coords.append(cart_coords[atom_idx] + translation)
                new_species.append(species[atom_idx])

        new_lattice = np.array([lat_vecs[0] * nx, lat_vecs[1] * ny, lat_vecs[2] * nz])
        return Structure(
            new_lattice,
            new_species,
            np.array(new_coords),
            pbc=getattr(structure, "pbc", True),
            coords_are_cartesian=True,
            site_properties=site_properties(
                [(structure, list(range(structure.num_atoms)) * (nx * ny * nz))]
            ),
        )

    @staticmethod
    def _get_gcd_of_rows(arr: np.ndarray) -> np.ndarray:
        """Function: Calculate the nonnegative greatest common divisor of each integer
            row.

        Args:
            arr (np.ndarray): Integer matrix whose row-wise greatest common divisors are
                requested.

        Returns:
            numpy.ndarray: Integer greatest common divisor for each row.

        Usage:
            result = ModelGeometry._get_gcd_of_rows(arr)
        """
        return np.gcd.reduce(np.abs(arr), axis=1)

    @staticmethod
    def _stack_layers_robust(
        struct_bottom: "Structure",
        struct_top: "Structure",
        interlayer_gap: float,
        vacuum: float,
        center_z: bool,
    ) -> "Structure":
        """Function: Unwrap layers at their largest vacuum gaps and stack along the ab
            normal.

        Args:
            struct_bottom (Structure): Bottom slab defining the common in-plane lattice
                and surface normal.
            struct_top (Structure): Top slab sharing the bottom slab in-plane lattice.
            interlayer_gap (float): Nearest-plane separation in Angstroms between
                stacked layers.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            center_z (bool): Center the assembled slab within its normal-direction
                vacuum box.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = ModelGeometry._stack_layers_robust(struct_bottom, struct_top,
                interlayer_gap, vacuum, center_z)
        """
        from canvas.geometry.structures.model import Structure

        # 1. Compute the rigorous surface normal of the bottom structure (reference
        # plane)
        lat_bot = struct_bottom.lattice_vectors
        a_vec, b_vec = lat_bot[0], lat_bot[1]
        normal_vec = np.cross(a_vec, b_vec)
        norm_mag = np.linalg.norm(normal_vec)
        if norm_mag < 1e-9:
            raise ValueError(
                "Bottom structure lattice vectors 'a' and 'b' are collinear."
            )
        normal_vec /= norm_mag

        coords_bot = unwrap_layer(struct_bottom)
        coords_top = unwrap_layer(struct_top)

        # 3. Calculate true physical heights by projecting Cartesian points onto the
        # surface normal
        z_proj_bot = np.dot(coords_bot, normal_vec)
        z_proj_top = np.dot(coords_top, normal_vec)

        # 4. Geometrically align the crystalline blocks via Rigid Translation
        z_bot_min, z_bot_max = np.min(z_proj_bot), np.max(z_proj_bot)

        # Shift bottom block to anchor its lowest point at Z_projection = 0
        coords_bot -= z_bot_min * normal_vec

        # Calculate the exact translation vector required for the top layer
        z_top_min = np.min(z_proj_top)
        target_z_start = (z_bot_max - z_bot_min) + interlayer_gap
        shift_vector = (target_z_start - z_top_min) * normal_vec

        coords_top += shift_vector

        # 5. Combine entities
        raw_species = struct_bottom.atomic_species + struct_top.atomic_species
        raw_coords = np.vstack([coords_bot, coords_top])

        # 6. Construct the universally safe orthogonal bounding box for the
        # heterostructure
        z_proj_combined = np.dot(raw_coords, normal_vec)
        content_height = np.max(z_proj_combined) - np.min(z_proj_combined)
        total_c_length = max(content_height + vacuum, vacuum + 5.0)

        # Enforce C-vector orthogonality to avoid bounding box shear in downstream VASP
        # jobs
        final_c_vec = total_c_length * normal_vec
        final_lat = np.array([a_vec, b_vec, final_c_vec])

        # 7. Center or Anchor the slab
        if center_z:
            geo_center = (np.max(z_proj_combined) + np.min(z_proj_combined)) / 2.0
            target_center = total_c_length / 2.0
            raw_coords += (target_center - geo_center) * normal_vec
        else:
            # Shift slightly off the boundary Z=0 to avoid precision issues in
            # visualization
            raw_coords += (0.5 - np.min(z_proj_combined)) * normal_vec

        # 8. Finalize Structure
        final_struct = Structure(
            lattice=final_lat,
            species=raw_species,
            coords=raw_coords,
            pbc=np.logical_and(getattr(struct_bottom, "pbc", True),
                               getattr(struct_top, "pbc", True)),
            coords_are_cartesian=True,
            site_properties=site_properties(
                [
                    (struct_bottom, np.arange(struct_bottom.num_atoms)),
                    (struct_top, np.arange(struct_top.num_atoms)),
                ]
            ),
        )
        final_struct.wrap_positions()

        # Auto-sort elements sequentially from bottom to top for optimized PAW reading
        if hasattr(final_struct, "sort_atoms"):
            final_struct.sort_atoms(by=["z", "element"], in_place=True)

        return final_struct

    @staticmethod
    def _create_supercell_from_matrix(structure: "Structure", p_matrix: np.ndarray) -> "Structure":
        """Function: Populate an integer supercell preserving the legacy return type.

        Args:
            structure: Periodic source Structure.
            p_matrix: Nonsingular integer row-lattice transform.
        Returns:
            Structure: Populated supercell.
        Usage:
            ModelGeometry._create_supercell_from_matrix(structure, np.eye(3, dtype=int))
        """
        return ModelGeometry._create_supercell_from_matrix_with_mapping(structure, p_matrix)[0]

    @staticmethod
    def _create_supercell_from_matrix_with_mapping(
        structure: "Structure", p_matrix: np.ndarray
    ) -> tuple:
        """Function: Populate an integer matrix supercell with determinant-checked site
            multiplicity.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            p_matrix (np.ndarray): Nonsingular integer 3x3 supercell transformation
                acting on row lattice vectors.

        Returns:
            tuple: Structure, source atom indices, and integer source-cell images.
                Cartesian output equals (source fractional + image) @ input lattice.

        Usage:
            result = ModelGeometry._create_supercell_from_matrix_with_mapping(structure, p_matrix)
        """
        raw_matrix = np.asarray(p_matrix, dtype=float)
        if raw_matrix.shape != (3, 3) or not np.all(np.isfinite(raw_matrix)) or not np.allclose(
            raw_matrix, np.rint(raw_matrix), atol=1e-10, rtol=0
        ):
            raise ValueError("Supercell matrices must be integer 3x3 arrays.")
        p_mat = np.rint(raw_matrix).astype(int)
        det_val = float(np.linalg.det(p_mat))
        if abs(det_val) < 1e-5:
            raise ValueError("Transformation matrix P is singular (det = 0).")
        if det_val < 0:
            p_mat[2] = -p_mat[2]
            det_val = -det_val

        old_lat = np.array(structure.lattice_vectors, dtype=float)
        new_lat = p_mat @ old_lat
        inv_p = np.linalg.inv(p_mat)

        # Compute exact bounding box in original lattice integer coordinates from all 8
        # corners
        corners_super = np.array(list(itertools.product([0, 1], repeat=3)), dtype=float)
        corners_orig = corners_super @ p_mat
        min_ijk = np.floor(np.min(corners_orig, axis=0)).astype(int) - 1
        max_ijk = np.ceil(np.max(corners_orig, axis=0)).astype(int) + 1

        rx = np.arange(min_ijk[0], max_ijk[0] + 1)
        ry = np.arange(min_ijk[1], max_ijk[1] + 1)
        rz = np.arange(min_ijk[2], max_ijk[2] + 1)
        gx, gy, gz = np.meshgrid(rx, ry, rz, indexing="ij")
        shifts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        periodic = np.asarray(getattr(structure, "pbc", [True]*3), dtype=bool)
        output_pbc = ~np.any(p_mat[:, ~periodic], axis=1)
        if output_pbc.sum() != periodic.sum():
            raise ValueError("Mixed open and periodic rows cannot represent this periodic subspace")
        prim_frac = np.array(structure.frac_coords, dtype=float) % 1.0
        # Choose finite replicas independently of the site's open coordinates.
        # Restore the unwrapped offsets after enumerating the integer images.
        prim_frac[:, ~periodic] = .5
        prim_species = list(structure.atomic_species)

        eps = 1e-6

        coords_frac_list = []
        species_list = []
        source_indices = []
        for atom_idx, sp in enumerate(prim_species):
            atom_fractional = (prim_frac[atom_idx] + shifts) @ inv_p
            in_box = np.all(
                (atom_fractional >= -eps) & (atom_fractional < 1.0 - eps), axis=-1
            )
            valid_f = atom_fractional[in_box] % 1.0
            for f_pt in valid_f:
                coords_frac_list.append(f_pt)
                species_list.append(sp)
                source_indices.append(atom_idx)

        if not coords_frac_list:
            raise RuntimeError(
                "Supercell creation failed: no atoms mapped into supercell."
            )

        coords_frac_arr = np.array(coords_frac_list, dtype=float)
        # Deduplicate boundary periodic images if any fell within epsilon
        expected_atoms = int(round(det_val)) * len(prim_species)
        if len(coords_frac_arr) > expected_atoms:
            rounded = np.round(coords_frac_arr % 1.0, 5)
            _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
            uniq_idx = np.sort(uniq_idx)
            coords_frac_arr = coords_frac_arr[uniq_idx]
            species_list = [species_list[i] for i in uniq_idx]
            source_indices = [source_indices[i] for i in uniq_idx]
        if len(coords_frac_arr) != expected_atoms:
            raise RuntimeError(
                "Integer supercell population does not match its determinant."
            )
        if not periodic.all():
            offsets = structure.frac_coords[source_indices][:, ~periodic] - .5
            coords_frac_arr += offsets @ inv_p[~periodic]
            coords_frac_arr[:, output_pbc] %= 1.
        cart_coords = coords_frac_arr @ new_lat
        output = Structure(
            new_lat,
            species_list,
            cart_coords,
            coords_are_cartesian=True,
            pbc=output_pbc,
            site_properties=site_properties([(structure, source_indices)]),
        )

        source_indices = np.asarray(source_indices, dtype=int)
        source_image = np.rint(coords_frac_arr @ p_mat - structure.frac_coords[source_indices]).astype(int)
        output._selected_atoms = structure._selected_atoms[source_indices].copy()
        return output, source_indices, source_image
