"""Scientific implementation for modeling: supercell; no HTTP or workspace state."""

from __future__ import annotations

from typing import Any, Dict, List, Union

import numpy as np

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.structures.model import Structure


class SupercellTransforms(ModelGeometry):
    """Scientific transforms responsibilities for supercell."""

    @staticmethod
    def create_supercell(
        structure: "Structure",
        scaling_factors: Union[List[int], List[float], int] = None,
        target_mode: str = "factors",  # 'factors', 'length', 'isotropic'
        use_conventional: bool = False,
    ) -> "Structure":
        """Build an integer supercell with validated factor or target-length modes.

        Function:
            Build an integer supercell with validated factor or target-length modes.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            scaling_factors: Positive integer repeat factors or positive target lengths
                in angstroms.
            target_mode: One of factors, length or isotropic.
            use_conventional: Whether to construct a decorated conventional cell first.
        Returns:
            Legacy builders clear fixed_atoms and the selection mask. Use
            apply_transformation for an integer matrix retaining these fields.
        Usage:
            result = Supercell.create_supercell(structure, [2, 1, 1])
        """
        work = CellGeometry._working_structure(structure, use_conventional)
        mode = str(target_mode).lower()
        values = np.asarray([1, 1, 1] if scaling_factors is None else scaling_factors)
        if values.dtype.kind == "b":
            raise ValueError("Scaling factors must be numerical, not boolean.")
        values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(
                "Scaling factors or target lengths must be finite and positive."
            )
        if mode == "factors":
            if values.ndim == 0:
                values = np.repeat(values, 3)
            if values.shape != (3,) or not np.all(values == np.rint(values)):
                raise ValueError(
                    "factors requires three positive integers or one integer."
                )
            factors = values.astype(int)
        elif mode in ("length", "isotropic"):
            if mode == "isotropic":
                if values.size not in (1, 3):
                    raise ValueError(
                        "isotropic requires one target length or a triple."
                    )
                values = np.repeat(values.reshape(-1)[0], 3)
            if values.shape != (3,):
                raise ValueError("length requires three positive target lengths.")
            factors = np.maximum(1, np.rint(values / work.lattice_lengths)).astype(int)
        else:
            raise ValueError("target_mode must be factors, length or isotropic.")
        result = CellGeometry.apply_transformation(work, np.diag(factors))
        # Keep the documented index-state reset of the legacy supercell facade.
        result.fixed_atoms = None
        result._selected_atoms = np.zeros(result.num_atoms, dtype=bool)
        result.record_history(
            "create_supercell",
            {
                "scaling_factors": scaling_factors,
                "target_mode": target_mode,
                "use_conventional": use_conventional,
            },
        )
        return result


    @staticmethod
    def redefine_cell(
        structure: "Structure",
        transformation_matrix: Union[List[List[float]], np.ndarray],
        use_conventional: bool = False,
    ) -> "Structure":
        """Redefine a periodic cell using a nonsingular integer lattice matrix.

        Function:
            Redefine a periodic cell using a nonsingular integer lattice matrix.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            transformation_matrix: Nonsingular integer 3-by-3 row-basis transformation;
                integer-valued floats are accepted.
            use_conventional: Whether to construct a decorated conventional cell first.
        Returns:
            Legacy builders clear fixed_atoms and the selection mask. Use
            apply_transformation for an integer matrix retaining these fields.
        Usage:
            result = Supercell.redefine_cell(structure, np.diag([2, 1, 1]))
        """
        work = CellGeometry._working_structure(structure, use_conventional)
        result = CellGeometry.apply_transformation(work, transformation_matrix)
        result.fixed_atoms = None
        result._selected_atoms = np.zeros(result.num_atoms, dtype=bool)
        result.record_history(
            "redefine_cell",
            {
                "transformation_matrix": np.asarray(transformation_matrix).tolist(),
                "use_conventional": use_conventional,
            },
        )
        return result


    @staticmethod
    def apply_strain(
        structure: "Structure", strain: Union[float, List[float], np.ndarray]
    ) -> "Structure":
        """Apply Cartesian deformation consistently to lattice rows and positions.

        Six-component strain uses engineering shear in Voigt order xx, yy, zz,
        yz, xz, xy. Existing velocities and other site data are carried unchanged.

        Function:
            Apply Cartesian deformation consistently to lattice rows and positions.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            strain: Scalar, three axial strains, six engineering-Voigt components, or a
                full 3-by-3 tensor.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = Supercell.apply_strain(structure, 0.01)
        """
        target = CellGeometry._working_structure(structure, False)
        values = np.asarray(strain, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Strain must be finite.")
        if values.shape == ():
            tensor = np.eye(3) * values
        elif values.shape == (3,):
            tensor = np.diag(values)
        elif values.shape == (6,):
            tensor = np.array(
                [
                    [values[0], values[5] / 2, values[4] / 2],
                    [values[5] / 2, values[1], values[3] / 2],
                    [values[4] / 2, values[3] / 2, values[2]],
                ]
            )
        elif values.shape == (3, 3):
            tensor = values
        else:
            raise ValueError("Strain must be scalar, length 3/6, or a 3-by-3 tensor.")
        deformation = np.eye(3) + tensor
        if np.linalg.det(deformation) <= 0 or np.linalg.matrix_rank(deformation) != 3:
            raise ValueError(
                "Strain must preserve a nonsingular, orientation-preserving cell."
            )
        original_cart = target.cart_coords
        # Both lattice rows and Cartesian rows transform on the right by F.T.
        target.lattice_vectors = target.lattice_vectors @ deformation.T
        target.cart_coords = original_cart @ deformation.T
        target._reciprocal_lattice = None
        target.wrap_positions()
        target.record_history("apply_strain", {"strain": strain})
        return target


    @staticmethod
    def orthogonalize(structure: "Structure") -> "Structure":
        """Rigidly orient a along x and b in xy while preserving the lattice metric.

        This canonical orientation preserves the inter-vector angles; it does
        not impose an artificial rectangular cell on a triclinic crystal.

        Function:
            Rigidly orient a along x and b in xy while preserving the lattice metric.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = Supercell.orthogonalize(structure)
        """
        target = CellGeometry._working_structure(structure, False)
        cell = target.lattice_vectors
        canonical = np.linalg.cholesky(cell @ cell.T)
        if np.linalg.det(cell) < 0:
            canonical[:, 2] *= -1
        rotation = np.linalg.solve(cell, canonical)
        fractional = target.frac_coords
        target.lattice_vectors = canonical
        target.cart_coords = fractional @ canonical
        CellGeometry._rotate_properties(target, rotation)
        target._reciprocal_lattice = None
        target.wrap_positions()
        target.sort_atoms(by="element", in_place=True)
        target.record_history("orthogonalize", {})
        return target

