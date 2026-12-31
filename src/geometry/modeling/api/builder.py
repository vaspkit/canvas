"""Typed structure-generation operations resolved lazily from domain implementations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.geometry.operations.registry import resolve_operation
from canvas.geometry.structures.model import Structure



class StructureBuilder:
    """Preserve existing scientific method signatures and return contracts."""

    @staticmethod
    def create_slab_by_layers(
        structure: "Structure", miller_index, layers: int, vacuum: float,
        layer_tolerance: float = 0.2, termination: float = 0.0,
        from_conventional: bool = True, orthogonalize: bool = True,
    ) -> "Structure":
        """Cut exactly the requested number of physical atomic planes."""
        return resolve_operation("builder.create_slab_by_layers")(
            structure, miller_index, layers, vacuum, layer_tolerance,
            termination, from_conventional, orthogonalize,
        )

    @staticmethod
    def enumerate_surface_roots(
        structure: "Structure", max_root: int = 25, tolerance: float = 1e-8,
    ) -> List[Dict[str, Any]]:
        """List exact in-plane similarity supercells within a finite root bound."""
        return resolve_operation("builder.enumerate_surface_roots")(structure, max_root, tolerance)

    @staticmethod
    def create_root_surface(
        structure: "Structure", root: int, tolerance: float = 1e-8,
    ) -> "Structure":
        """Build one exact surface Root supercell without strain."""
        return resolve_operation("builder.create_root_surface")(structure, root, tolerance)

    @staticmethod
    def from_spacegroup(
        species, basis, spacegroup, cellpar=None, lattice=None, setting=1, primitive=False
    ) -> "Structure":
        """Generate an ordered crystal from symmetry-inequivalent basis sites."""
        return resolve_operation("builder.from_spacegroup")(
            species, basis, spacegroup, cellpar, lattice, setting, primitive
        )

    @staticmethod
    def from_prototype(
        prototype, species, a, c=None, u=None, cubic=False
    ) -> "Structure":
        """Generate a supported ideal crystal prototype without an active source."""
        return resolve_operation("builder.from_prototype")(
            prototype, species, a, c, u, cubic
        )

    @staticmethod
    def reduce_cell(structure: "Structure", method: str = "niggli", eps: float = 1e-5) -> "Structure":
        """Return a lattice-reduced copy without physical strain."""
        return resolve_operation("builder.reduce_cell")(structure, method, eps)

    @staticmethod
    def create_optimal_supercell(
        structure: "Structure", target_size: int, target_shape: str = "sc", search_limit: int = 2
    ) -> "Structure":
        """Search a bounded integer neighborhood at fixed volume multiplier."""
        return resolve_operation("builder.create_optimal_supercell")(
            structure, target_size, target_shape, search_limit
        )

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
            result = StructureBuilder.create_supercell(structure, [2, 1, 1])
        """
        return resolve_operation("builder.create_supercell")(
            structure, scaling_factors, target_mode, use_conventional
        )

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
            result = StructureBuilder.redefine_cell(structure, np.diag([2, 1, 1]))
        """
        return resolve_operation("builder.redefine_cell")(
            structure, transformation_matrix, use_conventional
        )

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
            result = StructureBuilder.apply_strain(structure, 0.01)
        """
        return resolve_operation("builder.apply_strain")(structure, strain)

    @staticmethod
    def add_vacuum(
        structure: "Structure", axis: int, vacuum_size: float, center: bool = False
    ) -> "Structure":
        """Set the exact surface-normal vacuum gap without rescaling atom positions.

        Thickness is the extent of the supplied, contiguous atomic block along
        the normal to the other two lattice vectors. Split blocks must first
        be unwrapped or centered to choose the intended cut.

        Function:
            Set the exact surface-normal vacuum gap without rescaling atom positions.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            axis: Rotation direction or centering axes, as described above.
            vacuum_size: Requested positive surface-normal vacuum gap in angstroms.
            center: Optional pivot or centering flag, as described above.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = StructureBuilder.add_vacuum(structure, 2, 15.0)
        """
        return resolve_operation("builder.add_vacuum")(
            structure, axis, vacuum_size, center
        )

    @staticmethod
    def apply_transformation(
        structure: "Structure", transformation_matrix: np.ndarray
    ) -> "Structure":
        """Replicate an integer lattice quotient while preserving indexed site data.

        Floating arrays with integer values remain accepted. Arbitrary real
        cuts and fractional primitive reductions are rejected explicitly; this
        operation never invokes primitive-cell discovery or merges atoms.

        Function:
            Replicate an integer lattice quotient while preserving indexed site data.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            transformation_matrix: Nonsingular integer 3-by-3 row-basis transformation;
                integer-valued floats are accepted.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = StructureBuilder.apply_transformation(structure, np.eye(3))
        """
        return resolve_operation("builder.apply_transformation")(
            structure, transformation_matrix
        )

    @staticmethod
    def create_slab(
        structure: "Structure",
        miller_index: List[int],
        nlayer: int,
        vacuum: float,
        from_conventional: bool = True,
        orthogonalize: bool = True,
        shiftz: float = 0.0,
        center_slab: bool = False,
    ) -> "Structure":
        """Cleave a surface, set its exact normal vacuum gap, and rigidly align it.

        nlayer counts repetitions of the oriented bulk cell. shiftz is expressed
        in the full slab supercell fractional coordinate. Zero vacuum retains
        the full periodic bulk height. Positive vacuum uses the actual atomic
        extent; orthogonalize controls only the out-of-plane cell tilt.

        Function:
            Cleave a surface, set its exact normal vacuum gap, and rigidly align it.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            miller_index: Three integer Miller indices, not all zero.
            nlayer: Positive number of oriented bulk-cell repetitions.
            vacuum: Nonnegative requested surface-normal vacuum gap in angstroms.
            from_conventional: Whether to standardize a decorated conventional cell
                before cutting.
            orthogonalize: Whether the slab out-of-plane cell vector is made normal to
                its surface.
            shiftz: Termination shift in fractional units of the full slab supercell.
            center_slab: Whether to split the requested vacuum equally above and below
                the atomic block.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = StructureBuilder.create_slab(structure, [0, 0, 1], 3, 15.0)
        """
        return resolve_operation("builder.create_slab")(
            structure,
            miller_index,
            nlayer,
            vacuum,
            from_conventional,
            orthogonalize,
            shiftz,
            center_slab,
        )

    @staticmethod
    def create_terminated_slab(
        structure: "Structure",
        miller_index: List[int],
        repeats: int,
        vacuum: float,
        termination: float = 0.0,
        from_conventional: bool = True,
        orthogonalize: bool = True,
    ) -> "Structure":
        """Build one stoichiometric slab at a periodic termination offset.

        Function:
            Shift the cleavage phase within one oriented bulk-cell repeat.
            Preserve atom counts and indexed properties while adding vacuum
            only after periodic wrapping. Existing slab APIs are unchanged.
        Args:
            structure: Source periodic structure; never mutated.
            miller_index: Three integer Miller indices, not all zero.
            repeats: Positive integer count of oriented bulk-cell repeats.
            vacuum: Nonnegative normal vacuum gap in angstroms.
            termination: Cleavage offset in units of one oriented repeat.
                Values wrap periodically; -0.5 and +0.5 are identical.
            from_conventional: Whether to standardize the decorated input.
            orthogonalize: Whether to remove the out-of-plane cell tilt.
        Returns:
            One independent slab with a small bottom clearance and most
            vacuum above the atomic block.
        Usage:
            slab = StructureBuilder.create_terminated_slab(
                structure, [0, 0, 1], 6, 15.0, termination=0.25
            )
        """
        return resolve_operation("builder.create_terminated_slab")(
            structure,
            miller_index,
            repeats,
            vacuum,
            termination,
            from_conventional,
            orthogonalize,
        )

    @staticmethod
    def create_unique_slabs(
        structure: "Structure",
        miller_index: List[int],
        nlayer: int,
        vacuum: float,
        from_conventional: bool = True,
        orthogonalize: bool = True,
        tol: float = 1e-3,
        deduplicate: bool = True,
    ) -> List[Dict]:
        """Enumerate termination cuts and compare full decorated three-dimensional
        slabs.

        Equivalence includes in-plane lattice isometries, periodic translations
        with the surface normal held fixed; species, positions and site properties map
        bijectively. tol is a fractional layer-grouping tolerance. Errors are
        propagated rather than silently skipping failed terminations.

        Function:
            Enumerate termination cuts and compare full decorated three-dimensional
            slabs.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            miller_index: Three integer Miller indices, not all zero.
            nlayer: Positive number of oriented bulk-cell repetitions.
            vacuum: Nonnegative requested surface-normal vacuum gap in angstroms.
            from_conventional: Whether to standardize a decorated conventional cell
                before cutting.
            orthogonalize: Whether the slab out-of-plane cell vector is made normal to
                its surface.
            tol: Positive fractional tolerance for layer grouping and slab comparison.
        Returns:
            List of dictionaries containing structure, shift, label and num_atoms.
        Usage:
            slabs = StructureBuilder.create_unique_slabs(structure, [0, 0, 1], 3, 15.)
        """
        return resolve_operation("builder.create_unique_slabs")(
            structure,
            miller_index,
            nlayer,
            vacuum,
            from_conventional,
            orthogonalize,
            tol,
            deduplicate,
        )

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
            result = StructureBuilder.orthogonalize(structure)
        """
        return resolve_operation("builder.orthogonalize")(structure)

    @staticmethod
    def _from_parameters_to_matrix(
        a: float, b: float, c: float, alpha: float, beta: float, gamma: float
    ) -> np.ndarray:
        """Construct a validated positive-volume row-vector lattice in angstroms.

        Function:
            Construct a validated positive-volume row-vector lattice in angstroms.
        Args:
            a: Positive first lattice-vector length in angstroms.
            b: Positive second lattice-vector length in angstroms.
            c: Positive third lattice-vector length in angstroms.
            alpha: Angle between the second and third lattice rows in degrees.
            beta: Angle between the first and third lattice rows in degrees.
            gamma: Angle between the first and second lattice rows in degrees.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            cell = StructureBuilder._from_parameters_to_matrix(3, 4, 5, 90, 90, 90)
        """
        return resolve_operation("builder._from_parameters_to_matrix")(
            a, b, c, alpha, beta, gamma
        )

    @staticmethod
    def _get_transformation_matrix(
        miller_index: List[int], nlayers: int, find_orthogonal: bool = True
    ) -> np.ndarray:
        """Construct integer surface vectors without primitive-cell searches.

        Function:
            Construct integer surface vectors without primitive-cell searches.
        Args:
            miller_index: Three integer Miller indices, not all zero.
            nlayers: Positive number of oriented bulk-cell repetitions.
            find_orthogonal: Whether to request an orthogonal integer-index surface
                construction.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            matrix = StructureBuilder._get_transformation_matrix([1, 1, 0], 2)
        """
        return resolve_operation("builder._get_transformation_matrix")(
            miller_index, nlayers, find_orthogonal
        )

    @staticmethod
    def _working_structure(structure, conventional=False):
        """Validate and copy a structure; optionally construct its conventional cell.

        Function:
            Validate and copy a structure; optionally construct its conventional cell.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            conventional: Whether to standardize to a conventional cell without
                idealizing positions.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            copy = StructureBuilder._working_structure(structure)
        """
        return resolve_operation("builder._working_structure")(structure, conventional)

    @staticmethod
    def _rotate_properties(structure, rotation):
        """Rotate recognized Cartesian vector and tensor site properties.

        Function:
            Rotate recognized Cartesian vector and tensor site properties.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            rotation: Row-vector Cartesian transformation matrix.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            StructureBuilder._rotate_properties(structure, np.eye(3))
        """
        return resolve_operation("builder._rotate_properties")(structure, rotation)

    @staticmethod
    def _bezout(first, second):
        """Return a positive gcd and signed Bezout coefficients for two integers.

        Function:
            Return a positive gcd and signed Bezout coefficients for two integers.
        Args:
            first: First integer or slab input for the operation described above.
            second: Second integer or slab input for the operation described above.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            divisor, x, y = StructureBuilder._bezout(2, 3)
        """
        return resolve_operation("builder._bezout")(first, second)

    @staticmethod
    def _equivalent_slabs(first, second, tolerance):
        """Test species-preserving slab isometries with a full positional bijection.

        Function:
            Test species-preserving slab isometries with a full positional bijection.
        Args:
            first: First integer or slab input for the operation described above.
            second: Second integer or slab input for the operation described above.
            tolerance: Nonnegative Cartesian distance tolerance in angstroms.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            same = StructureBuilder._equivalent_slabs(first, second, 1e-3)
        """
        return resolve_operation("builder._equivalent_slabs")(first, second, tolerance)


