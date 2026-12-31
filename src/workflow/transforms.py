"""Explicit structure edits retaining stable atom identity and provenance."""

from copy import deepcopy

import numpy as np

from canvas.constants import ATOMIC_NUMBER_MAP
from canvas.core.builder import StructureBuilder
from canvas.core.selector import AtomSelector
from canvas.workflow.artifacts import clone_structure
from canvas.workflow.edits import record_edit

OPERATIONS = {
    "analyze",
    "materials_profile",
    "make_supercell",
    "remove_atoms",
    "replace_species",
    "apply_strain",
    "set_constraints",
    "translate",
    "select_candidates",
    "filter_candidates",
    "collect_structures",
}
PARAMETERS = {
    "analyze": {"tool", "payload"},
    "materials_profile": set(),
    "make_supercell": {"supercell_matrix"},
    "remove_atoms": {
        "select_atoms",
        "select_species",
        "select_x_range",
        "select_y_range",
        "select_z_range",
    },
    "replace_species": {
        "select_atoms",
        "select_species",
        "select_x_range",
        "select_y_range",
        "select_z_range",
        "element",
    },
    "apply_strain": {"strain_tensor", "affine_positions"},
    "set_constraints": {
        "select_atoms",
        "select_species",
        "select_x_range",
        "select_y_range",
        "select_z_range",
        "free_axes",
    },
    "translate": {"translation"},
    "select_candidates": {"count"},
    "collect_structures": set(),
}


def validate_transform(operation, parameters):
    """Reject unsupported edits and accidental parameter spelling errors."""
    if operation == "filter_candidates":
        from canvas.workflow.candidates import validate_filter

        validate_filter(parameters)
        return
    if operation not in OPERATIONS:
        raise ValueError(f"Unknown structure operation: {operation}")
    if set(parameters) - PARAMETERS[operation]:
        raise ValueError(
            f"Unknown {operation} parameters: {set(parameters) - PARAMETERS[operation]}"
        )
    if operation == "analyze":
        from canvas.analysis_tools import tools

        if (not isinstance(parameters.get("tool"), str)
                or parameters["tool"] not in tools()
                or not isinstance(parameters.get("payload", {}), dict)):
            raise ValueError("Specify a registered analysis tool and a payload")
        return
    required = {
        "make_supercell": "supercell_matrix",
        "replace_species": "element",
        "apply_strain": "strain_tensor",
        "set_constraints": "free_axes",
        "translate": "translation",
        "select_candidates": "count",
    }
    if operation in required and required[operation] not in parameters:
        raise ValueError(f"{operation} requires {required[operation]}")
    if operation in ("remove_atoms", "replace_species", "set_constraints"):
        if not any(key.startswith("select_") for key in parameters):
            raise ValueError(f"{operation} requires an explicit atom selector")
    if operation == "make_supercell":
        matrix = np.asarray(parameters["supercell_matrix"])
        if (
            matrix.shape not in ((3,), (3, 3))
            or not np.issubdtype(matrix.dtype, np.number)
            or not np.isfinite(matrix).all()
            or not np.equal(matrix, np.rint(matrix)).all()
        ):
            raise ValueError(
                "Supercell matrix must be an integer 3-vector or 3x3 matrix"
            )
        if abs(np.linalg.det(np.diag(matrix) if matrix.ndim == 1 else matrix)) < 0.5:
            raise ValueError("Supercell matrix must be nonsingular")
    if (
        operation == "replace_species"
        and parameters["element"] not in ATOMIC_NUMBER_MAP
    ):
        raise ValueError("Unknown replacement element")
    if operation == "set_constraints":
        axes = parameters["free_axes"]
        if not isinstance(axes, str) or set(axes) - set("xyz"):
            raise ValueError("free_axes must contain only x, y, z")
    if operation == "select_candidates":
        if type(parameters["count"]) is not int or parameters["count"] < 1:
            raise ValueError("Candidate count must be a positive integer")
    if operation == "translate":
        value = np.asarray(parameters["translation"], dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("translation must be a finite Cartesian 3-vector")
    if operation == "apply_strain":
        value = np.asarray(parameters["strain_tensor"], dtype=float)
        if (
            value.shape != (3, 3)
            or not np.isfinite(value).all()
            or not np.allclose(value, value.T)
            or np.linalg.det(np.eye(3) + value) <= 0
        ):
            raise ValueError(
                "Strain must be finite, symmetric and orientation-preserving"
            )
        if type(parameters.get("affine_positions", True)) is not bool:
            raise ValueError("affine_positions must be boolean")


def transform(operation, inputs, parameters):
    """Return new structures and mappings without modifying an upstream value."""
    validate_transform(operation, parameters)
    if operation == "analyze":
        from canvas.analysis_tools import analyze

        payload = parameters.get("payload", {})
        if inputs.keys() & payload.keys():
            raise ValueError("Analysis inputs must not shadow inline fields")
        return {"result": analyze(parameters["tool"], {**payload, **inputs})["result"]}
    if operation == "materials_profile":
        from canvas.workflow.properties import materials_profile

        return {"profile": materials_profile(**inputs)}
    if operation == "filter_candidates":
        from canvas.workflow.candidates import filter_candidates

        return filter_candidates(inputs["candidates"], parameters)
    if operation == "collect_structures":
        structures = []
        for name, value in inputs.items():
            structure = clone_structure(value)
            old_id = structure.info.get("workflow_candidate_id")
            if old_id is not None:
                structure.info["workflow_candidate_parent_id"] = old_id
            structure.info["workflow_candidate_id"] = name
            structures.append(structure)
        if not structures:
            raise ValueError("collect_structures requires at least one input")
        return {"structures": structures}
    if operation == "select_candidates":
        count = parameters["count"]
        if type(count) is not int or count < 1:
            raise ValueError("Candidate count must be a positive integer")
        candidates = inputs["candidates"]
        if not isinstance(candidates, list) or not all(
            hasattr(item, "lattice") for item in candidates
        ):
            raise TypeError("select_candidates requires a structure collection")
        # Crystor publishes candidates in ranked order. No implicit re-ranking
        # is performed using possibly incomparable energies or compositions.
        return {"structures": [clone_structure(item) for item in candidates[:count]]}
    structure = clone_structure(inputs["structure"])
    original_ids = structure._site_properties["workflow_atom_id"].copy()
    velocities = getattr(structure, "velocities", None)
    mapping = {"parent_atom_ids": original_ids.tolist()}
    if operation == "make_supercell":
        matrix = np.asarray(parameters["supercell_matrix"])
        if (
            matrix.shape not in ((3,), (3, 3))
            or not np.isfinite(matrix).all()
            or not np.equal(matrix, np.rint(matrix)).all()
        ):
            raise ValueError("Supercell matrix must be integer 3-vector or 3x3 matrix")
        if matrix.shape == (3,):
            matrix = np.diag(matrix)
        periodic = np.array(structure.pbc)
        if (
            np.any(matrix[np.ix_(periodic, ~periodic)])
            or np.any(matrix[np.ix_(~periodic, periodic)])
            or not np.array_equal(
                matrix[np.ix_(~periodic, ~periodic)],
                np.eye(np.sum(~periodic), dtype=int),
            )
        ):
            raise ValueError("Supercell transformations must preserve nonperiodic axes")
        parent = structure
        structure, indices, shifts = StructureBuilder.make_supercell(parent, matrix)
        # The native builder wraps fractional coordinates in every direction.
        # Workflow edits must retain absolute coordinates along vacuum axes.
        structure.frac_coords[:, ~periodic] = parent.frac_coords[indices][:, ~periodic]
        structure.selective_mask = parent.selective_mask[indices].copy()
        structure.info = deepcopy(parent.info)
        for name, value in parent._site_properties.items():
            if name != "workflow_atom_id":
                structure.add_site_property(name, value[indices].copy())
        structure.add_site_property(
            "workflow_atom_id",
            np.array(
                [f"{original_ids[index]}/image_{i}" for i, index in enumerate(indices)]
            ),
        )
        if velocities is not None:
            structure.velocities = velocities[indices].copy()
        mapping.update(
            parent_indices=indices,
            translations_angstrom=shifts,
            supercell_matrix=matrix,
        )
    elif operation in ("remove_atoms", "replace_species", "set_constraints"):
        selector = {
            key: value for key, value in parameters.items() if key.startswith("select_")
        }
        groups = AtomSelector.resolve_groups(structure, selector)
        if len(groups) != 1 or not len(groups[0]):
            raise ValueError("Structure editing requires one nonempty selection group")
        indices = groups[0].indices
        mapping["selected_atom_ids"] = original_ids[indices].tolist()
        if operation == "remove_atoms":
            keep = np.ones(structure.num_atoms, dtype=bool)
            keep[indices] = False
            if not keep.any():
                raise ValueError("Cannot delete every atom")
            structure.frac_coords = structure.frac_coords[keep].copy()
            structure.elements = [
                s for i, s in enumerate(structure.elements) if keep[i]
            ]
            structure.selective_mask = structure.selective_mask[keep].copy()
            structure._site_properties = {
                k: v[keep].copy() for k, v in structure._site_properties.items()
            }
            if velocities is not None:
                structure.velocities = velocities[keep].copy()
            mapping["parent_indices"] = np.flatnonzero(keep)
        elif operation == "replace_species":
            element = parameters["element"]
            if element not in ATOMIC_NUMBER_MAP:
                raise ValueError(f"Unknown replacement element: {element}")
            if velocities is not None:
                raise ValueError(
                    "Clear velocities before replacing species; "
                    "thermal state must be explicitly reinitialized"
                )
            for index in indices:
                structure.elements[index] = element
        else:
            axes = parameters["free_axes"]
            if not isinstance(axes, str) or set(axes) - set("xyz"):
                raise ValueError("free_axes must contain only x, y, z")
            structure.selective_mask[indices] = [a in axes for a in "xyz"]
    elif operation == "apply_strain":
        strain = np.asarray(parameters["strain_tensor"], dtype=float)
        if (
            strain.shape != (3, 3)
            or not np.isfinite(strain).all()
            or not np.allclose(strain, strain.T)
        ):
            raise ValueError("strain_tensor must be finite, symmetric and 3x3")
        deformation = np.eye(3) + strain
        if np.linalg.det(deformation) <= 0:
            raise ValueError("Strain must preserve positive cell orientation")
        coordinates = structure.cartesian_coords.copy()
        structure.lattice = structure.lattice @ deformation
        if not parameters.get("affine_positions", True):
            structure.cartesian_coords = coordinates
        if velocities is not None:
            raise ValueError("Clear velocities before applying strain")
    elif operation == "translate":
        translation = np.asarray(parameters["translation"], dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(
                "translation must be a finite Cartesian 3-vector in Angstrom"
            )
        structure.cartesian_coords = structure.cartesian_coords + translation
    structure.atom_counts = None
    structure._reciprocal_lattice = None
    parent_values = {
        key: structure.info.pop(key)
        for key in (
            "energy",
            "energy_per_atom",
            "enthalpy",
            "enthalpy_per_atom",
            "forces",
            "stress",
            "relative_energy_mev",
        )
        if key in structure.info
    }
    if parent_values:
        structure.info["workflow_parent_observables"] = parent_values
    record_edit(inputs["structure"], structure, operation, parameters, mapping)
    structure.info["workflow_edit"] = operation
    return {"structure": structure, "atom_mapping": mapping}
