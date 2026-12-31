"""Scientific slab layers operations."""

from __future__ import annotations
import copy
from collections import Counter
from typing import List
import numpy as np
from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.structures.model import Structure


class Slab(ModelGeometry):
    """Scientific slab layers operations."""

    @staticmethod
    def create_slab_by_layers(
        structure: "Structure",
        miller_index: List[int],
        layers: int,
        vacuum: float,
        layer_tolerance: float = 0.2,
        termination: float = 0.0,
        from_conventional: bool = True,
        orthogonalize: bool = True,
    ) -> "Structure":
        """Retain exactly ``layers`` complete atomic planes along the Miller normal.

        Plane groups have a maximum Cartesian height span of layer_tolerance.
        Group the periodic repeat across its largest intersite normal gap so a
        plane split over the cell boundary remains complete. Termination is a
        periodic cleavage phase in one oriented repeat; the first plane center
        at or above that phase starts the slab. Cuts may change stoichiometry.

        Positive vacuum is the normal cell height minus the atomic extent.
        A bottom clearance of min(0.5, vacuum * 0.1) keeps atoms off the cell
        face while preserving that exact gap, matching terminated-slab previews.
        Zero vacuum retains the bulk cleavage interval: cell boundaries lie
        midway between the outer retained plane extents and their neighboring
        excluded planes. This keeps periodic sites distinct, including a
        single plane. effective_vacuum records the resulting normal closure
        gap; vacuum_policy distinguishes bulk cleavage from an exact gap.
        """
        if (
            isinstance(layers, (bool, np.bool_))
            or not isinstance(layers, (int, np.integer))
            or layers <= 0
        ):
            raise ValueError("layers must be a positive integer.")
        for name, value, positive in (
            ("vacuum", vacuum, False),
            ("layer_tolerance", layer_tolerance, True),
            ("termination", termination, None),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or (positive is True and value <= 0)
                or (positive is False and value < 0)
            ):
                raise ValueError(f"{name} must be finite with a valid range.")
        matrix = CellGeometry._get_transformation_matrix(
            miller_index, 1, orthogonalize
        )
        bulk = CellGeometry._working_structure(structure, from_conventional)
        if not bulk.num_atoms:
            raise ValueError("Slab generation requires at least one atom.")
        if np.linalg.det(bulk.lattice_vectors) < 0:
            matrix[0] *= -1
        oriented = CellGeometry.apply_transformation(bulk, matrix)
        cell = oriented.lattice_vectors.copy()
        normal = np.cross(cell[0], cell[1])
        normal /= np.linalg.norm(normal)
        height = float(cell[2] @ normal)
        fractional = oriented.frac_coords % 1.0
        heights = fractional[:, 2] * height
        order = np.argsort(heights, kind="stable")
        gaps = np.diff(np.r_[heights[order], heights[order[0]] + height])
        start = (int(np.argmax(gaps)) + 1) % len(order)
        order = np.roll(order, -start)
        unwrapped = heights[order].copy()
        unwrapped[unwrapped < unwrapped[0] - 1e-10] += height
        groups = []
        for index, z in zip(order, unwrapped):
            if not groups or z - groups[-1][0][1] > layer_tolerance + 1e-10:
                groups.append([])
            groups[-1].append((index, z))

        planes = []
        for group in groups:
            indices = np.array([item[0] for item in group], dtype=int)
            z = np.array([item[1] for item in group])
            center = float(z.mean())
            image = np.floor(center / height)
            phase_height = center - image * height
            if abs(phase_height - height) < 1e-9 or abs(phase_height) < 1e-9:
                image = round(center / height)
                phase_height = 0.0
            images = np.rint((z - heights[indices]) / height) - image
            positions = fractional[indices] @ cell + images[:, None] * cell[2]
            planes.append((phase_height, indices, positions))
        planes.sort(key=lambda plane: plane[0])
        phase = float(termination) % 1.0
        first = next(
            (i for i, plane in enumerate(planes) if plane[0] >= phase * height - 1e-9),
            len(planes),
        )
        selected_indices, positions, layer_counts = [], [], []
        for number in range(int(layers)):
            cycle, plane_index = divmod(first + number, len(planes))
            _, indices, plane_positions = planes[plane_index]
            selected_indices.extend(indices)
            positions.extend(plane_positions + cycle * cell[2])
            layer_counts.append(len(indices))
        selected_indices = np.asarray(selected_indices, dtype=int)
        positions = np.asarray(positions)
        projection = positions @ normal
        thickness = float(np.ptp(projection))
        new_height = thickness + float(vacuum)
        lower_cut = float(projection.min()) - min(0.5, float(vacuum) * 0.1)
        if vacuum == 0:
            previous_cycle, previous_index = divmod(first - 1, len(planes))
            next_cycle, next_index = divmod(first + int(layers), len(planes))
            previous_top = float(
                np.max(planes[previous_index][2] @ normal) + previous_cycle * height
            )
            next_bottom = float(
                np.min(planes[next_index][2] @ normal) + next_cycle * height
            )
            lower_cut = (previous_top + projection.min()) / 2
            upper_cut = (projection.max() + next_bottom) / 2
            new_height = float(upper_cut - lower_cut)
        tangent = np.zeros(3) if orthogonalize else cell[2] - height * normal
        cell[2] = tangent + new_height * normal
        positions -= lower_cut * normal
        x_axis = cell[0] / np.linalg.norm(cell[0])
        rotation = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
        slab = Structure(
            cell @ rotation,
            [oriented.atomic_species[i] for i in selected_indices],
            positions @ rotation,
            coords_are_cartesian=True,
            site_properties={
                key: value[selected_indices].copy()
                for key, value in oriented.site_properties.items()
            },
            comment=oriented.comment,
            pbc=getattr(oriented, "pbc", True),
        )
        slab._selected_atoms = oriented.selected_atoms[selected_indices].copy()
        slab.history = copy.deepcopy(getattr(oriented, "history", []))
        CellGeometry._rotate_properties(slab, rotation)
        # Only lateral wrapping is needed; preserve the contiguous normal block.
        fractional = slab.frac_coords
        fractional[:, :2] %= 1.0
        slab.frac_coords = fractional
        composition = Counter(slab.atomic_species)
        bulk_composition = Counter(bulk.atomic_species)
        stoichiometric = all(
            composition[symbol] * bulk.num_atoms == count * slab.num_atoms
            for symbol, count in bulk_composition.items()
        )
        slab.record_history(
            "create_slab_by_layers",
            {
                "miller_index": list(map(int, miller_index)),
                "layers": int(layers),
                "vacuum": float(vacuum),
                "layer_tolerance": float(layer_tolerance),
                "termination": phase,
                "from_conventional": from_conventional,
                "orthogonalize": orthogonalize,
                "layer_counts": layer_counts,
                "composition": dict(composition),
                "stoichiometric": stoichiometric,
                "effective_vacuum": new_height - thickness,
                "bottom_clearance": float(projection.min() - lower_cut),
                "vacuum_policy": "bulk_cleavage" if vacuum == 0 else "exact_atomic_gap",
            },
        )
        return slab
