"""Scientific adsorption sites operations."""

from __future__ import annotations
import warnings
from typing import Any, Dict, List, Optional, Union
import numpy as np
import spglib
from scipy.optimize import linear_sum_assignment
from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.lattice_matching import _reduce
from canvas.geometry.geometry.periodic_geometry import minimum_image
from canvas.geometry.geometry.site_properties import site_properties
from canvas.geometry.geometry.surface_selection import SELECTION_OPTIONS, identify_surface_sites
from canvas.geometry.structures.model import Structure
from .geometry import Adsorption as AdsorptionGeometry, _own_image_clash, _rotated_guest
from .shared import _geometry, _orientations, _scalar


def _top_slab_symmetry(structure, symprec):
    """Cartesian-affine symmetries of the full slab preserving its +normal side."""
    lattice = structure.lattice_vectors
    inverse = np.linalg.inv(lattice)
    planar = lattice[:2, :2]
    planar_inverse = np.linalg.inv(planar)
    rotations, translations, cartesian = [np.eye(2)], [np.zeros(2)], [np.eye(3)]
    data = spglib.get_symmetry(structure.get_spglib_cell(), symprec=symprec)
    if data is not None:
        for rotation, translation in zip(data['rotations'], data['translations']):
            transform = inverse @ rotation.T @ lattice
            shift = translation.copy()
            shift[2] -= np.rint(shift[2])
            shift = shift @ lattice
            if (not np.allclose(transform[:, 2], [0., 0., 1.], atol=1e-8, rtol=0)
                    or abs(shift[2]) > symprec):
                continue
            rotations.append((planar @ transform[:2, :2] @ planar_inverse).T)
            translations.append(shift[:2] @ planar_inverse)
            cartesian.append(transform)
    return dict(rotations=np.array(rotations), translations=np.array(translations),
                cartesian=np.array(cartesian))



def _molecule_preserving_symmetry(operations, guest, centered, frame, tolerance):
    """Keep operations mapping the anchored, oriented finite molecule to itself."""
    positions = centered @ frame.T
    species = np.array(guest.atomic_species)
    keep = []
    for index, transform in enumerate(operations['cartesian']):
        moved = positions @ transform
        equivalent = True
        for symbol in np.unique(species):
            block = species == symbol
            distances = np.linalg.norm(moved[block, None] - positions[None, block], axis=-1)
            left, right = linear_sum_assignment(distances)
            if np.any(distances[left, right] > tolerance):
                equivalent = False
                break
        if equivalent:
            keep.append(index)
    return {key: value[keep] for key, value in operations.items()}



class Adsorption(AdsorptionGeometry):
    """Scientific adsorption sites operations."""

    @staticmethod
    def identify_surface_sites(
        structure: Structure,
        surface_selection: str = 'height',
        surface_side: str = 'top',
        surface_layers=None,
        layer_tolerance: float = 0.2,
        surface_z_tol: float = 0.5,
        reference_bulk=None,
        neighbor_scale: float = 1.2,
        undercoord_threshold: float = 0.1,
    ) -> Dict[str, Any]:
        """Return exposed indices and per-atom layer/coordination diagnostics.

        Layers are one-based from the selected face. Undercoordination requires
        a bulk reference with unambiguous species/radial-shell correspondence;
        counts include 2D slab images and 3D bulk images. Neighbor enumeration
        is limited to 2000000 pair images. Geometry and selection remain intact.
        """
        return identify_surface_sites(
            structure, surface_selection, surface_side, surface_layers,
            layer_tolerance, surface_z_tol, reference_bulk, neighbor_scale,
            undercoord_threshold,
        )


    @classmethod
    def find_adsorption_sites(
        cls,
        structure: Structure,
        adsorbate: Union[str, Structure] = "X",
        height: float = 1.8,
        anchor_index: int = 0,
        orientations: Optional[List[List[float]]] = None,
        target_sites: Optional[List[str]] = None,
        symprec: float = 1e-3,
        method: str = "surface",
        site_tolerance: float = 0.1,
        min_surface_dist: float = 0.8,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Function: Enumerate periodic surface sites and place anchor-selected
            molecular orientations.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            adsorbate (Union[str, Structure]): Element symbol, built-in molecule
                name, or explicit molecular Structure.
            height (float): Adsorption distance in Angstroms above the reference surface
                along its normal.
            anchor_index (int): Molecular anchor convention: zero selects the centroid;
                positive indices are one-based atoms.
            orientations (Optional[List[List[float]]]): Sequence of [x, y, z] Euler
                rotations in degrees in the original Cartesian frame.
            target_sites (Optional[List[str]]): Optional subset of ontop, bridge, and
                hollow site classes.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.
            method (str): surface or slab symmetry constrained by the full substrate
                and selected top side, or none to disable symmetry reduction.
            site_tolerance (float): Cartesian periodic site-deduplication tolerance in
                Angstroms.
            min_surface_dist (float): Minimum distance in Angstroms to substrate atoms
                and nonzero in-plane images of the adsorbate; zero disables rejection.
            kwargs (Any): Supported geometric options: dedup_tol, coord_tol,
                surface_z_tol and edge_ratio_max, plus identify_surface_sites selection
                parameters. New selection options use local surface heights and a
                proper side frame for molecular geometry and Cartesian properties.
                Unknown options raise ValueError.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = Adsorption.find_adsorption_sites(structure, adsorbate, height,
                anchor_index, orientations, target_sites, symprec, method,
                site_tolerance, min_surface_dist)
        """
        height = _scalar(height, 'height')
        min_surface_dist = _scalar(min_surface_dist, 'min_surface_dist')
        symprec = _scalar(symprec, 'symprec', positive=True)
        site_tolerance = _scalar(site_tolerance, 'site_tolerance', positive=True)
        if method not in ('surface', 'slab', 'none'):
            raise ValueError('method must be surface, slab or none.')
        allowed_options = {'dedup_tol', 'coord_tol', 'edge_ratio_max'} | SELECTION_OPTIONS
        if set(kwargs) - allowed_options:
            raise ValueError('Unsupported adsorption option: ' + ', '.join(sorted(set(kwargs) - allowed_options)))
        for key in {'dedup_tol', 'coord_tol', 'surface_z_tol', 'edge_ratio_max'} & set(kwargs):
            _scalar(kwargs[key], key, minimum=1.0 if key == 'edge_ratio_max' else 0.0,
                    positive=key in ('dedup_tol', 'coord_tol'))
        # surface_z_tol predates selection: by itself it retains legacy docking.
        new_selection = bool(set(kwargs) & (SELECTION_OPTIONS - {'surface_z_tol'}))
        selection = cls.identify_surface_sites(
            structure, **{key: value for key, value in kwargs.items() if key in SELECTION_OPTIONS}
        ) if new_selection else None
        if target_sites is not None and (isinstance(target_sites, str)
                or any(x not in ('ontop', 'bridge', 'hollow') for x in target_sites)):
            raise ValueError('target_sites must contain ontop, bridge or hollow.')
        _geometry(structure, 'slab')
        if isinstance(adsorbate, str):
            import periodictable

            try:
                periodictable.elements.symbol(adsorbate)
                symbols, positions = [adsorbate], [[0.0, 0.0, 0.0]]
            except ValueError:
                try:
                    from .molecules import molecule

                    symbols, positions = molecule(adsorbate)
                except (ImportError, KeyError) as error:
                    raise ValueError(
                        f"Molecular geometry for {adsorbate!r} is unavailable; "
                        "pass an explicit Structure."
                    ) from error
            adsorbate_struct = Structure(
                np.eye(3) * 30.0, symbols, positions, coords_are_cartesian=True
            )
            is_single_atom = len(symbols) == 1
        else:
            adsorbate_struct = adsorbate
            is_single_atom = adsorbate.num_atoms == 1

        _geometry(adsorbate_struct, 'adsorbate')
        orientations = _orientations([[0.0, 0.0, 0.0]] if orientations is None else orientations)

        if (
            not isinstance(anchor_index, (int, np.integer))
            or isinstance(anchor_index, (bool, np.bool_))
            or not 0 <= anchor_index <= adsorbate_struct.num_atoms
        ):
            raise ValueError(
                "Anchor index must be zero or a valid one-based atom index."
            )

        if not orientations or target_sites == []:
            return []

        # Geometry is evaluated in a surface frame; output stays in the input frame.
        lattice = structure.lattice_vectors
        normal = np.cross(lattice[0], lattice[1])
        normal /= np.linalg.norm(normal)
        surface_frame = np.eye(3)
        surface_structure = structure
        if new_selection and selection['surface_side'] == 'bottom':
            normal = -normal
        if new_selection or not np.array_equal(normal, [0.0, 0.0, 1.0]):
            tangent = lattice[0] / np.linalg.norm(lattice[0])
            surface_frame = np.vstack([tangent, np.cross(normal, tangent), normal])
            surface_structure = Structure(
                lattice @ surface_frame.T,
                structure.atomic_species,
                structure.cart_coords @ surface_frame.T,
                coords_are_cartesian=True,
            )

        dedup_tol = kwargs.get("dedup_tol", site_tolerance)
        cell_xy = surface_structure.lattice_vectors[:2, :2]

        if "coord_tol" not in kwargs:
            reduced_cell, _ = _reduce(cell_xy, np.eye(2, dtype=int))
            avg_lat = np.mean(np.linalg.norm(reduced_cell, axis=1))
            coord_tol = max(0.15, avg_lat * 0.10)
        else:
            coord_tol = kwargs["coord_tol"]

        surf_z_tol = kwargs.get("surface_z_tol", 0.5)
        edge_ratio_max = kwargs.get("edge_ratio_max", 2.0)

        # 1. Detect topological surface coordinates
        if new_selection:
            surface_atoms_pos = surface_structure.cart_coords[selection['selected_indices']]
            zmax = float(np.max(surface_atoms_pos[:, 2])) if len(surface_atoms_pos) else 0.0
        else:
            surface_atoms_pos, zmax = cls._get_surface_coordinates(
                surface_structure, surf_z_tol
            )
        if len(surface_atoms_pos) < 1:
            warnings.warn("No surface atoms detected.")
            return []

        # 2. Generate geometric candidate sites via 2D Delaunay triangulation
        geom = cls._generate_geometric_sites_supercell(
            surface_atoms_pos, cell_xy, n_extend=3, edge_ratio_max=edge_ratio_max
        )

        if target_sites is None:
            target_sites = ["ontop", "bridge", "hollow"]

        all_sites = []
        for key_type in ("ontop", "bridge", "hollow"):
            dedupped = cls._wrap_and_dedup(geom[key_type], cell_xy, tol=dedup_tol)
            all_sites.append(dedupped)

        valid_sites = [p_arr for p_arr in all_sites if len(p_arr) > 0]
        if not valid_sites:
            return []
        all_sites_stacked = np.vstack(valid_sites)

        # Both modes require the full substrate environment and selected side.
        # A fixed molecular orientation further restricts the admissible group.
        operations = _top_slab_symmetry(surface_structure, symprec) if method != 'none' else None
        orientation_sites = []
        oriented_guests = []
        for angles in orientations:
            _, centered = cls._transform_adsorbate(adsorbate_struct, np.zeros(3), anchor_index, angles)
            rotated_guest = _rotated_guest(adsorbate_struct, angles)
            if new_selection:
                CellGeometry._rotate_properties(rotated_guest, surface_frame)
            oriented_guests.append((rotated_guest,
                                    _own_image_clash(centered @ surface_frame if new_selection else centered,
                                                     lattice, min_surface_dist)))
            allowed = operations
            if allowed is not None and not is_single_atom:
                allowed = _molecule_preserving_symmetry(operations, adsorbate_struct, centered,
                                                        np.eye(3) if new_selection else surface_frame, symprec)
            orientation_sites.append(all_sites_stacked if allowed is None else
                cls._symmetry_reduce_surface_group(all_sites_stacked, allowed, cell_xy, dedup_tol))
        reduced_sites = cls._wrap_and_dedup(np.vstack(orientation_sites), cell_xy, tol=dedup_tol)

        # 4. Classify sites based on coordination environment
        sites_dict = cls._classify_sites(
            reduced_sites, surface_atoms_pos, zmax, cell_xy, height, coord_tol
        )

        if new_selection:
            # Lift each site from its nearest selected surface shell.
            for points in sites_dict.values():
                for point in points:
                    distances = np.array([cls._pbc_distance_2d(point[:2], atom[:2], cell_xy)
                                          for atom in surface_atoms_pos])
                    local = distances <= distances.min() + coord_tol
                    point[2] = float(np.max(surface_atoms_pos[local, 2])) + height

        final_results = []

        # 5. Execute adsorbate docking and record provenance
        for site_type, coords_list in sites_dict.items():
            if site_type not in target_sites:
                continue
            unique_sites = []
            for local_site in coords_list:
                if any(
                    cls._pbc_distance_2d(local_site[:2], other[:2], cell_xy) < dedup_tol
                    for other in unique_sites
                ):
                    continue
                unique_sites.append(local_site)
                site_coords = local_site @ surface_frame

                for orientation_index, angles in enumerate(orientations):
                    if not any(cls._pbc_distance_2d(local_site[:2], p, cell_xy) < dedup_tol
                               for p in orientation_sites[orientation_index]):
                        continue
                    rotated_guest, own_clash = oriented_guests[orientation_index]
                    if own_clash:
                        continue
                    molecule_species, molecule_positions = cls._transform_adsorbate(
                        adsorbate_struct, site_coords, anchor_index, angles
                    )
                    if new_selection:
                        _, centered = cls._transform_adsorbate(adsorbate_struct, np.zeros(3), anchor_index, angles)
                        molecule_positions = centered @ surface_frame + site_coords
                    delta = minimum_image(
                        molecule_positions[:, None] - structure.cart_coords[None],
                        structure.lattice_vectors[:2],
                    )
                    if np.any(np.linalg.norm(delta, axis=-1) < min_surface_dist):
                        continue
                    new_struct = Structure(
                        structure.lattice_vectors,
                        structure.atomic_species + molecule_species,
                        np.vstack([structure.cart_coords, molecule_positions]),
                        pbc=getattr(structure, "pbc", True),
                        coords_are_cartesian=True,
                        site_properties=site_properties(
                            [
                                (structure, np.arange(structure.num_atoms)),
                                (
                                    rotated_guest,
                                    np.arange(adsorbate_struct.num_atoms),
                                ),
                            ]
                        ),
                    )
                    new_struct._selected_atoms = np.concatenate([structure.selected_atoms, adsorbate_struct.selected_atoms])

                    orientation_label = f"_rot{angles}" if not is_single_atom else ""
                    final_results.append(
                        {
                            "structure": new_struct,
                            "site_type": site_type,
                            "position": (
                                site_coords.tolist()
                                if isinstance(site_coords, np.ndarray)
                                else site_coords
                            ),
                            "surface_z": float(local_site[2] - height) if new_selection else float(zmax),
                            "num_atoms": new_struct.num_atoms,
                            "orientation": angles,
                            "label": f"{site_type}{orientation_label}",
                        }
                    )

        for res in final_results:
            if "structure" in res:
                ads_name = (
                    adsorbate if isinstance(adsorbate, str) else adsorbate.formula
                )

                res["structure"].record_history(
                    "find_adsorption_sites",
                    {
                        "adsorbate": ads_name,
                        "height": height,
                        "method": method,
                        "site_tolerance": site_tolerance,
                        "site_type": res["site_type"],
                        "orientation": res["orientation"],
                    },
                )

        return final_results
