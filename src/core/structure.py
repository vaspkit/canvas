"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.core.structure
Author: CANVAS Core Development Team

Unified crystalline structure representation under periodic boundary conditions.
Seamlessly integrates lattice kinematics, spglib-driven crystallographic symmetry,
high-symmetry path extraction, topological unwrapping, geometric measurements,
and completely self-contained, native POSCAR and ExtXYZ file format I/O handlers.
"""

from __future__ import annotations

import base64
from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import spglib

from canvas.constants import (
    ATOMIC_MASS_MAP,
    ATOMIC_NUMBER_MAP,
)
from canvas.core.structure_compat import (
    StructureCompatibility,
    bundled_structure_class,
    pystrukit_class,
)


class _SymmetryAttributeProxy(dict):
    """
    Lightweight dictionary subclass enabling dual access (item & attribute)
    so that KPath can seamlessly read `.bravais_symbol` and `.spacegroup_number`.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'_SymmetryAttributeProxy' has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def _symmetry_info(raw_info):
    """Add the native Bravais and space group aliases required by KPath."""
    if raw_info is None:
        raise ValueError("Space-group identification returned no result")
    info = _SymmetryAttributeProxy(raw_info)

    sg_num = int(info.get("international_number", 0))
    sg_sym = str(info.get("space_group", "P1"))

    info["spacegroup_number"] = sg_num
    info["spacegroup_symbol"] = sg_sym

    centering = sg_sym.strip()[0] if sg_sym else "P"
    if 1 <= sg_num <= 2:
        bravais = "aP"
    elif 3 <= sg_num <= 15:
        bravais = "mP" if centering == "P" else "mC"
    elif 16 <= sg_num <= 74:
        if centering == "P":
            bravais = "oP"
        elif centering == "F":
            bravais = "oF"
        elif centering == "I":
            bravais = "oI"
        elif centering == "A":
            bravais = "oA"
        else:
            bravais = "oC"
    elif 75 <= sg_num <= 142:
        bravais = "tI" if centering == "I" else "tP"
    elif 143 <= sg_num <= 167:
        bravais = "hR" if centering == "R" else "hP"
    elif 168 <= sg_num <= 194:
        bravais = "hP"
    elif 195 <= sg_num <= 230:
        if centering == "F":
            bravais = "cF"
        elif centering == "I":
            bravais = "cI"
        else:
            bravais = "cP"
    else:
        bravais = "Unknown"

    info["bravais_symbol"] = bravais
    return info

class Structure(StructureCompatibility):
    """
    Core crystal and molecular structure representation in CANVAS.
    Fully compatible with legacy CANVAS workflows while providing rich
    crystallographic symmetry and spatial geometric query APIs.
    """

    # Class-level atomic element mappings for irreps and symmetry lookups
    ELEMENT_TO_Z: Dict[str, int] = ATOMIC_NUMBER_MAP
    Z_TO_ELEMENT: Dict[int, str] = {v: k for k, v in ATOMIC_NUMBER_MAP.items()}

    def __init__(
        self,
        lattice: Union[List[List[float]], np.ndarray],
        species: List[str],
        coords: Union[List[List[float]], np.ndarray],
        coords_are_cartesian: bool = False,
        fixed_atoms: Optional[Union[List[bool], np.ndarray]] = None,
        mag_moments: Optional[Union[List[float], np.ndarray]] = None,
        velocities: Optional[Union[List[List[float]], np.ndarray]] = None,
        site_properties: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        legacy_order = np.asarray(species).ndim == 2 and np.asarray(coords).ndim == 1
        kwargs.setdefault("backend", "native" if legacy_order else "bundled")
        self._initialize(
            lattice, species, coords, coords_are_cartesian, fixed_atoms,
            mag_moments, velocities, site_properties, **kwargs,
        )

    @classmethod
    def _from_native(cls, *args, **kwargs):
        """Build a CANVAS structure from internal geometry and metadata."""
        result = cls.__new__(cls)
        result._initialize(*args, **kwargs)
        return result

    def _initialize(
        self,
        lattice: Union[List[List[float]], np.ndarray],
        species: Optional[List[str]] = None,
        coords: Optional[Union[List[List[float]], np.ndarray]] = None,
        coords_are_cartesian: bool = False,
        fixed_atoms=None,
        mag_moments=None,
        velocities=None,
        site_properties: Optional[Dict[str, Any]] = None,
        *,
        frac_coords: Optional[Union[List[List[float]], np.ndarray]] = None,
        elements: Optional[List[str]] = None,
        atom_counts: Optional[List[int]] = None,
        selective_mask: Optional[np.ndarray] = None,
        comment: Optional[str] = None,
        pbc_dimension: int = 3,
        backend: str = "native",
        **kwargs: Any,
    ) -> None:
        if backend not in ("native", "bundled", "pystrukit"):
            raise ValueError(f"Unknown structure backend {backend!r}.")
        self._structure_backend = backend
        self._pystrukit_api = backend != "native"
        # Keep the historical (lattice, fractional_coordinates, elements) form.
        if species is not None and np.asarray(species).ndim == 2:
            if coords is not None and np.asarray(coords).ndim == 1:
                species, coords = coords, species
            elif coords is None and elements is not None:
                species, coords = None, species
        # 1. Resolve lattice matrix (3, 3)
        self.lattice: np.ndarray = np.array(lattice, dtype=np.float64)
        if self.lattice.shape != (3, 3):
            raise ValueError(f"Lattice must have shape (3, 3), received {self.lattice.shape}")

        # 2. Resolve element symbols
        resolved_elements = elements if elements is not None else species
        if resolved_elements is None:
            raise ValueError("Must provide either 'elements' or 'species'.")
        self.elements: List[str] = list(resolved_elements)
        unknown = set(self.elements) - set(ATOMIC_NUMBER_MAP) - {"Vac"}
        if unknown:
            raise ValueError(f"Unknown chemical species: {sorted(unknown)}")

        # 3. Resolve coordinate system
        raw_coords = frac_coords if frac_coords is not None else coords
        if raw_coords is None:
            raise ValueError("Must provide either 'frac_coords' or 'coords'.")
        raw_coords_arr = np.array(raw_coords, dtype=np.float64)
        if not self.elements and raw_coords_arr.size == 0:
            raw_coords_arr = raw_coords_arr.reshape(0, 3)

        if raw_coords_arr.ndim != 2 or raw_coords_arr.shape[1] != 3:
            raise ValueError(f"Coordinates must have shape (N, 3), received {raw_coords_arr.shape}")

        self._cartesian_storage = bool(
            coords_are_cartesian and (elements is None or self._pystrukit_api)
        )
        if coords_are_cartesian and not self._cartesian_storage:
            # Fractional S = R @ L^(-1)
            self._coords = np.linalg.solve(self.lattice.T, raw_coords_arr.T).T
        else:
            self._coords = raw_coords_arr

        if len(self.elements) != len(self.frac_coords):
            raise ValueError(
                f"Element count ({len(self.elements)}) must match coordinate count ({len(self.frac_coords)})."
            )

        # 4. Auxiliary and boundary attributes
        self.comment = (
            ("" if self._pystrukit_api else "CANVAS Structure")
            if comment is None else str(comment)
        )
        self.pbc_dimension: int = int(pbc_dimension)
        if self.pbc_dimension not in range(4):
            raise ValueError("pbc_dimension must be in 0..3")
        if "pbc" in kwargs:
            self.pbc = kwargs["pbc"]
        self.atom_counts: Optional[List[int]] = atom_counts

        self._reference_fixed_atoms = None
        if selective_mask is None:
            self.selective_mask: np.ndarray = np.ones_like(self.frac_coords, dtype=bool)
        else:
            self.selective_mask = np.asarray(selective_mask, dtype=bool)
        if self.selective_mask.shape != self.frac_coords.shape:
            raise ValueError("selective_mask must have shape (N, 3)")
        if (
            not np.isfinite(self.lattice).all()
            or not np.isfinite(self.frac_coords).all()
        ):
            raise ValueError("Structure geometry must be finite")

        # 5. Site properties registry
        self._site_properties: Dict[str, np.ndarray] = {}
        self._selected_atoms = np.zeros(self.num_atoms, dtype=bool)
        self._explicit_fixed_atoms = False
        self._fixed_atoms_1d = False
        if fixed_atoms is not None:
            self.fixed_atoms = fixed_atoms
        if mag_moments is not None:
            self.mag_moments = mag_moments
        if velocities is not None:
            self.add_site_property("velocities", velocities)
        if site_properties:
            for k, v in site_properties.items():
                self.add_site_property(k, v)

        # 6. Global structure metadata registry (ASE-style atoms.info compatibility)
        self.info: Dict[str, Any] = dict(kwargs.get("info", {}))
        if "io_metadata" in kwargs:
            if not isinstance(kwargs["io_metadata"], dict):
                raise TypeError("io_metadata must be a dictionary.")
            self.io_metadata = deepcopy(kwargs["io_metadata"])

        self._calculate: Optional[Any] = None
        self._reciprocal_lattice: Optional[Any] = None

    def __len__(self) -> int:
        """Returns the number of atoms in the structure."""
        return len(self._coords)

    def __repr__(self) -> str:
        return (
            f"Structure(formula='{self.formula}', num_atoms={self.num_atoms}, "
            f"volume={self.volume:.3f} Angstrom^3, dimension={self.dimension}D)"
        )

    # =========================================================================
    # --- Compatibility Aliases ---
    # =========================================================================

    @property
    def lattice_vectors(self) -> np.ndarray:
        """Alias for self.lattice."""
        return self.lattice

    @lattice_vectors.setter
    def lattice_vectors(self, val: np.ndarray) -> None:
        self.lattice = np.asarray(val, dtype=np.float64)

    @property
    def atomic_species(self) -> List[str]:
        """Alias for self.elements (full list of symbols for all N atoms)."""
        return self.elements

    @atomic_species.setter
    def atomic_species(self, val: List[str]) -> None:
        self.elements = list(val)

    @property
    def cart_coords(self) -> np.ndarray:
        """Alias for self.cartesian_coords."""
        if self._pystrukit_api and not self._cartesian_storage:
            from canvas.geometry.structures._coordinate_arithmetic import (
                row_map,
            )

            return row_map(self.atomic_coords, self.lattice)
        return self.cartesian_coords

    @cart_coords.setter
    def cart_coords(self, coords: np.ndarray) -> None:
        self.atomic_coords = coords
        self._cartesian_storage = True

    @property
    def frac_coords(self) -> np.ndarray:
        """Fractional rows, or Cartesian rows for a singular Cartesian cell."""
        if self._cartesian_storage and self.volume >= 1e-9:
            if self._pystrukit_api:
                from canvas.geometry.structures import (
                    _coordinate_arithmetic,
                )

                return _coordinate_arithmetic.row_map(
                    self.atomic_coords, np.linalg.inv(self.lattice)
                )
            return np.linalg.solve(self.lattice.T, self._coords.T).T
        return self._coords.copy() if self._pystrukit_api else self._coords

    @frac_coords.setter
    def frac_coords(self, coords: np.ndarray) -> None:
        self._coords = np.array(coords, dtype=np.float64, copy=True)
        self._cartesian_storage = False

    @property
    def atomic_coords(self) -> np.ndarray:
        """Positions in the current input coordinate system."""
        return self._coords

    @atomic_coords.setter
    def atomic_coords(self, coords: np.ndarray) -> None:
        self._coords = np.array(coords, dtype=np.float64).reshape(-1, 3)

    @property
    def _cartesian(self) -> bool:
        return self._cartesian_storage

    @_cartesian.setter
    def _cartesian(self, value: bool) -> None:
        self._cartesian_storage = bool(value)

    @property
    def reciprocal_vectors(self) -> np.ndarray:
        """Alias for reciprocal_lattice: B = 2*pi*(L^(-1))^T."""
        return self.reciprocal_lattice

    @property
    def pbc_dimension(self) -> int:
        """Count explicit periodic axes, including in-place compatibility edits."""
        if hasattr(self, "_pbc"):
            return int(sum(self._pbc))
        return self._pbc_dimension

    @pbc_dimension.setter
    def pbc_dimension(self, value):
        count = int(value)
        if count not in range(4):
            raise ValueError("pbc_dimension must be in 0..3")
        if hasattr(self, "_pbc") and sum(self._pbc) != count:
            flags = tuple(axis < count for axis in range(3))
            self._pbc = np.array(flags) if self._pystrukit_api else flags
        self._pbc_dimension = count

    @property
    def pbc(self) -> Tuple[bool, bool, bool]:
        """Periodic boundary conditions boolean flags along lattice axes."""
        if not hasattr(self, "_pbc"):
            flags = tuple(axis < self.pbc_dimension for axis in range(3))
            self._pbc = np.array(flags) if self._pystrukit_api else flags
        return self._pbc

    @pbc.setter
    def pbc(self, flags) -> None:
        flags = np.asarray(flags)
        if flags.ndim == 0:
            flags = np.repeat(flags, 3)
        if flags.shape != (3,) or not np.all(np.isin(flags, [False, True])):
            raise ValueError("pbc must contain three boolean flags.")
        self._pbc = (
            flags.astype(bool) if self._pystrukit_api else tuple(map(bool, flags))
        )
        self.pbc_dimension = int(sum(self._pbc))

    # =========================================================================
    # --- Site Properties Management ---
    # =========================================================================

    def add_site_property(self, name: str, values: Sequence[Any]) -> None:
        """Registers per-atom scalar or vector properties."""
        if values is None:
            return
        if name == "fixed_atoms":
            self.fixed_atoms = values
            return
        val_arr = np.atleast_1d(np.array(values))
        if len(val_arr) != self.num_atoms:
            raise ValueError(
                f"Site property '{name}' length ({len(val_arr)}) must match atom count ({self.num_atoms})."
            )
        if name == "velocities":
            self.velocities = np.asarray(val_arr, dtype=float)
        else:
            self._site_properties[name] = val_arr

    def get_site_property(self, name: str) -> Optional[np.ndarray]:
        """Return a registered site array, or None if it is absent."""
        if name == "fixed_atoms":
            return self.fixed_atoms
        if name == "velocities":
            return getattr(self, "velocities", None)
        return self._site_properties.get(name)

    def remove_site_property(self, name: str) -> None:
        """Remove optional state from the same storage used by the engines."""
        if name == "fixed_atoms":
            self.fixed_atoms = None
        elif name == "velocities":
            del self.velocities
        self._site_properties.pop(name, None)

    @property
    def fixed_atoms(self) -> Optional[np.ndarray]:
        """PyStrukit constraint flags, with True for a fixed component."""
        if self._pystrukit_api and self._reference_fixed_atoms is not None:
            return self._reference_fixed_atoms
        if self._explicit_fixed_atoms or not self.selective_mask.all():
            fixed = ~self.selective_mask
            if self._fixed_atoms_1d and np.all(fixed == fixed[:, :1]):
                return fixed[:, 0]
            return fixed
        return None

    @fixed_atoms.setter
    def fixed_atoms(self, value) -> None:
        if value is None:
            self._reference_fixed_atoms = None
            self.selective_mask = np.ones((self.num_atoms, 3), dtype=bool)
            self._fixed_atoms_1d = False
        else:
            mask = np.asarray(value, dtype=bool)
            whole_atoms = mask.shape == (self.num_atoms,)
            if whole_atoms:
                mask = np.broadcast_to(mask[:, None], (self.num_atoms, 3))
            if mask.shape != (self.num_atoms, 3):
                raise ValueError("fixed_atoms must have shape (N,) or (N, 3).")
            self.selective_mask = ~mask
            self._fixed_atoms_1d = whole_atoms
            if self._pystrukit_api:
                self._reference_fixed_atoms = (
                    mask[:, 0] if whole_atoms else mask
                ).copy()
        self._explicit_fixed_atoms = value is not None

    @property
    def selective_mask(self) -> np.ndarray:
        """CANVAS mobility flags, with True for a component that can move."""
        if self._pystrukit_api and self._reference_fixed_atoms is not None:
            fixed = self._reference_fixed_atoms
            return ~(np.repeat(fixed[:, None], 3, axis=1) if fixed.ndim == 1 else fixed)
        return self._selective_mask

    @selective_mask.setter
    def selective_mask(self, value: np.ndarray) -> None:
        self._selective_mask = np.array(value, dtype=bool, copy=True)
        if self._pystrukit_api and self._reference_fixed_atoms is not None:
            self._reference_fixed_atoms = ~self._selective_mask

    @property
    def mag_moments(self) -> Optional[np.ndarray]:
        return self.get_site_property("mag_moments")

    @mag_moments.setter
    def mag_moments(self, value) -> None:
        if value is None:
            self.remove_site_property("mag_moments")
        else:
            self.add_site_property("mag_moments", np.asarray(value, dtype=float))

    @property
    def velocities(self) -> Optional[np.ndarray]:
        """Per-site Cartesian velocities in Å/fs, when supplied."""
        value = self._site_properties.get("velocities")
        if value is None and not self._pystrukit_api:
            raise AttributeError("No velocities are attached to this structure.")
        return value

    @velocities.setter
    def velocities(self, value) -> None:
        if value is None:
            self._site_properties.pop("velocities", None)
        else:
            array = np.asarray(value, dtype=float)
            if array.shape != (self.num_atoms, 3) or not np.isfinite(array).all():
                raise ValueError("velocities must be finite Cartesian (N, 3) rows.")
            self._site_properties["velocities"] = array.copy()

    @velocities.deleter
    def velocities(self) -> None:
        self.velocities = None

    @property
    def site_properties(self) -> Dict[str, np.ndarray]:
        """Dictionary of registered per-atom site properties."""
        properties = self._site_properties.copy()
        if self._pystrukit_api:
            if self.fixed_atoms is not None:
                properties["fixed_atoms"] = self.fixed_atoms
        else:
            properties.pop("velocities", None)
        return properties

    # =========================================================================
    # --- Core Physical Properties ---
    # =========================================================================

    @property
    def num_atoms(self) -> int:
        return len(self._coords)

    @property
    def volume(self) -> float:
        return float(np.abs(np.linalg.det(self.lattice)))

    @property
    def is_crystal(self) -> bool:
        return self.volume > 1e-6

    @property
    def species(self) -> List[str]:
        """Ordered unique chemical species."""
        seen = set()
        ordered = []
        for el in self.elements:
            if el not in seen:
                ordered.append(el)
                seen.add(el)
        return ordered

    @property
    def atomic_numbers(self) -> List[int]:
        """Atomic numbers Z for all atoms."""
        if "Vac" in self.elements:
            raise ValueError("Vacancy occupancies have no physical atomic number")
        return [self.ELEMENT_TO_Z[el] for el in self.elements]

    @property
    def masses(self) -> np.ndarray:
        """Standard atomic weights in amu of shape (N,)."""
        if "Vac" in self.elements:
            raise ValueError("Vacancy occupancies have no physical atomic mass")
        return np.array([ATOMIC_MASS_MAP[el] for el in self.elements], dtype=np.float64)

    @property
    def formula(self) -> str:
        from collections import Counter
        counts = Counter(self.elements)
        return "".join([f"{e}{c if c > 1 else ''}" for e, c in sorted(counts.items())])

    @property
    def cartesian_coords(self) -> np.ndarray:
        if self._cartesian_storage:
            return self._coords.copy()
        return self.frac_coords @ self.lattice

    @cartesian_coords.setter
    def cartesian_coords(self, coords: np.ndarray) -> None:
        coords = np.asarray(coords, dtype=np.float64)
        if self._cartesian_storage:
            self.atomic_coords = coords
        else:
            self.frac_coords = np.linalg.solve(self.lattice.T, coords.T).T

    @property
    def reciprocal_lattice(self) -> np.ndarray:
        return 2.0 * np.pi * np.linalg.inv(self.lattice).T

    @property
    def calculate(self) -> Any:
        if self._calculate is None:
            from canvas.controller import CalculateController
            self._calculate = CalculateController(self)
        return self._calculate

    @property
    def kpath(self) -> Any:
        """Direct accessor for reciprocal high-symmetry path evaluator."""
        if self._pystrukit_api:
            return self._as_reference().kpath
        from canvas.core.kpath import KPath
        return KPath(self)

    @property
    def symmetry(self) -> Any:
        """Return symmetry information using this structure's public backend."""
        if self._pystrukit_api:
            return self._as_reference().symmetry
        return self.get_spacegroup_info()

    # =========================================================================
    # --- Crystallographic Symmetry & Standardization (spglib backend) ---
    # =========================================================================

    def get_spglib_cell(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        if self._pystrukit_api:
            return self._call_pystrukit("get_spglib_cell")
        return (self.lattice, self.frac_coords, self.atomic_numbers)

    def conventional_cell(self, symprec: float = 1e-5) -> Structure:
        """Standardizes structure to conventional unit cell via spglib."""
        if self._pystrukit_api:
            return self._call_pystrukit("conventional_cell", symprec)
        if (
            not all(self.pbc)
            or not self.selective_mask.all()
            or self._site_properties
        ):
            raise ValueError(
                "Cell standardization cannot remap this boundary or per-atom state; use the original cell"
            )
        cell = self.get_spglib_cell()
        res = spglib.standardize_cell(cell, to_primitive=False, symprec=symprec)
        if res is None:
            raise ValueError("spglib failed to evaluate conventional cell.")
        c_lat, c_frac, c_types = res
        c_elements = [self.Z_TO_ELEMENT[z] for z in c_types]
        return Structure._from_native(lattice=c_lat, frac_coords=c_frac, elements=c_elements, comment=f"{self.comment}_conv")

    def primitive_cell(self, symprec: float = 1e-5) -> Structure:
        """Extracts irreducible primitive cell via spglib."""
        if self._pystrukit_api:
            return self._call_pystrukit("primitive_cell", symprec)
        if (
            not all(self.pbc)
            or not self.selective_mask.all()
            or self._site_properties
        ):
            raise ValueError(
                "Cell standardization cannot remap this boundary or per-atom state; use the original cell"
            )
        cell = self.get_spglib_cell()
        res = spglib.find_primitive(cell, symprec=symprec)
        if res is None:
            raise ValueError("spglib failed to evaluate primitive cell.")
        p_lat, p_frac, p_types = res
        p_elements = [self.Z_TO_ELEMENT[z] for z in p_types]
        return Structure._from_native(lattice=p_lat, frac_coords=p_frac, elements=p_elements, comment=f"{self.comment}_prim")

    def get_spacegroup_info(self, symprec: float = 1e-5) -> Dict[str, Any]:
        """Queries international space group symbol, number, and crystal system."""
        if self._pystrukit_api:
            return self._call_pystrukit("get_spacegroup_info", symprec)
        return _symmetry_info(self._native_spacegroup_info(symprec))

    def _native_spacegroup_info(self, symprec):
        """Query spglib independently of the optional phonon package."""
        cell = self.get_spglib_cell()
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if not dataset:
            return {"crystal_system": "Unknown", "space_group": "Unknown", "international_number": 0}

        if isinstance(dataset, dict):
            sg_num = int(dataset["number"])
            sg_sym = str(dataset["international"])
            hall_num = int(dataset["hall_number"])
            point_group = str(dataset["pointgroup"])
        else:
            sg_num = int(dataset.number)
            sg_sym = str(dataset.international)
            hall_num = int(dataset.hall_number)
            point_group = str(dataset.pointgroup)

        if 1 <= sg_num <= 2:c_sys = "Triclinic"
        elif 3 <= sg_num <= 15:c_sys = "Monoclinic"
        elif 16 <= sg_num <= 74:c_sys = "Orthorhombic"
        elif 75 <= sg_num <= 142:c_sys = "Tetragonal"
        elif 143 <= sg_num <= 167:c_sys = "Trigonal"
        elif 168 <= sg_num <= 194:c_sys = "Hexagonal"
        elif 195 <= sg_num <= 230:c_sys = "Cubic"
        else: c_sys = "Unknown"

        return {
            "crystal_system": c_sys,
            "space_group": sg_sym,
            "international_number": sg_num,
            "hall_number": hall_num,
            "point_group": point_group,
        }

    # =========================================================================
    # --- Dimensionality & Geometry Queries ---
    # =========================================================================

    @property
    def vacuum_axes(self) -> Tuple[bool, bool, bool]:
        if self._pystrukit_api:
            return self._as_reference().vacuum_axes
        if self.num_atoms == 0:
            return (False, False, False)
        vacuum_threshold = 9.0  # Angstroms
        lengths = np.linalg.norm(self.lattice, axis=1)
        is_vac = [False, False, False]
        for i in range(3):
            if lengths[i] < 1e-6:
                is_vac[i] = True
                continue
            coords = np.sort(self.frac_coords[:, i])
            gaps = np.diff(coords)
            all_gaps = np.append(gaps, 1.0 - coords[-1] + coords[0])
            if np.max(all_gaps) * lengths[i] > vacuum_threshold:
                is_vac[i] = True
        return (is_vac[0], is_vac[1], is_vac[2])

    @property
    def dimension(self) -> int:
        if self._pystrukit_api:
            return self._as_reference().dimension
        if self.num_atoms == 0 or self.volume < 1e-9:
            return 0
        return max(0, 3 - sum(self.vacuum_axes))

    def _geometry_pbc(self) -> np.ndarray:
        flags = np.asarray(self.pbc, dtype=bool)
        if self._pystrukit_api and not hasattr(self, "_pbc") and not self.is_crystal:
            return np.zeros(3, dtype=bool)
        return flags

    def _geometry_images(self, vectors: np.ndarray, mic: bool) -> np.ndarray:
        if not mic:
            return vectors
        from canvas.core.geometry import minimum_image

        return minimum_image(vectors, self.lattice, self._geometry_pbc())

    def get_distance(self, index1: int, index2: int, mic: bool = True) -> float:
        """Return a distance in angstroms, optionally using the closest image."""
        if self._structure_backend == "pystrukit":
            return self._call_pystrukit("get_distance", index1, index2, mic)
        if index1 == index2:
            return 0.0
        positions = self.cart_coords
        vector = self._geometry_images(positions[index1] - positions[index2], mic)
        return float(np.linalg.norm(vector))

    def get_angle(self, index1, index2, index3, mic=True) -> float:
        """Return the angle in degrees at index2."""
        if self._structure_backend == "pystrukit":
            return super().get_angle(index1, index2, index3, mic)
        positions = self.cart_coords
        arms = self._geometry_images(positions[[index1, index3]] - positions[index2], mic)
        lengths = np.linalg.norm(arms, axis=1)
        if np.any(lengths < 1e-9):
            return 0.0
        cosine = (arms[0] @ arms[1]) / lengths.prod()
        return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    def get_dihedral(self, index1, index2, index3, index4, mic=True) -> float:
        """Return signed torsion in degrees using the set_dihedral convention."""
        if self._structure_backend == "pystrukit":
            return super().get_dihedral(index1, index2, index3, index4, mic)
        positions = self.cart_coords[[index1, index2, index3, index4]]
        first, axis, last = self._geometry_images(np.diff(positions, axis=0), mic)
        normal_first = np.cross(first, axis)
        normal_last = np.cross(axis, last)
        lengths = np.linalg.norm([normal_first, normal_last], axis=1)
        if np.any(lengths < 1e-9):
            return 0.0
        cosine = (normal_first @ normal_last) / lengths.prod()
        angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        return -angle if normal_first @ last < 0 else angle

    def get_neighbors(self, index, radius):
        """Return (site, distance in Å, lattice shift) rows sorted by distance."""
        if self._structure_backend == "pystrukit":
            return super().get_neighbors(index, radius)

        from itertools import product

        flags = self._geometry_pbc()
        positions = self.cart_coords
        offsets = positions - positions[index]
        basis = self.lattice[flags]
        if flags.any():
            if np.linalg.matrix_rank(basis) != len(basis):
                raise ValueError("Periodic lattice vectors must be linearly independent")
            dual = np.linalg.pinv(basis)
            limits = np.ceil(radius * np.linalg.norm(dual, axis=0)).astype(int)
            centers = -np.rint(offsets @ dual).astype(int)
            grid = np.array(
                list(product(*(range(-n, n + 1) for n in limits))), dtype=int
            ).reshape(-1, len(basis))
        else:
            centers = np.empty((len(offsets), 0), dtype=int)
            grid = np.empty((1, 0), dtype=int)

        neighbors = []
        for site, (offset, center) in enumerate(zip(offsets, centers)):
            images = grid + center
            distances = np.linalg.norm(offset + images @ basis, axis=1)
            for row in np.flatnonzero((distances <= radius) & (distances > 1e-8)):
                shift = np.zeros(3, dtype=int)
                shift[flags] = images[row]
                neighbors.append((site, float(distances[row]), shift))
        return sorted(neighbors, key=lambda item: item[1])

    # =========================================================================
    # --- Periodic Boundary Wrapping / Unwrapping ---
    # =========================================================================

    def wrap_positions(self) -> Structure:
        if self._structure_backend == "pystrukit" or (
            self._pystrukit_api and self.is_crystal
        ):
            return self._call_pystrukit("wrap_positions", edit=True)
        flags = self._geometry_pbc()
        if not flags.any():
            return self
        if self.volume < 1e-9:
            if self._cartesian_storage:
                basis = self.lattice[flags]
                if np.linalg.matrix_rank(basis) != len(basis):
                    return self
                positions = self.cart_coords
                images = np.floor(positions @ np.linalg.pinv(basis))
                self.atomic_coords = positions - images @ basis
            else:
                self._coords[:, flags] %= 1.0
            return self
        fractions = self.frac_coords
        values = np.mod(fractions[:, flags], 1.0)
        values[values >= 1.0 - 1e-12] = 0.0
        fractions[:, flags] = values
        if self._cartesian_storage:
            self.atomic_coords = fractions @ self.lattice
        return self

    def _adopt_structure(self, source):
        """Synchronize a native parent after an explicitly structural task."""
        snapshot = Structure.coerce(source).copy()
        for key in ("io_metadata", "history", "dislocation_metadata"):
            if not hasattr(snapshot, key):
                self.__dict__.pop(key, None)
        self.__dict__.update({
            key: value for key, value in vars(snapshot).items()
            if key not in ("_calculator", "_calculate", "_controller")
        })

    def copy(self) -> Structure:
        new_struct = Structure._from_native(
            lattice=self.lattice.copy(),
            frac_coords=self.atomic_coords.copy(),
            elements=list(self.elements),
            atom_counts=list(self.atom_counts) if self.atom_counts else None,
            selective_mask=self.selective_mask.copy(),
            comment=self.comment,
            pbc_dimension=self.pbc_dimension,
        )
        for k, v in self._site_properties.items():
            new_struct.add_site_property(k, v.copy())
        new_struct.info = deepcopy(getattr(self, "info", {}))
        new_struct._pystrukit_api = self._pystrukit_api
        new_struct._structure_backend = self._structure_backend
        if hasattr(self, "_pbc") or not self._pystrukit_api:
            new_struct.pbc = self.pbc
        new_struct._cartesian_storage = self._cartesian_storage
        new_struct._explicit_fixed_atoms = self._explicit_fixed_atoms
        new_struct._fixed_atoms_1d = self._fixed_atoms_1d
        if self._reference_fixed_atoms is not None:
            new_struct._reference_fixed_atoms = self._reference_fixed_atoms.copy()
        new_struct._selected_atoms = self._selected_atoms.copy()
        for name in ("io_metadata", "history", "dislocation_metadata"):
            if hasattr(self, name):
                setattr(new_struct, name, deepcopy(getattr(self, name)))
        return new_struct
    # =========================================================================
    # --- File I/O Serialization Facades (Bound Methods) ---
    # =========================================================================

    @classmethod
    def from_poscar(cls, filename: Union[str, Path] = "POSCAR") -> Structure:
        """Constructs a Structure instance directly from a VASP POSCAR/CONTCAR file."""
        return read_poscar(filename)

    def to_poscar(self, filename: Union[str, Path] = "POSCAR", direct: bool = True) -> None:
        """Serializes current structure state into VASP POSCAR format."""
        write_poscar(self, filename=filename, direct=direct)

    @classmethod
    def from_extxyz(cls, filename: Union[str, Path], frame_idx: int = 0) -> Structure:
        """Extracts a physical configuration from an Extended XYZ (.extxyz) dataset."""
        return read_extxyz(filename=filename, frame_idx=frame_idx)

    def to_extxyz(
        self,
        filename: Union[str, Path] = "structure.extxyz",
        energy: Optional[float] = None,
        forces: Optional[np.ndarray] = None,
        stress: Optional[np.ndarray] = None,
    ) -> None:
        """Serializes current structure state into an Extended XYZ file."""
        write_extxyz(
            filename=filename,
            structures=[self],
            energies=[energy],
            forces=[forces] if forces is not None else None,
            stresses=[stress] if stress is not None else None,
        )

    @classmethod
    def from_file(cls, filename: Union[str, Path], format=None, **kwargs) -> Structure:
        """
        Polymorphic factory method automatically sniffing and loading crystal structures.

        Parameters
        ----------
        filename : Union[str, Path]
            Path to the target geometric configuration file.
        format : str, optional
            File format. Additional formats use the PyStrukit reader.
        """
        path = Path(filename).expanduser().resolve()
        fmt = kwargs.pop("fmt", format)
        backend = kwargs.pop("backend", "bundled")
        if backend not in (None, "native", "bundled", "pystrukit"):
            raise ValueError(f"Unknown structure backend {backend!r}.")
        fmt_lower = str(fmt or "auto").lower()
        native_formats = ("auto", "poscar", "vasp", "xyz", "extxyz")
        needs_py = fmt_lower not in native_formats or (
            fmt_lower == "auto" and path.suffix.lower() == ".cif"
        )
        if needs_py and backend == "native":
            raise ValueError(f"Unsupported native structure format for '{path.name}'.")
        if backend in ("bundled", "pystrukit") or needs_py:
            mode = "pystrukit" if backend == "pystrukit" else "bundled"
            provider = pystrukit_class() if backend == "pystrukit" else bundled_structure_class()
            resolved_fmt = None if fmt_lower == "auto" else fmt
            xyz = False
            if mode == "bundled":
                from canvas.geometry.io.structure_reader import StructureReader

                if resolved_fmt is None:
                    resolved_fmt = StructureReader._infer_format(
                        str(path), None, kwargs.get("original_filename_for_inference")
                    )
                xyz = str(resolved_fmt).strip().lower() in ("xyz", "extxyz")
            # Read the raw XYZ header before applying a caller's comment override.
            has_comment = xyz and "comment" in kwargs
            comment = kwargs.pop("comment") if has_comment else None
            result = provider.from_file(str(path), format=resolved_fmt, **kwargs)
            if xyz:
                for frame in result if isinstance(result, list) else [result]:
                    if not hasattr(frame, "pbc"):
                        lattice, _ = StructureReader._xyz_frame_header(frame.comment)
                        if lattice is None:
                            frame.pbc = (False, False, False)
                    if has_comment:
                        frame.comment = comment
            if isinstance(result, list):
                return [cls._from_reference(frame, mode) for frame in result]
            return cls._from_reference(result, mode)
        if not path.is_file():
            raise FileNotFoundError(f"[Structure.from_file] File not found: '{path}'")
        dimension = kwargs.get("pbc_dimension", 3)
        if fmt_lower in ("poscar", "vasp"):
            return _read_poscar(path, dimension)
        elif fmt_lower in ("xyz", "extxyz"):
            return read_extxyz(path)

        # Dynamic auto-detection based on filename extension
        fname = path.name.lower()
        if fname.endswith((".xyz", ".extxyz")):
            return read_extxyz(path)
        if "poscar" in fname or "contcar" in fname or fname.endswith(".vasp"):
            return _read_poscar(path, dimension)

        # Fallback inspection by first line (POSCAR scale or XYZ atom count)
        with open(path, "r", encoding="utf-8") as f_chk:
            first_line = f_chk.readline().strip()
        if first_line.isdigit():
            return read_extxyz(path)
        return _read_poscar(path, dimension)

    def to_file(
        self,
        filename: Union[str, Path],
        format: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Serializes structure to file with format auto-selection."""
        backend = kwargs.pop("backend", self._structure_backend if self._pystrukit_api else None)
        if backend not in (None, "native", "bundled", "pystrukit"):
            raise ValueError("Structure backend must be 'native' or 'pystrukit'.")
        resolved_fmt = kwargs.pop("file_format", kwargs.pop("fmt", format))
        if backend in ("bundled", "pystrukit"):
            provider = pystrukit_class() if backend == "pystrukit" else bundled_structure_class()
            self._export_structure(provider).to_file(
                str(filename), format=resolved_fmt, **kwargs
            )
            return
        if resolved_fmt is None:
            resolved_fmt = {".cif": "cif", ".xyz": "xyz", ".extxyz": "extxyz"}.get(
                Path(filename).suffix.lower(), "vasp"
            )
        fmt_lower = str(resolved_fmt).lower()
        if fmt_lower not in ("poscar", "vasp", "extxyz", "xyz"):
            if backend == "native":
                raise ValueError(f"Unsupported native format {resolved_fmt!r}.")
            self._export_structure(bundled_structure_class()).to_file(
                str(filename), format=resolved_fmt, **kwargs
            )
            return
        if fmt_lower in ("extxyz", "xyz"):
            self.to_extxyz(
                filename, energy=kwargs.get("energy"), forces=kwargs.get("forces"),
                stress=kwargs.get("stress"),
            )
        else:
            self.to_poscar(filename, direct=kwargs.get("direct", True))


# =============================================================================
# --- Native Standalone I/O Parsers & Serializers (Zero Dependencies) ---
# =============================================================================

def read_poscar(filename: Union[str, Path] = "POSCAR") -> Structure:
    """Read a fully periodic native POSCAR."""
    return _read_poscar(filename, 3)


def _read_poscar(filename, dimension):
    """
    Parses VASP standard geometric files (POSCAR/CONTCAR), supporting both
    direct fractional coordinates and Cartesian coordinates, while mapping
    Selective Dynamics degrees-of-freedom constraints.

    Parameters
    ----------
    filename : Union[str, Path]
        Path to the target structure file.

    Returns
    -------
    Structure
        Initialized geometric representation instance.
    """
    path = Path(filename).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Structure POSCAR file '{path}' was not found.")

    with open(path, "r", encoding="utf-8") as f_in:
        # The comment occupies the first line even when it is empty.
        comment = f_in.readline().strip()
        lines = [comment, *(line.strip() for line in f_in if line.strip())]

    if len(lines) < 8:
        raise ValueError(f"{filename}: truncated POSCAR header")
    scaling = np.asarray(list(map(float, lines[1].split())))
    raw_lattice = np.array([list(map(float, line.split())) for line in lines[2:5]])
    # A (3, 1) row array would silently broadcast against three scale factors.
    if raw_lattice.shape != (3, 3) or not np.all(np.isfinite(raw_lattice)):
        raise ValueError(f"{filename}: expected three finite lattice vectors")
    if scaling.size == 1:
        scale = float(scaling[0])
        if scale < 0:
            scale = (-scale / abs(np.linalg.det(raw_lattice))) ** (1.0 / 3.0)
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("Invalid POSCAR scale")
        scaling = np.repeat(scale, 3)
    elif scaling.size != 3 or not np.all(np.isfinite(scaling)) or np.any(scaling <= 0):
        raise ValueError("POSCAR requires one scale or three positive scales")
    lattice = raw_lattice * scaling

    elements = lines[5].split()
    counts = list(map(int, lines[6].split()))

    total_atoms = sum(counts)
    if len(counts) != len(elements) or min(counts) < 0 or not total_atoms:
        raise ValueError(f"{filename}: invalid POSCAR species counts")

    curr_line = 7
    is_selective = lines[curr_line].lower().startswith("s")
    if is_selective:
        curr_line += 1

    if len(lines) < curr_line + 1 + total_atoms:
        raise ValueError(f"{filename}: truncated POSCAR coordinate records")
    full_elements = [el for el, count in zip(elements, counts) for _ in range(count)]
    coord_type = lines[curr_line].lower()
    curr_line += 1

    positions = []
    masks = []
    for i in range(curr_line, curr_line + total_atoms):
        parts = lines[i].split()
        if len(parts) < 3:
            raise ValueError(f"{filename}:{i + 1}: expected three coordinates")
        positions.append([float(x) for x in parts[:3]])
        if is_selective:
            if len(parts) < 6 or any(x.upper() not in ("T", "F") for x in parts[3:6]):
                raise ValueError(
                    f"{filename}:{i+1}: expected three T/F flags, got {parts[3:6]}"
                )
            masks.append([p.upper() == "T" for p in parts[3:6]])
        else:
            masks.append([True, True, True])

    pos_array = np.array(positions, dtype=np.float64)
    if coord_type.startswith("c") or coord_type.startswith("k"):
        pos_array = np.linalg.solve(lattice.T, (pos_array * scaling).T).T

    periodic = pos_array[:, :int(dimension)]
    periodic %= 1.0
    periodic[periodic >= 1.0 - 1e-12] = 0.0

    return Structure._from_native(
        lattice=lattice,
        frac_coords=pos_array,
        pbc_dimension=dimension,
        elements=full_elements,
        atom_counts=counts,
        selective_mask=np.array(masks, dtype=bool),
        comment=comment,
    )


def write_poscar(
    struct: Structure,
    filename: Union[str, Path] = "POSCAR",
    direct: bool = True,
) -> None:
    """
    Serializes a Structure object to VASP POSCAR Direct/Cartesian format, preserving
    comment descriptors, lattice vectors, chemical sequences, and selective dynamics.

    Parameters
    ----------
    struct : Structure
        Validated crystal structure instance.
    filename : Union[str, Path]
        Target output file path.
    direct : bool, optional
        Whether to export coordinates as Direct fractional (default True).
    """
    out_path = Path(filename).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f_out:
        f_out.write(f"{struct.comment}\n1.0\n")
        for row in struct.lattice:
            f_out.write(
                f"  {row[0]:22.16f}  {row[1]:22.16f}  {row[2]:22.16f}\n"
            )

        unique_els = struct.species
        counts = [struct.elements.count(el) for el in unique_els]
        f_out.write("  " + "  ".join(unique_els) + "\n")
        f_out.write("  " + "  ".join(map(str, counts)) + "\n")
        f_out.write("Selective dynamics\n")
        f_out.write("Direct\n" if direct else "Cartesian\n")

        coords = struct.frac_coords if direct else struct.cartesian_coords
        order = [
            i
            for el in unique_els
            for i, value in enumerate(struct.elements)
            if value == el
        ]
        for i in order:
            s = coords[i]
            m = ["T" if flag else "F" for flag in struct.selective_mask[i]]
            f_out.write(
                f"  {s[0]:20.16f} {s[1]:20.16f} {s[2]:20.16f}   "
                f"{m[0]}  {m[1]}  {m[2]}\n"
            )


def read_extxyz(filename: Union[str, Path], frame_idx: int = 0) -> Structure:
    """
    Reads a specific frame from an Extended XYZ (.extxyz) dataset as a Structure.

    Parameters
    ----------
    filename : Union[str, Path]
        Path to the target .xyz or .extxyz file.
    frame_idx : int, optional
        Target frame index to extract (default: 0).

    Returns
    -------
    Structure
        Populated canonical CANVAS Structure instance.
    """
    from canvas.io.extxyz import read_frames

    for index, frame in enumerate(read_frames(filename)):
        if index != frame_idx:
            continue
        return structure_from_frame(frame, index)
    raise ValueError(f"ExtXYZ frame {frame_idx} was not found in {filename}")


def structure_from_frame(frame, index=0):
    """Normalize velocities and constraints once for every native consumer."""
    structure = Structure._from_native(
        lattice=frame["lattice"],
        coords=frame["positions"],
        coords_are_cartesian=True,
        elements=frame["elements"],
        pbc=frame["pbc"],
        info=frame["info"],
        comment=str(frame["info"].get("config_type", f"ExtXYZ_Frame_{index}")),
    )
    for name, values in frame["properties"].items():
        if name in ("velocities", "velo", "vel"):
            unit = frame["info"].get("velocity_unit", "angstrom/fs")
            if unit not in ("angstrom/fs", "m/s"):
                raise ValueError(f"Unsupported velocity unit {unit!r}.")
            structure.velocities = values / 1e5 if unit == "m/s" else values.copy()
            if "velocity_unit" in structure.info:
                structure.info["velocity_unit"] = "angstrom/fs"
        elif name == "selective_mask":
            if values.shape != (len(frame["elements"]), 3):
                raise ValueError(
                    "ExtXYZ selective_mask must have shape (N, 3)"
                )
            structure.selective_mask = values.astype(bool)
        elif name not in ("species", "pos"):
            structure.add_site_property(name, values)
    return structure


def write_extxyz(
    filename: Union[str, Path],
    structures: Sequence[Structure],
    energies: Optional[Sequence[float]] = None,
    forces: Optional[Sequence[np.ndarray]] = None,
    stresses: Optional[Sequence[np.ndarray]] = None,
) -> None:
    """
    Serializes multiple CANVAS Structure instances and physical labels to .extxyz format.

    Parameters
    ----------
    filename : Union[str, Path]
        Target destination path (.extxyz).
    structures : Sequence[Structure]
        Sequence of Structure instances.
    energies : Optional[Sequence[float]]
        Scalar potential energies (eV) matching structure count.
    forces : Optional[Sequence[np.ndarray]]
        Cartesian forces (eV/Å) of shape (N_atoms, 3) per structure.
    stresses : Optional[Sequence[np.ndarray]]
        Cauchy stress tensors (eV/Å³) of shape (3, 3) per structure.
    """
    from canvas.io.file_output import staged_output

    with staged_output(filename) as staged, ExtXYZWriter(staged) as writer:
        for index, structure in enumerate(structures):
            writer.write_frame(
                structure,
                energy=None if energies is None else energies[index],
                forces=None if forces is None else forces[index],
                stress=None if stresses is None else stresses[index],
            )


class ExtXYZWriter:
    """
    Streaming file writer for Extended XYZ trajectory formats.
    Supports incremental frame dumping with scalar energies, cartesian forces,
    virial stress tensors, and continuous trajectory position unwrapping.
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        unwrap_positions: bool = False,
        mode: str = "w",
    ) -> None:
        self.filepath = Path(filepath).expanduser().resolve()
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.unwrap_positions = unwrap_positions
        self.mode = mode
        self._file = open(self.filepath, self.mode, encoding="utf-8")
        self._prev_frac: Optional[np.ndarray] = None
        self._unwrapped_frac: Optional[np.ndarray] = None

    def write_frame(
        self,
        struct: Structure,
        energy: Optional[float] = None,
        forces: Optional[np.ndarray] = None,
        stress: Optional[np.ndarray] = None,
        step: Optional[int] = None,
        extra_properties: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Appends a single thermodynamic frame to the active trajectory file.
        """
        num_atoms = struct.num_atoms
        lat = struct.lattice
        # Keep periodic images on the same side of a sharp potential cutoff.
        lat_str = " ".join(
            f"{x:.8f}" if float(f"{x:.8f}") == x else repr(float(x))
            for x in lat.flat
        )

        header_parts = [
            f'Lattice="{lat_str}"',
            "Properties=species:S:1:pos:R:3",
        ]

        info = dict(struct.info)
        if energy is not None:
            for key in ("REF_energy", "Energy", "energy"):
                info.pop(key, None)
        elif "energy" in info and info["energy"] is not None:
            energy = float(info["energy"])
        if stress is not None:
            for key in ("REF_stress", "stress", "virial", "virials"):
                info.pop(key, None)
        if info:
            from canvas.io.checkpoint import sanitize_for_json

            encoded = base64.b64encode(
                json.dumps(sanitize_for_json(info)).encode()
            ).decode()
            header_parts.append(f'canvas_info_b64="{encoded}"')
        explicit_forces = forces is not None
        if forces is None:
            forces = struct.site_properties.get("forces")

        if energy is not None:
            value = float(energy)
            label = f"{value:.8f}" if float(f"{value:.8f}") == value else repr(value)
            header_parts.append(f"energy={label}")

        if stress is not None:
            virial = -np.asarray(stress, dtype=np.float64) * struct.volume
            vir_str = " ".join(f"{x:.8f}" for x in virial.flatten())
            header_parts.append(f'virial="{vir_str}"')

        if forces is not None and np.shape(forces) != (num_atoms, 3):
            raise ValueError("ExtXYZ forces must have shape (N, 3)")
        has_forces = forces is not None
        if has_forces:
            header_parts[1] += ":forces:R:3"

        pbc_str = " ".join("T" if p else "F" for p in struct.pbc)
        header_parts.append(f'pbc="{pbc_str}"')

        if step is not None:
            header_parts.append(f"step={int(step)}")

        merged_props: Dict[str, Any] = {}
        if extra_properties:
            merged_props.update(extra_properties)
        merged_props.update(kwargs)

        for k, v in merged_props.items():
            if isinstance(v, (int, np.integer)):
                header_parts.append(f"{k}={int(v)}")
            elif isinstance(v, (float, np.floating)):
                header_parts.append(f"{k}={float(v):.8f}")
            else:
                header_parts.append(f'{k}="{v}"')

        arrays = {
            name: np.asarray(values)
            for name, values in struct.site_properties.items()
            if name not in ("species", "pos", "forces", "selective_mask", "velocities")
            and not (explicit_forces and name in ("REF_forces", "force"))
        }
        arrays["selective_mask"] = np.asarray(struct.selective_mask, bool)
        if getattr(struct, "velocities", None) is not None:
            unit = merged_props.get("velocity_unit", "m/s")
            if unit not in ("m/s", "angstrom/fs"):
                raise ValueError(f"Unsupported ExtXYZ velocity unit {unit!r}.")
            if "velocity_unit" not in merged_props:
                header_parts.append('velocity_unit="m/s"')
            factor = 1e5 if unit == "m/s" else 1.0
            arrays["velocities"] = np.asarray(struct.velocities) * factor
        for name, values in arrays.items():
            if values.shape[0] != num_atoms or values.ndim not in (1, 2):
                raise ValueError(
                    "ExtXYZ site properties must be scalar or vector per atom"
                )
            if values.dtype.kind in "USO" and any(
                not str(value) or any(char.isspace() for char in str(value))
                for value in values.flat
            ):
                raise ValueError("ExtXYZ string properties cannot contain whitespace")
            kind = (
                "L"
                if values.dtype.kind == "b"
                else (
                    "I"
                    if values.dtype.kind in "iu"
                    else "R" if values.dtype.kind == "f" else "S"
                )
            )
            width = 1 if values.ndim == 1 else values.shape[1]
            header_parts[1] += f":{name}:{kind}:{width}"
        header = " ".join(header_parts)

        if self.unwrap_positions:
            cur_frac = struct.frac_coords.copy()
            if self._prev_frac is None:
                self._prev_frac = cur_frac.copy()
                self._unwrapped_frac = cur_frac.copy()
            else:
                diff = cur_frac - self._prev_frac
                flags = np.asarray(struct.pbc, dtype=bool)
                from canvas.core.geometry import minimum_image

                diff = minimum_image(diff @ lat, lat, flags) @ np.linalg.inv(lat)
                self._unwrapped_frac += diff
                self._prev_frac = cur_frac.copy()
            cart_coords = self._unwrapped_frac @ lat
        else:
            cart_coords = struct.cartesian_coords

        elements = struct.elements
        f_arr = np.asarray(forces, dtype=np.float64) if has_forces else None

        lines = [f"{num_atoms}\n", f"{header}\n"]
        for i in range(num_atoms):
            fields = [elements[i]] + [f"{v:.16g}" for v in cart_coords[i]]
            if has_forces:
                fields.extend(f"{v:.16g}" for v in f_arr[i])
            for values in arrays.values():
                for value in np.atleast_1d(values[i]):
                    fields.append(
                        ("T" if value else "F")
                        if values.dtype.kind == "b"
                        else str(value)
                    )
            lines.append(" ".join(fields) + "\n")

        self._file.writelines(lines)
        self._file.flush()

    def close(self) -> None:
        """Safely flushes and closes the trajectory output stream."""
        if self._file and not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> ExtXYZWriter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "Structure",
    "read_poscar",
    "write_poscar",
    "read_extxyz",
    "write_extxyz",
    "ExtXYZWriter",
]
