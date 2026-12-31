# -*- coding: utf-8 -*-
# PRESERVED CODE NOTICE - DO NOT DELETE: Architectural Core [FFTInterpolator Fourier Kernel, VolumetricData Tensor Algebra Engine, VolumetricVisualizer Scientific Rendering Pipeline, VolumetricReader Smart File Deserializer, VolumetricWriter Multi-Format Exporter, Deterministic Supercell Spatial Replication Module, Contravariant Normal Metric Correction Pipeline]. Future refactoring must preserve all mathematical formulations, file format dispatch registries, and public API interfaces intact.

r"""
volumetric_field.py - VASP and Gaussian Cube Volumetric Data Analysis Engine.

Architectural Design (Strict Single Responsibility Principle):
1. FFTInterpolator: 3D Fourier zero-padding spectrum interpolation engine.
2. VolumetricData: Pure container for 3D fields, physical math, charge algebra, and transforms.
3. VolumetricVisualizer: Dedicated rendering engine for 2D/3D visualizations and WebGL Studio.
4. VolumetricReader: Dedicated I/O engine (Smart Sniffing, VASP, Cube, XSF, CASTEP, QE).
5. VolumetricWriter: Dedicated I/O engine for exporting data (VASP, Cube, JSON, CSV, XSF, PDB).

Key Mathematical Formulations:
1. Charge Density Volume Normalization:
   \rho_{physical}(r) = \rho_{VASP}(r) / \Omega
   where \Omega = det(A) is the real-space unit cell volume in Angstrom^3.

2. Planar Average Field (VASPKIT 316):
   \bar{\rho}(z) = (1 / A_{xy}) * \iint \rho(x, y, z) dx dy

3. Linear Average Field (VASPKIT 315):
   \lambda(z) = \iint \rho(x, y, z) dx dy = \bar{\rho}(z) * A_{xy}

4. Macroscopic Sliding Average (VASPKIT 317):
   \bar{\rho}_{macro}(z) = (1 / L) * \int_{z - L/2}^{z + L/2} \bar{\rho}(z') dz'

5. Contravariant Surface Normal Transformation:
   N_{cart} = (\nabla_u \rho * A^{-T}) / ||\nabla_u \rho * A^{-T}||

6. Fourier Zero-Padding Resampling:
   z_{interp} = F^{-1}_{3D}{Z_{zero_padded}} * (N'_x N'_y N'_z) / (N_x N_y N_z)
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.geometry.structures._coordinate_arithmetic import row_map

def _miller_unit(vector):
    """Normalize a nonzero3-vector after max scaling, without physical scale cutoffs.

    Args: vector: Finite Cartesian3-vector in arbitrary units, borrowed unchanged.
    Returns: Owned float64 unit direction, preserving sign and tiny components.
    Formula: w=v/max(abs(v)); unit=w/sqrt(w0*w0+w1*w1+w2*w2).
    Raises: ValueError for a zero or nonfinite direction.
    Usage: _miller_unit([1., 2., 0.]).
    """
    vector = np.asarray(vector, dtype=float)
    maximum = float(np.max(np.abs(vector)))
    if not maximum > 0 or not math.isfinite(maximum):
        raise ValueError("Miller direction must be finite and nonzero")
    w = vector / maximum
    length = math.sqrt(float(w[0])*float(w[0]) + float(w[1])*float(w[1])
                       + float(w[2])*float(w[2]))
    return w * (1.0 / length)


# --- Scientific Computing Dependencies ---
try:
    from scipy import ndimage
    from scipy.integrate import cumulative_trapezoid
    from scipy.ndimage import uniform_filter1d
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

try:
    from skimage import measure
    from skimage.measure import marching_cubes
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

try:
    import periodictable
    _HAS_PERIODICTABLE = True
except ImportError:
    _HAS_PERIODICTABLE = False

# --- Core Structure & Fallback Definition ---
try:
    from canvas.geometry.structures.model import Structure
except (ImportError, ModuleNotFoundError):
    try:
        from canvas.geometry.structures.model import Structure
    except (ImportError, ModuleNotFoundError):
        Structure = None

if Structure is None:
    class Structure:
        """Minimal fallback Structure class when canvas.geometry.structures.model is not present."""
        def __init__(
            self, 
            lattice_vectors: np.ndarray, 
            atomic_species: List[str], 
            coords: np.ndarray, 
            coords_are_cartesian: bool = False
        ):
            self.lattice_vectors = np.array(lattice_vectors, dtype=float)
            self.atomic_species = list(atomic_species)
            self.num_atoms = len(self.atomic_species)
            coords_arr = np.array(coords, dtype=float)

            if coords_are_cartesian:
                self.cart_coords = coords_arr
                inv_lat = np.linalg.inv(self.lattice_vectors)
                self.frac_coords = self.cart_coords @ inv_lat
            else:
                self.frac_coords = coords_arr
                self.cart_coords = self.frac_coords @ self.lattice_vectors

        @property
        def volume(self) -> float:
            return float(abs(np.linalg.det(self.lattice_vectors)))

        def copy(self) -> "Structure":
            return Structure(
                self.lattice_vectors.copy(),
                list(self.atomic_species),
                self.cart_coords.copy(),
                coords_are_cartesian=True
            )

        def make_supercell(self, repeat: Union[Tuple[int, int, int], List[int]]) -> "Structure":
            """
            Performs deterministic crystal lattice scaling and atomic coordinate replication.
            Ensures that the new structure contains exactly N_atoms * rx * ry * rz sites.
            """
            rx, ry, rz = repeat
            scale_diag = np.array([[rx, 0.0, 0.0], [0.0, ry, 0.0], [0.0, 0.0, rz]], dtype=float)
            new_lattice = scale_diag @ self.lattice_vectors

            new_species: List[str] = []
            new_cart_coords: List[np.ndarray] = []

            vec_a = self.lattice_vectors[0]
            vec_b = self.lattice_vectors[1]
            vec_c = self.lattice_vectors[2]

            for i in range(rx):
                for j in range(ry):
                    for k in range(rz):
                        translation_vector = i * vec_a + j * vec_b + k * vec_c
                        for sp, pos in zip(self.atomic_species, self.cart_coords):
                            new_species.append(sp)
                            new_cart_coords.append(pos + translation_vector)

            coords_matrix = np.array(new_cart_coords, dtype=float) if new_cart_coords else np.empty((0, 3), dtype=float)
            return Structure(
                new_lattice, new_species, coords_matrix, coords_are_cartesian=True
            )

# --- Physical Constants ---
ANG2BOHR = 1.0 / 0.529177210903
BOHR2ANG = 0.529177210903


# ==============================================================================
# Helper Classes & Utilities
# ==============================================================================

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to safely serialize NumPy arrays and scalars."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


# ==============================================================================
# 0. FFTInterpolator (3D Fourier Spectrum Interpolator)
# ==============================================================================

class FFTInterpolator:
    r"""
    Fourier Transform-based interpolation engine for 3D volumetric data.
    Performs frequency-domain zero-padding to achieve C^\infty smooth
    sinc interpolation preserving cell periodicity.
    """

    @staticmethod
    def _get_indices(old_dim: int, new_dim: int) -> Dict[str, slice]:
        if old_dim % 2 == 0:
            old_low = old_dim // 2
            old_high = old_dim // 2
        else:
            old_low = (old_dim + 1) // 2
            old_high = old_dim // 2
        return {
            "old_low": slice(0, old_low),
            "old_high": slice(old_dim - old_high, old_dim),
            "new_low": slice(0, old_low),
            "new_high": slice(new_dim - old_high, new_dim),
        }

    @staticmethod
    def interpolate_3d(
        z: np.ndarray, num_points_z: int, num_points_y: int, num_points_x: int
    ) -> np.ndarray:
        """Function: Resample a real periodic field using Fourier modes.

        Args:
            z (numpy.ndarray): Real field without duplicate periodic endpoints.
            num_points_z (int): Target size along array axis 0.
            num_points_y (int): Target size along array axis 1.
            num_points_x (int): Target size along array axis 2.

        Returns:
            numpy.ndarray: Resampled field with symmetric Nyquist handling.
                Refinement splits Nyquist modes; reduction merges conjugate
                modes and removes frequencies above the new cutoff.

        Usage:
            >>> FFTInterpolator.interpolate_3d(
            ...     np.ones((4, 4, 4)), 8, 8, 8).shape
            (8, 8, 8)
        """
        from canvas.geometry.fields.fourier_resampling import resample_periodic

        if z.shape == (num_points_z, num_points_y, num_points_x):
            return z
        result = resample_periodic(z, (num_points_z, num_points_y, num_points_x))
        return result.astype(np.float32)


# ==============================================================================
# 1. VolumetricData (Pure Physics & Charge Algebra Container)
# ==============================================================================

class VolumetricData:
    r"""
    Mathematical container and analytical engine for 3D scalar fields in periodic crystals.

    Manages real-space grid fields with full support for:
    - 3D Fourier zero-padding sinc interpolation.
    - Periodic boundary-constrained bicubic/tricubic spline sampling.
    - Non-orthogonal lattice contravariant surface normal transformation.
    - Surface property projection (e.g. Electrostatic Potential onto electron isosurfaces).
    - Arbitrary Miller plane (hkl) continuous slice sampling and 3D vector contour extraction.
    - Full deformation charge algebra operators (+, -, *, /).
    - Planar and macroscopic sliding averages, cumulative charge integrals, and STM simulations.
    - Deterministic spatial supercell replication with fully scaled lattice and atomic sites.
    """

    def __init__(
        self,
        structure: Structure,
        data: np.ndarray,
        spin_data: Optional[np.ndarray] = None,
        origin: Optional[np.ndarray] = None,
        data_type: str = "charge",
        filename: str = "field.vasp",
        suppress_warnings: bool = False,
    ):
        self.structure = structure
        self.data = np.array(data, dtype=np.float32)
        self.spin_data = np.array(spin_data, dtype=np.float32) if spin_data is not None else None
        self.origin = np.array(origin, dtype=np.float32) if origin is not None else np.zeros(3, dtype=np.float32)
        self.data_type = data_type.lower()
        self.filename = filename
        self._suppress_warnings = suppress_warnings

        if self.data.ndim != 3:
            raise ValueError(f"Volumetric field must be a 3D tensor. Received {self.data.ndim}D.")

        if self.data_type not in ["charge", "potential"] and not self._suppress_warnings:
            warnings.warn("data_type should typically be 'charge' or 'potential'.")

        self._update_bounds()

    @classmethod
    def from_dataset(cls, dataset, channel=None):
        """Function: Adapt a scientific dataset without copying or casting its arrays.
        Args: dataset: FieldDataset; channel: Primary ID override.
        Returns: Compatibility facade. Usage: VolumetricData.from_dataset(dataset).
        """
        if channel is not None and channel != dataset.primary_channel:
            from dataclasses import replace
            dataset = replace(dataset, primary_channel=channel)
        obj = cls.__new__(cls)
        obj._dataset = dataset
        obj.structure = dataset.structure
        obj.origin = dataset.geometry.origin_angstrom
        quantity = dataset.channels[dataset.primary_channel].quantity
        obj.data_type = {'electron_density':'charge', 'potential_energy':'potential', 'elf':'elf'}.get(quantity, 'scalar')
        obj.filename = dataset.provenance.get('filename','field')
        obj._suppress_warnings = True
        obj._update_bounds()
        return obj

    def to_dataset(self):
        """Function: Expose source channels, adapting explicitly typed legacy arrays.
        Args: None. Returns: FieldDataset. Usage: field.to_dataset().
        """
        if hasattr(self, '_dataset'):
            return self._dataset
        from canvas.geometry.fields.volumetric_types import GridGeometry, FieldChannel, FieldDataset
        quantity, unit = {'charge':('electron_density','electron/angstrom^3'), 'potential':('potential_energy','eV'), 'elf':('elf','dimensionless')}.get(self.data_type, ('scalar_unknown','unknown'))
        geometry = GridGeometry(self.data.shape, self.origin, self.lattice / np.array(self.grid)[:,None], (True,)*3, (False,)*3)
        channels = {'total':FieldChannel(self.data,quantity,unit,{})}
        if self.spin_data is not None:
            if quantity != 'electron_density':
                raise ValueError('Legacy spin requires electron density semantics.')
            channels['diff'] = FieldChannel(self.spin_data,'magnetization_density','mu_B/angstrom^3',{})
        return FieldDataset(self.structure,geometry,channels,'total',{'filename':self.filename,'legacy':True},{})

    @property
    def data(self):
        """Primary source array; dataset-backed facades never keep a duplicate."""
        if hasattr(self, '_dataset'):
            return self._dataset.channels[self._dataset.primary_channel].values
        return self._data

    @data.setter
    def data(self, value):
        if hasattr(self, '_dataset'):
            from canvas.geometry.fields.volumetric_types import FieldChannel
            old = self._dataset.channels[self._dataset.primary_channel]
            channel = FieldChannel(value, old.quantity, old.unit, old.metadata)
            if channel.values.shape != self._dataset.geometry.shape_zyx:
                raise ValueError('Replacement data must match the grid.')
            self._dataset.channels[self._dataset.primary_channel] = channel
        else:
            self._data = value
        if hasattr(self, '_val_min'):
            self._update_bounds()

    @property
    def spin_data(self):
        """Only the collinear magnetization difference is a legacy spin array."""
        if hasattr(self, '_dataset'):
            channels = self._dataset.channels
            if 'up' in channels and all(channels[k].quantity == 'electron_density' for k in channels):
                if 'down' in channels:
                    return channels['up'].values - channels['down'].values
                if 'total' in channels:
                    return 2*channels['up'].values - channels['total'].values
            c = self._dataset.channels.get('diff')
            return c.values if c is not None and c.quantity == 'magnetization_density' else None
        return self._spin_data

    @spin_data.setter
    def spin_data(self, value):
        if hasattr(self, '_dataset'):
            raise ValueError('Update dataset channels explicitly.')
        self._spin_data = value

    def _require_legacy_geometry(self):
        """Function: Reject legacy operations whose periodic cell assumptions fail.
        Args: None. Returns: None. Usage: field._require_legacy_geometry().
        """
        if hasattr(self,'_dataset'):
            g = self._dataset.geometry
            if self.structure is None or not all(g.pbc) or any(g.endpoint_inclusive) or not np.allclose(g.span_vectors,self.structure.lattice_vectors,rtol=1e-10,atol=1e-10):
                raise ValueError('This operation requires periodic cell-aligned field geometry.')

    def _update_bounds(self) -> None:
        """Caches scalar boundary extents and establishes field polarity classification."""
        self._val_min = float(np.min(self.data))
        self._val_max = float(np.max(self.data))
        self._bound_abs = float(max(abs(self._val_min), abs(self._val_max)))
        if self._bound_abs < 1e-7:
            self._bound_abs = 1.0

        # Physical negative phase existence check independent of arbitrary thresholds
        self._has_negative = bool(self._val_min < -1e-5)
        self._is_bipolar = bool(self._val_min < -1e-4 and (abs(self._val_min) / self._bound_abs > 0.005))

    @property
    def lattice(self) -> np.ndarray:
        """Real-space lattice matrix (3x3), in Angstroms."""
        return self.structure.lattice_vectors

    @property
    def grid(self) -> Tuple[int, int, int]:
        """Voxel dimensions (NX, NY, NZ), mapping NumPy (dim_z, dim_y, dim_x) to Cartesian axes."""
        return (self.data.shape[2], self.data.shape[1], self.data.shape[0])

    @property
    def is_bipolar(self) -> bool:
        """True if the scalar field exhibits alternating dual-phase polarity."""
        return self._is_bipolar

    @property
    def has_negative(self) -> bool:
        """True if the scalar field contains physical negative values."""
        return self._has_negative

    @property
    def bound_abs(self) -> float:
        """Maximum absolute value used for zero-centered symmetric colormap normalization."""
        return self._bound_abs

    @property
    def val_min(self) -> float:
        return self._val_min

    @property
    def val_max(self) -> float:
        return self._val_max

    @property
    def is_spin_polarized(self) -> bool:
        return self.spin_data is not None

    @property
    def charge_density(self) -> np.ndarray:
        return self.data

    @property
    def total_charge(self) -> float:
        if hasattr(self, "_dataset"):
            return self._dataset.integral()
        if self.data_type != "charge":
            raise ValueError("A density is required for charge integration.")
        return float(np.mean(self.data, dtype=np.float64) * self.structure.volume)

    def _get_target_data(self, target: str) -> np.ndarray:
        t = target.lower()
        if hasattr(self, "_dataset"):
            d = self._dataset
            if target in d.channels:
                return d.channels[target].values
            if t in ('spin_up','spin_down') and any(k in d.channels for k in ('mx','my','mz')):
                raise ValueError('Noncollinear density has no fixed collinear up/down decomposition.')
            if t in ("spin", "spin_up", "spin_down") and d.channels[d.primary_channel].quantity != "electron_density":
                raise ValueError("Spin reconstruction requires electron density semantics.")
            if t in ('spin','spin_up','spin_down') and 'up' in d.channels:
                up = d.channels['up'].values
                if 'down' in d.channels:
                    down = d.channels['down'].values
                elif 'total' in d.channels:
                    down = d.channels['total'].values - up
                else:
                    raise ValueError('Incomplete native spin density components.')
                return up if t=='spin_up' else down if t=='spin_down' else up-down

        if t in ["charge", "density", "total"]:
            return self.data
        elif t == "spin":
            if not self.is_spin_polarized:
                raise ValueError("Dataset does not contain a spin-polarized channel.")
            return self.spin_data
        elif t == "spin_up":
            if not self.is_spin_polarized:
                return self.data * 0.5
            return (self.data + self.spin_data) * 0.5
        elif t == "spin_down":
            if not self.is_spin_polarized:
                return self.data * 0.5
            return (self.data - self.spin_data) * 0.5
        else:
            raise ValueError("Target channel must be 'charge', 'spin', 'spin_up', or 'spin_down'.")

    # =========================================================================
    # Continuous Interpolation and Sampling
    # =========================================================================

    def sample_at_coordinates(
        self,
        cart_coords: np.ndarray,
        target: str = "charge",
        order: int = 3,
    ) -> np.ndarray:
        """Samples the 3D scalar field at arbitrary Cartesian coordinates using periodic cubic splines."""
        if not _HAS_SCIPY:
            raise ImportError("scipy is required for continuous spline coordinate sampling.")

        g = self.to_dataset().geometry
        data = self._get_target_data(target)
        points = np.asarray(cart_coords, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Sampling coordinates must be finite N by 3 rows.')
        indices = (points - g.origin_angstrom) @ np.linalg.inv(g.step_vectors_angstrom)
        pads = []
        for axis, (n, periodic, endpoint) in enumerate(zip(g.shape_zyx[::-1], g.pbc, g.endpoint_inclusive)):
            if periodic:
                indices[:, axis] %= max(1, n-int(endpoint))
                width = order+1
            else:
                if np.any(indices[:, axis] < -1e-9) or np.any(indices[:, axis] > n-1+1e-9):
                    raise ValueError('Sampling point lies outside the finite field grid.')
                indices[:, axis] = np.clip(indices[:, axis], 0, n-1)
                width = 0
            indices[:, axis] += width
            pads.append((width, width))
        padded = np.pad(data, pads[::-1], mode='wrap')
        return ndimage.map_coordinates(padded, indices[:, ::-1].T, order=order, mode='nearest')

    def interpolate(
        self,
        new_grid: Optional[Tuple[int, int, int]] = None,
        spacing: Optional[float] = None,
        zoom: float = 2.0,
        grid: Optional[Tuple[int, int, int]] = None,
    ) -> "VolumetricData":
        """Resamples the field on a refined 3D grid via reciprocal-space zero-padding (FFT)."""
        if hasattr(self, '_dataset'):
            from dataclasses import replace
            from canvas.geometry.fields.volumetric_types import FieldChannel
            d = self._dataset
            g = d.geometry
            if not all(g.pbc) or any(g.endpoint_inclusive):
                raise ValueError('FFT requires periodic geometry without duplicate endpoints.')
            requested = grid or new_grid
            if requested is None:
                requested = (np.ceil(np.linalg.norm(g.span_vectors, axis=1)/spacing)
                             if spacing is not None and spacing>0 else np.round(np.array(self.grid)*zoom))
            if len(requested)!=3 or any(int(n)!=n or n<1 for n in requested):
                raise ValueError('FFT target grid must contain three positive integers.')
            nx,ny,nz = map(int, requested)
            from canvas.geometry.fields.fourier_resampling import resample_periodic
            channels = {k:FieldChannel(resample_periodic(c.values,(nz,ny,nx)),c.quantity,c.unit,dict(c.metadata))
                        for k,c in d.channels.items()}
            geometry = replace(g, shape_zyx=(nz,ny,nx),step_vectors_angstrom=g.span_vectors/np.array([nx,ny,nz])[:,None])
            provenance = {**d.provenance, 'operation': {'name':'periodic_fft','source_shape_zyx':list(g.shape_zyx)}}
            return VolumetricData.from_dataset(replace(d,geometry=geometry,channels=channels,provenance=provenance))
        self._require_legacy_geometry()
        nx_old, ny_old, nz_old = self.grid
        target_grid = grid or new_grid

        if target_grid is not None:
            nx_new, ny_new, nz_new = target_grid
        elif spacing is not None and spacing > 0:
            lengths = np.linalg.norm(self.structure.lattice_vectors, axis=1)
            calculated_n = np.ceil(lengths / spacing).astype(int)
            nx_new, ny_new, nz_new = np.maximum(calculated_n, [nx_old, ny_old, nz_old])
        else:
            nx_new = int(round(nx_old * zoom))
            ny_new = int(round(ny_old * zoom))
            nz_new = int(round(nz_old * zoom))
        new_data = FFTInterpolator.interpolate_3d(self.data, nz_new, ny_new, nx_new)
        new_spin = None
        if self.is_spin_polarized:
            new_spin = FFTInterpolator.interpolate_3d(self.spin_data, nz_new, ny_new, nx_new)

        return VolumetricData(
            structure=self.structure.copy(),
            data=new_data,
            spin_data=new_spin,
            origin=self.origin.copy(),
            data_type=self.data_type,
            filename=self.filename,
            suppress_warnings=self._suppress_warnings,
        )

    # =========================================================================
    # Physical Analysis, Averaging and Charge Integrals
    # =========================================================================

    def get_planar_average(self, axis: str = "z", target: str = "charge") -> np.ndarray:
        r"""
        Calculates 1D planar average profile along x, y, or z axis (VASPKIT 316 format):
        \bar{\rho}(z) = (1 / A_{xy}) * \iint \rho(x, y, z) dx dy
        Returns array of shape (N, 2): [position (Angstrom), planar average density].
        """
        if hasattr(self, '_dataset'):
            g = self._dataset.geometry
            data = self._get_target_data(target)
            axis_index = {'x': 2, 'y': 1, 'z': 0}[axis.lower()]
            avg = data
            for index in sorted((i for i in range(3) if i != axis_index), reverse=True):
                weights = np.ones(data.shape[index])
                if g.endpoint_inclusive[2-index] and len(weights)>1:
                    weights[[0,-1]] = .5
                avg = np.average(avg, axis=index, weights=weights)
            step = np.linalg.norm(g.step_vectors_angstrom[2-axis_index])
            return np.column_stack((np.arange(data.shape[axis_index])*step, avg))
        data = self._get_target_data(target)
        axis_map = {"z": 0, "y": 1, "x": 2}
        idx = axis_map[axis.lower()]
        axes_to_mean = tuple([i for i in range(3) if i != idx])

        avg_vals = np.mean(data, axis=axes_to_mean)

        lat_idx_map = {"x": 0, "y": 1, "z": 2}
        l_vec_idx = lat_idx_map[axis.lower()]
        length = float(np.linalg.norm(self.lattice[l_vec_idx]))
        n_points = self.grid[l_vec_idx]

        pos = np.linspace(0, length, n_points, endpoint=False)
        pos += length / (2 * n_points)

        return np.column_stack((pos, avg_vals))

    # Backward compatibility alias
    average_along_axis = get_planar_average

    def get_linear_average(self, axis: str = "z", target: str = "charge") -> np.ndarray:
        r"""
        Computes 1D linear-averaged charge density (VASPKIT 315 format):
        \lambda(z) = \iint \rho(x, y, z) dx dy = \bar{\rho}(z) * A_{cross}
        where A_{cross} = \Omega / ||a_{axis}|| is the cross-sectional area orthogonal to the axis.
        Returns array of shape (N, 2): [position (Angstrom), linear charge density (e/Angstrom)].
        """
        planar = self.get_planar_average(axis=axis, target=target)
        positions = planar[:, 0]
        avg_density = planar[:, 1]

        lat_idx_map = {"x": 0, "y": 1, "z": 2}
        l_vec_idx = lat_idx_map[axis.lower()]
        axis_length = float(np.linalg.norm(self.to_dataset().geometry.span_vectors[l_vec_idx]))
        cell_volume = float(abs(np.linalg.det(self.to_dataset().geometry.span_vectors)))
        cross_area = cell_volume / axis_length if axis_length > 1e-6 else 1.0

        linear_density = avg_density * cross_area
        return np.column_stack((positions, linear_density))

    def get_macroscopic_average(
        self, axis: str = "z", target: str = "potential", window_length: Optional[float] = None
    ) -> np.ndarray:
        r"""
        Calculates macroscopic sliding average convolution over planar averages (VASPKIT 317 format):
        \bar{\rho}_{macro}(z) = (1 / L) * \int_{z - L/2}^{z + L/2} \bar{\rho}(z') dz'
        """
        if not _HAS_SCIPY:
            raise ImportError("scipy is required for macroscopic sliding average calculation.")

        planar_data = self.get_planar_average(axis, target)
        positions = planar_data[:, 0]
        values = planar_data[:, 1]

        lat_idx_map = {"x": 0, "y": 1, "z": 2}
        l_vec_idx = lat_idx_map[axis.lower()]
        g = self.to_dataset().geometry
        total_length = float(np.linalg.norm(g.span_vectors[l_vec_idx]))
        dz = float(np.linalg.norm(g.step_vectors_angstrom[l_vec_idx]))

        window_length = window_length if window_length is not None else (total_length * 0.2)
        window_points = int(round(window_length / dz))

        if window_points < 1:
            if not self._suppress_warnings:
                warnings.warn("Window too small. Returning planar average.")
            return planar_data

        g = self.to_dataset().geometry
        mode = "wrap" if g.pbc[l_vec_idx] else "nearest"
        macro_values = uniform_filter1d(values, size=window_points, mode=mode)
        return np.column_stack((positions, macro_values))

    def get_integrated_charge(
        self, axis: str = "z", target: str = "charge", method: str = "simpson"
    ) -> np.ndarray:
        """Computes cumulative charge integration along a specified axis."""
        if not _HAS_SCIPY:
            raise ImportError("scipy is required for charge integration.")

        if hasattr(self, '_dataset'):
            d = self._dataset
            key = d.primary_channel if target in ('charge','density','total') else target
            d.integral(key)  # Validate quantity and canonical units first.
            profile = self.get_linear_average(axis, target)
            g = d.geometry
            axis_index = {'x':0,'y':1,'z':2}[axis.lower()]
            if g.endpoint_inclusive[axis_index] and len(profile)>1:
                values = cumulative_trapezoid(profile[:,1], profile[:,0], initial=0)
                return np.column_stack((profile[:,0], values))
            step = np.linalg.norm(g.step_vectors_angstrom[axis_index])
            return np.column_stack((profile[:,0]+step, np.cumsum(profile[:,1])*step))

        planar = self.get_planar_average(axis, target)
        z_pos, rho_val = planar[:, 0], planar[:, 1]

        if method == "simpson":
            try:
                from scipy.integrate import cumulative_simpson
                q_cumulative = cumulative_simpson(rho_val, x=z_pos, initial=0)
            except ImportError:
                q_cumulative = cumulative_trapezoid(rho_val, z_pos, initial=0)
        else:
            q_cumulative = cumulative_trapezoid(rho_val, z_pos, initial=0)

        return np.column_stack((z_pos, q_cumulative))

    def slice(self, axis: str = "z", index: int = 0, target: str = "charge") -> np.ndarray:
        """Extracts a 2D orthogonal grid slice along standard coordinate axes."""
        data = self._get_target_data(target)
        ax_idx = {"z": 0, "y": 1, "x": 2}[axis.lower()]

        if not (0 <= index < data.shape[ax_idx]):
            raise IndexError(f"Slice index {index} out of bounds for axis {axis} with size {data.shape[ax_idx]}.")

        if ax_idx == 0:
            return data[index, :, :]
        elif ax_idx == 1:
            return data[:, index, :]
        return data[:, :, index]

    def expand_grid(self, repeat: Tuple[int, int, int]) -> "VolumetricData":
        """
        Function: Replicate a legacy field and its complete host state periodically.

        Args:
            repeat: Positive integer XYZ repetition counts (rx, ry, rz).
        Returns:
            VolumetricData: Independent tiled ZYX data/spin arrays and copied host.
            Site arrays and selection follow image x,y,z then original atom order.
            Host metadata and the raw Cartesian/fractional representation survive.
        Raises:
            ValueError: Typed channels or unsupported legacy geometry; invalid
                repeat counts also fail NumPy tiling/range validation.
        Notes:
            A'=diag(repeat) A. Fractional f'=(f+image)/repeat; Cartesian
            r'=r+image A. No input buffers or owned host metadata are mutated.
        Usage:
            expanded = field.expand_grid((2, 1, 1))
        """
        if hasattr(self, '_dataset'):
            raise ValueError('Legacy transforms cannot preserve typed field channels; export or resample the dataset explicitly.')
        self._require_legacy_geometry()
        rx, ry, rz = repeat
        new_data = np.tile(self.data, (rz, ry, rx))

        new_spin = None
        if self.is_spin_polarized:
            new_spin = np.tile(self.spin_data, (rz, ry, rx))

        # Explicit and deterministic lattice expansion: a' = rx * a, b' = ry * b, c' = rz * c
        old_lattice = np.array(self.lattice, dtype=float)
        scale_diag = np.array([[rx, 0.0, 0.0], [0.0, ry, 0.0], [0.0, 0.0, rz]], dtype=float)
        new_lattice = scale_diag @ old_lattice

        # Deterministic atomic coordinate expansion: r'_{m, ijk} = r_m + i*a + j*b + k*c
        new_species: List[str] = []
        new_cart_coords: List[np.ndarray] = []

        if hasattr(self.structure, "cart_coords") and hasattr(self.structure, "atomic_species"):
            orig_species = list(self.structure.atomic_species)
            orig_coords = np.array(self.structure.cart_coords, dtype=float)
            vec_a, vec_b, vec_c = old_lattice[0], old_lattice[1], old_lattice[2]

            for i in range(rx):
                for j in range(ry):
                    for k in range(rz):
                        shift_vec = i * vec_a + j * vec_b + k * vec_c
                        for sp, pos in zip(orig_species, orig_coords):
                            new_species.append(sp)
                            new_cart_coords.append(pos + shift_vec)

            coords_matrix = np.array(new_cart_coords, dtype=float) if new_cart_coords else np.empty((0, 3), dtype=float)
            # Structure.copy owns metadata; gather every per-site array with the
            # same image-major indices used above rather than rebuilding a bare host.
            new_struct = self.structure.copy()
            indices = np.tile(np.arange(len(orig_species)), rx * ry * rz)
            new_struct._site_properties = {
                name: values[indices].copy()
                for name, values in self.structure._site_properties.items()
            }
            new_struct._selected_atoms = self.structure._selected_atoms[indices].copy()
            new_struct.atomic_species = new_species
            new_struct.lattice_vectors = new_lattice
            new_struct.atomic_coords = (
                coords_matrix if self.structure._cartesian
                else np.array([
                    (position + [i, j, k]) / [rx, ry, rz]
                    for i in range(rx) for j in range(ry) for k in range(rz)
                    for position in self.structure.atomic_coords
                ], dtype=float).reshape(-1, 3)
            )
        else:
            new_struct = Structure(new_lattice, ["X"], np.zeros((1, 3), dtype=float), coords_are_cartesian=True)

        return VolumetricData(
            structure=new_struct,
            data=new_data,
            spin_data=new_spin,
            origin=self.origin.copy(),
            data_type=self.data_type,
            filename=self.filename,
            suppress_warnings=self._suppress_warnings,
        )

    def apply_transform(
        self,
        matrix: Union[List[List[float]], np.ndarray],
        new_grid: Optional[Tuple[int, int, int]] = None
    ) -> "VolumetricData":
        """Applies a 3x3 affine transformation matrix to the crystal lattice and resamples data."""
        if hasattr(self, '_dataset'):
            raise ValueError('Legacy transforms cannot preserve typed field channels; export or resample the dataset explicitly.')
        self._require_legacy_geometry()
        M = np.array(matrix, dtype=float)
        det = abs(np.linalg.det(M))
        if det < 1e-5:
            raise ValueError("Transformation matrix is singular.")

        if new_grid is None:
            scale_factor = det ** (1 / 3)
            new_grid = tuple(max(1, int(round(g * scale_factor))) for g in self.grid)

        nx, ny, nz = new_grid
        resampled_vol = self.interpolate(new_grid=(nx, ny, nz))

        new_struct = self.structure.copy()
        new_struct.lattice_vectors = M @ self.structure.lattice_vectors

        return VolumetricData(
            new_struct, resampled_vol.data, resampled_vol.spin_data, self.origin.copy(),
            self.data_type, self.filename, self._suppress_warnings
        )

    def get_cell_edges(self) -> List[List[List[float]]]:
        """Calculates Cartesian coordinates of the 12 parallelepiped unit cell edges."""
        corners = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ], dtype=np.float32)
        cart_corners = corners @ self.lattice + self.origin
        edges_idx = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        return [
            [cart_corners[start].tolist(), cart_corners[end].tolist()]
            for start, end in edges_idx
        ]

    # =========================================================================
    # 3D Isosurface & Dual-Field Projection Engine
    # =========================================================================

    def get_periodic_atoms(
        self,
        shift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        buffer: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> List[Dict[str, Any]]:
        r"""
        Calculates cyclically wrapped atomic positions with buffer boundary replicas under PBC.

        Applies fractional coordinate shifts modulo 1.0 within the stationary unit cell frame,
        ensuring that atoms roll in-situ across crystallographic faces $[0, 1)$ without global
        rigid-body displacement. Simultaneously generates periodic mirror atoms
        within the fractional buffer range $[-\delta, 1 + \delta]$ to align with extended
        isosurface boundaries.

        Args:
            shift (Tuple[float, float, float]): Fractional translation vector $(\Delta u, \Delta v, \Delta w)$
                along real-space lattice axes. Defaults to (0.0, 0.0, 0.0).
            buffer (Tuple[float, float, float]): Fractional boundary extension ratios $(\delta_a, \delta_b, \delta_c)$
                along lattice vectors. Defaults to (0.0, 0.0, 0.0).

        Returns:
            List[Dict[str, Any]]: A list of dictionaries representing atomic sites, where each item contains:
                - 'symbol' (str): Elemental symbol identifier (e.g., 'Si', 'O').
                - 'position' (List[float]): Cartesian coordinate triple $[x, y, z]$ in Angstroms.
                - 'fractional' (List[float]): Fractional coordinate triple $[u, v, w]$.
                - 'original_index' (int): Index referencing the root atomic site in the unit cell.

        Mathematical Formulation:
            1. In-situ Eulerian cyclic roll within primary unit cell:
               $$u_{\text{wrap}} = (u_0 + \Delta u) \pmod{1.0}$$
               $$v_{\text{wrap}} = (v_0 + \Delta v) \pmod{1.0}$$
               $$w_{\text{wrap}} = (w_0 + \Delta w) \pmod{1.0}$$
            2. Buffer boundary replica generation:
               $$\Delta u_{\text{replica}} \in \{1.0\} \quad \text{if} \quad u_{\text{wrap}} < \delta_a$$
               $$\Delta u_{\text{replica}} \in \{-1.0\} \quad \text{if} \quad u_{\text{wrap}} > 1.0 - \delta_a$$
            3. Direct mapping to lab Cartesian space:
               $$\mathbf{r}_{\text{cart}} = [u_{\text{final}}, v_{\text{final}}, w_{\text{final}}] \cdot \mathbf{A} + \mathbf{r}_{\text{origin}}$$
        """
        if not hasattr(self, "structure") or self.structure is None:
            return []

        s_u, s_v, s_w = float(shift[0]), float(shift[1]), float(shift[2])
        buf_a = max(0.0, float(buffer[0]))
        buf_b = max(0.0, float(buffer[1]))
        buf_c = max(0.0, float(buffer[2]))
        lattice = np.array(self.structure.lattice_vectors, dtype=np.float64)

        result_atoms: List[Dict[str, Any]] = []

        # Extract atomic species and fractional coordinates directly from Structure attributes
        species_list = getattr(self.structure, "atomic_species", [])
        frac_coords = getattr(self.structure, "frac_coords", None)

        # Fallback for Cartesian coordinate projection if fractional coordinates are missing
        if frac_coords is None and hasattr(self.structure, "cart_coords"):
            inv_lat = np.linalg.inv(lattice)
            frac_coords = self.structure.cart_coords @ inv_lat

        if frac_coords is None or len(frac_coords) == 0:
            return []

        for idx, (symbol, frac) in enumerate(zip(species_list, frac_coords)):
            u0, v0, w0 = float(frac[0]), float(frac[1]), float(frac[2])

            # 1. Cyclic modulo shift keeping atomic nuclei strictly inside [0.0, 1.0)
            u_wrap = (u0 + s_u) % 1.0
            v_wrap = (v0 + s_v) % 1.0
            w_wrap = (w0 + s_w) % 1.0

            # 2. Determine periodic replica offsets according to fractional buffer thresholds
            u_offsets = [0.0]
            if buf_a > 1e-5:
                if u_wrap < buf_a:
                    u_offsets.append(1.0)
                if u_wrap > (1.0 - buf_a):
                    u_offsets.append(-1.0)

            v_offsets = [0.0]
            if buf_b > 1e-5:
                if v_wrap < buf_b:
                    v_offsets.append(1.0)
                if v_wrap > (1.0 - buf_b):
                    v_offsets.append(-1.0)

            w_offsets = [0.0]
            if buf_c > 1e-5:
                if w_wrap < buf_c:
                    w_offsets.append(1.0)
                if w_wrap > (1.0 - buf_c):
                    w_offsets.append(-1.0)

            # 3. Generate real-space Cartesian coordinates for root atom and all boundary replicas
            for du in u_offsets:
                for dv in v_offsets:
                    for dw in w_offsets:
                        u_final = u_wrap + du
                        v_final = v_wrap + dv
                        w_final = w_wrap + dw

                        frac_vec = np.array([u_final, v_final, w_final], dtype=np.float64)
                        cart_pos = (frac_vec @ lattice + self.origin).tolist()

                        result_atoms.append({
                            "symbol": str(symbol),
                            "position": [round(coord, 5) for coord in cart_pos],
                            "fractional": [round(f, 5) for f in frac_vec.tolist()],
                            "original_index": int(idx),
                        })

        return result_atoms

    def extract_isosurface(
        self,
        isovalue: float = 0.01,
        target: str = "charge",
        esp_field: Optional["VolumetricData"] = None,
        interp_data: bool = False,
        interp_spacing: Optional[float] = None,
        interp_zoom: float = 1.0,
        interp_grid: Optional[Tuple[int, int, int]] = None,
        buffer: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        shift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Dict[str, Any]:
        r"""
        Extracts 3D isosurface mesh following the pipeline: Buffer Padding -> Field Shift -> Marching Cubes.

        Guarantees exact geometric congruence between electron density clouds and atomic nuclei
        under Periodic Boundary Conditions (PBC). Evaluates boundary buffer padding and mirror-face
        stitching, performs continuous/discrete Eulerian field shift on the volumetric tensor,
        and polygonizes the transformed scalar grid via the Marching Cubes algorithm.

        Args:
            isovalue (float): Scalar threshold level in physical units (e.g., $e/\text{\AA}^3$ for charge).
                Defaults to 0.01.
            target (str): Target physical channel identifier ('charge', 'spin', 'spin_up', 'spin_down').
                Defaults to "charge".
            esp_field (Optional[VolumetricData]): Auxiliary electrostatic potential field for surface projection.
            interp_data (bool): Enforces Fourier spectrum interpolation prior to extraction. Defaults to False.
            interp_spacing (Optional[float]): Real-space sampling resolution target in Angstroms.
            interp_zoom (float): Fourier upsampling multiplier. Defaults to 1.0.
            interp_grid (Optional[Tuple[int, int, int]]): Explicit target grid dimensions.
            buffer (Tuple[float, float, float]): Fractional boundary extension ratios $(\delta_a, \delta_b, \delta_c)$.
                Defaults to (0.0, 0.0, 0.0).
            shift (Tuple[float, float, float]): Fractional origin cyclic shift $(\Delta u, \Delta v, \Delta w)$.
                Defaults to (0.0, 0.0, 0.0).

        Returns:
            Dict[str, Any]: Mesh topology and geometric attributes dictionary:
                - 'num_vertices' (int): Total generated surface vertices.
                - 'num_faces' (int): Total triangular polygon indices.
                - 'vertices' (np.ndarray): Cartesian coordinates of shape $(V, 3)$ in $\text{\AA}$.
                - 'normals' (np.ndarray): Metric-corrected unit normals of shape $(V, 3)$.
                - 'faces' (np.ndarray): Triangle topology indices of shape $(F, 3)$.
                - 'values' (np.ndarray): Scalar field magnitudes mapped to vertices.
                - 'surface_values' (Optional[np.ndarray]): Projected ESP field values.
                - 'cell_edges' (List[List[List[float]]]): Parallelepiped bounding edges.
                - 'bounds' (Dict[str, float]): Local field extrema {'min': float, 'max': float}.
                - 'atoms' (List[Dict[str, Any]]): Transformed atomic sites under identical PBC shifts.

        Mathematical Formulation:
            1. Padded grid indexing boundaries:
               $$K_x = \lceil \delta_a \cdot N_x \rceil, \quad K_y = \lceil \delta_b \cdot N_y \rceil, \quad K_z = \lceil \delta_c \cdot N_z \rceil$$
            2. Voxel shift mapping:
               $$\Delta i = \Delta u \cdot N_x, \quad \Delta j = \Delta v \cdot N_y, \quad \Delta k = \Delta w \cdot N_z$$
            3. De-padding normalization back to fractional basis:
               $$u = \frac{\mathrm{verts}_x - K_x}{N_x}, \quad v = \frac{\mathrm{verts}_y - K_y}{N_y}, \quad w = \frac{\mathrm{verts}_z - K_z}{N_z}$$
            4. Contravariant surface normal metric tensor transformation:
               $$\mathbf{N}_{\text{cart}} = \frac{\nabla_{\mathbf{u}} \rho \cdot \mathbf{A}^{-T}}{\|\nabla_{\mathbf{u}} \rho \cdot \mathbf{A}^{-T}\|}$$
        """
        self._require_legacy_geometry()
        if not _HAS_SKIMAGE:
            raise ImportError("scikit-image is required for Marching Cubes isosurface extraction.")

        vol_obj = self
        if interp_data or (interp_spacing is not None) or (interp_grid is not None) or (interp_zoom > 1.01):
            vol_obj = self.interpolate(grid=interp_grid, spacing=interp_spacing, zoom=interp_zoom)

        # Retrieve raw scalar field array: memory layout is (nz, ny, nx) mapping (z, y, x) axes
        data = vol_obj._get_target_data(target)
        nz, ny, nx = data.shape
        v_min, v_max = float(np.min(data)), float(np.max(data))

        if isovalue < v_min or isovalue > v_max:
            return {
                "num_vertices": 0,
                "num_faces": 0,
                "vertices": np.empty((0, 3), dtype=np.float32),
                "normals": np.empty((0, 3), dtype=np.float32),
                "faces": np.empty((0, 3), dtype=np.uint32),
                "values": np.empty((0,), dtype=np.float32),
                "surface_values": None,
                "cell_edges": self.get_cell_edges(),
                "bounds": {"min": v_min, "max": v_max},
                "atoms": self.get_periodic_atoms(shift=shift, buffer=buffer),
            }

        # Stage 1: In-situ cyclic roll directly on the primary unit cell grid [0, N)
        s_u = float(shift[0]) % 1.0
        s_v = float(shift[1]) % 1.0
        s_w = float(shift[2]) % 1.0
        has_shift = (abs(s_u) > 1e-6) or (abs(s_v) > 1e-6) or (abs(s_w) > 1e-6)

        if has_shift:
            shift_x = s_u * nx
            shift_y = s_v * ny
            shift_z = s_w * nz

            # Optimize integer shifts to preserve exact floating-point values without filter blur
            if (
                abs(shift_x - round(shift_x)) < 1e-4
                and abs(shift_y - round(shift_y)) < 1e-4
                and abs(shift_z - round(shift_z)) < 1e-4
            ):
                grid_shifted = np.roll(
                    data,
                    shift=(int(round(shift_z)), int(round(shift_y)), int(round(shift_x))),
                    axis=(0, 1, 2),
                )
            elif _HAS_SCIPY:
                # Use grid-wrap mode to preserve exact periodic torus geometry with cycle length N
                grid_shifted = ndimage.shift(
                    data,
                    shift=(shift_z, shift_y, shift_x),
                    mode="grid-wrap",
                    order=3,
                    prefilter=True,
                ).astype(np.float32)
            else:
                grid_shifted = np.roll(
                    data,
                    shift=(int(round(shift_z)), int(round(shift_y)), int(round(shift_x))),
                    axis=(0, 1, 2),
                )
        else:
            grid_shifted = data

        # Stage 2: Buffer padding and u=1.0 mirror plane closure applied after shifting
        buf_a = max(0.0, float(buffer[0]))
        buf_b = max(0.0, float(buffer[1]))
        buf_c = max(0.0, float(buffer[2]))

        pad_x_pre = int(np.ceil(buf_a * nx))
        pad_y_pre = int(np.ceil(buf_b * ny))
        pad_z_pre = int(np.ceil(buf_c * nz))

        pad_x_post = pad_x_pre + 1
        pad_y_post = pad_y_pre + 1
        pad_z_post = pad_z_pre + 1

        grid_buffered = np.pad(
            grid_shifted,
            ((pad_z_pre, pad_z_post), (pad_y_pre, pad_y_post), (pad_x_pre, pad_x_post)),
            mode="wrap",
        )

        # Stage 3: Marching Cubes surface extraction
        try:
            verts, faces, normals, _ = marching_cubes(
                grid_buffered, level=isovalue, allow_degenerate=False
            )
        except Exception:
            verts = np.empty((0, 3), dtype=np.float32)
            faces = np.empty((0, 3), dtype=np.uint32)
            normals = np.empty((0, 3), dtype=np.float32)

        if len(verts) == 0:
            return {
                "num_vertices": 0,
                "num_faces": 0,
                "vertices": np.empty((0, 3), dtype=np.float32),
                "normals": np.empty((0, 3), dtype=np.float32),
                "faces": np.empty((0, 3), dtype=np.uint32),
                "values": np.empty((0,), dtype=np.float32),
                "surface_values": None,
                "cell_edges": self.get_cell_edges(),
                "bounds": {"min": v_min, "max": v_max},
                "atoms": self.get_periodic_atoms(shift=shift, buffer=buffer),
            }

        # Stage 4: De-padding normalization back to fractional coordinates
        u = (verts[:, 2] - pad_x_pre) / float(nx)
        v = (verts[:, 1] - pad_y_pre) / float(ny)
        w = (verts[:, 0] - pad_z_pre) / float(nz)

        frac_coords = np.stack([u, v, w], axis=-1)

        # Stage 5: Map directly to Cartesian coordinates
        cart_verts = (frac_coords @ vol_obj.lattice + vol_obj.origin).astype(np.float32)

        # Stage 6: A marching-cubes normal is a covector in sample-index axes.
        # With r=(i/N) A, grad_r=rho_i diag(N) A^-T. Counts must be applied
        # before the reciprocal metric, including noncubic endpoint-free grids.
        inv_lat_t = np.linalg.inv(vol_obj.lattice).T
        orig_normals = np.stack([normals[:, 2], normals[:, 1], normals[:, 0]], axis=-1)
        cart_normals = (orig_normals * np.array([nx, ny, nz])) @ inv_lat_t
        lens = np.linalg.norm(cart_normals, axis=1, keepdims=True)
        cart_normals = (cart_normals / np.where(lens == 0, 1.0, lens)).astype(np.float32)

        faces_u32 = faces.astype(np.uint32)

        # Stage 7: Project ESP field values with shift correction
        surface_values = None
        if esp_field is not None:
            shift_cart = np.array([s_u, s_v, s_w], dtype=np.float32) @ vol_obj.lattice
            unshifted_cart_verts = cart_verts - shift_cart
            surface_values = esp_field.sample_at_coordinates(unshifted_cart_verts)
            vertex_values = surface_values
        else:
            vertex_values = np.full(len(cart_verts), isovalue, dtype=np.float32)

        return {
            "num_vertices": int(len(cart_verts)),
            "num_faces": int(len(faces_u32)),
            "vertices": cart_verts,
            "normals": cart_normals,
            "faces": faces_u32,
            "values": vertex_values,
            "surface_values": surface_values,
            "cell_edges": self.get_cell_edges(),
            "bounds": {"min": v_min, "max": v_max},
            "atoms": self.get_periodic_atoms(shift=shift, buffer=buffer),
        }
        
    def to_frontend_payload(
        self,
        isovalue: Optional[float] = None,
        iso_ratio: float = 0.16,
        target: str = "charge",
        dual_phase: bool = True,
        esp_field: Optional["VolumetricData"] = None,
        fft_factor: float = 1.0,
        interp_data: bool = False,
        interp_zoom: Optional[float] = None,
        interp_spacing: Optional[float] = None,
        interp_grid: Optional[Tuple[int, int, int]] = None,
        buffer: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        shift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        **kwargs: Any,
    ) -> Dict[str, Any]:
        r"""
        Serializes scalar fields, dual-phase isosurfaces, and periodic atom arrays into Base64 buffers.

        Passes fractional buffer and shift tuples directly to the extraction kernel,
        extracts positive/negative phase meshes, and packages synchronized atomic
        coordinates into the top-level payload dictionary.

        Args:
            isovalue (Optional[float]): Absolute physical isosurface threshold level.
            iso_ratio (float): Relative threshold fraction $\lambda \in (0, 1)$ of maximum bound. Defaults to 0.16.
            target (str): Target physical field channel ('charge', 'spin', 'spin_up', 'spin_down'). Defaults to "charge".
            dual_phase (bool): Whether to extract symmetric dual negative phase fields. Defaults to True.
            esp_field (Optional[VolumetricData]): Auxiliary electrostatic potential dataset.
            fft_factor (float): Real-space Fourier grid upsampling zoom factor. Defaults to 1.0.
            interp_data (bool): Enforces FFT interpolation pass before meshing. Defaults to False.
            interp_zoom (Optional[float]): Explicit FFT zoom multiplier override.
            interp_spacing (Optional[float]): Explicit real-space grid spacing in Angstroms ($\text{\AA}$).
            interp_grid (Optional[Tuple[int, int, int]]): Explicit target grid shape $(N_x, N_y, N_z)$.
            buffer (Tuple[float, float, float]): Fractional boundary extension $(\delta_a, \delta_b, \delta_c)$.
            shift (Tuple[float, float, float]): Fractional origin cyclic shift $(\Delta u, \Delta v, \Delta w)$.
            **kwargs: Arbitrary keyword sink for backward compatibility.

        Returns:
            Dict[str, Any]: High-throughput binary serialization payload formatted for WebGL renderers.
        """
        effective_zoom = interp_zoom if interp_zoom is not None else fft_factor
        if interp_data or (effective_zoom > 1.01) or (interp_spacing is not None) or (interp_grid is not None):
            vol = self.interpolate(new_grid=interp_grid, spacing=interp_spacing, zoom=effective_zoom)
        else:
            vol = self

        bound_ref = vol.bound_abs
        target_iso = isovalue if isovalue is not None else (abs(iso_ratio) * bound_ref)

        pos_payload = None
        neg_payload = None

        # Extract positive phase mesh with pass-through buffer and shift parameters
        pos_res = vol.extract_isosurface(
            isovalue=target_iso,
            target=target,
            esp_field=esp_field,
            interp_data=False,
            interp_zoom=1.0,
            buffer=buffer,
            shift=shift,
        )
        if pos_res["num_vertices"] > 0:
            pos_payload = {
                "num_vertices": pos_res["num_vertices"],
                "num_faces": pos_res["num_faces"],
                "vertices_b64": base64.b64encode(pos_res["vertices"].tobytes()).decode("ascii"),
                "normals_b64": base64.b64encode(pos_res["normals"].tobytes()).decode("ascii"),
                "faces_b64": base64.b64encode(pos_res["faces"].tobytes()).decode("ascii"),
                "values_b64": base64.b64encode(pos_res["values"].tobytes()).decode("ascii"),
                "esp_values_b64": (
                    base64.b64encode(pos_res["surface_values"].tobytes()).decode("ascii")
                    if pos_res["surface_values"] is not None
                    else None
                ),
            }

        # Check for bipolar physical channels containing negative values
        active_target_data = vol._get_target_data(target)
        target_v_min = float(np.min(active_target_data))
        target_has_negative = bool(target_v_min < -1e-5)

        # Dynamic negative phase extraction using active channel field
        if dual_phase and target_has_negative:
            neg_data = -active_target_data
            vol_neg = VolumetricData(
                vol.structure,
                neg_data,
                origin=vol.origin,
                data_type="charge",
                suppress_warnings=True,
            )
            neg_res = vol_neg.extract_isosurface(
                isovalue=target_iso,
                target="charge",
                esp_field=esp_field,
                interp_data=False,
                interp_zoom=1.0,
                buffer=buffer,
                shift=shift,
            )
            if neg_res["num_vertices"] > 0:
                # Invert scalar values back to true negative magnitudes
                neg_res["values"] = -neg_res["values"]
                neg_payload = {
                    "num_vertices": neg_res["num_vertices"],
                    "num_faces": neg_res["num_faces"],
                    "vertices_b64": base64.b64encode(neg_res["vertices"].tobytes()).decode("ascii"),
                    "normals_b64": base64.b64encode(neg_res["normals"].tobytes()).decode("ascii"),
                    "faces_b64": base64.b64encode(neg_res["faces"].tobytes()).decode("ascii"),
                    "values_b64": base64.b64encode(neg_res["values"].tobytes()).decode("ascii"),
                    "esp_values_b64": (
                        base64.b64encode(neg_res["surface_values"].tobytes()).decode("ascii")
                        if neg_res["surface_values"] is not None
                        else None
                    ),
                }

        # Compute cyclically shifted atomic coordinates and buffer replicas
        periodic_atoms = self.get_periodic_atoms(shift=shift, buffer=buffer)

        return {
            "isovalue": target_iso,
            "target": target,
            "bound_abs": bound_ref,
            "is_bipolar": target_has_negative,
            "val_min": float(np.min(active_target_data)),
            "val_max": float(np.max(active_target_data)),
            "bounds": {
                "min": float(np.min(active_target_data)),
                "max": float(np.max(active_target_data)),
            },
            "has_esp": esp_field is not None,
            "esp_min": esp_field.val_min if esp_field else None,
            "esp_max": esp_field.val_max if esp_field else None,
            "grid_dim": list(vol.grid),
            "cell_edges": self.get_cell_edges(),
            "buffer": list(buffer),
            "shift": list(shift),
            "atoms": periodic_atoms,
            "num_vertices": pos_payload["num_vertices"] if pos_payload else 0,
            "num_faces": pos_payload["num_faces"] if pos_payload else 0,
            "vertices_b64": pos_payload["vertices_b64"] if pos_payload else "",
            "normals_b64": pos_payload["normals_b64"] if pos_payload else "",
            "faces_b64": pos_payload["faces_b64"] if pos_payload else "",
            "values_b64": pos_payload["values_b64"] if pos_payload else "",
            "pos_phase": pos_payload,
            "neg_phase": neg_payload,
        }
    
    # =========================================================================
    # Arbitrary Miller Plane (hkl) Slice & 3D Vector Contours
    # =========================================================================

    def extract_miller_slice(
        self,
        h: int = 0,
        k: int = 0,
        l: int = 1,
        offset: float = 0.5,
        num_contours: int = 16,
        resolution: int = 256,
        target: str = "charge",
    ) -> Dict[str, Any]:
        """Function: Sample a fixed Miller plane of the periodic scalar field.

        Args:
            h: First Miller index.
            k: Second Miller index.
            l: Third Miller index.
            offset: Plane position within the original cell projection, in [0, 1].
            num_contours: Number of scalar contour levels.
            resolution: Number of sample nodes along each in-plane axis.
            target: Scalar channel to sample.
        Returns:
            dict: Plane frame, scalar nodes, ranges, and float32 Cartesian contour endpoints.
            line_segments_2d is a flat float64 list (u0,v0,u1,v1 per segment), in
            angstrom, projected from the published 3D endpoints using the full frame.
        Raises:
            ValueError: The host lattice is nonfinite or has no usable inverse,
            including when all three Miller indices are zero.
        Usage:
            section = field.extract_miller_slice(h=1, k=1, l=0)
        Numerical profile: The signed Miller normal is computed from the max-scaled
        pivoted inverse of A, then normalized without volume or absolute-length cutoffs.
        Only zero hkl selects z. Float32 published endpoints retain full-double frame/FMA
        projection for line_segments_2d. Inputs are unchanged.
        """
        return self._extract_display_miller_slice(
            h, k, l, offset, num_contours, resolution, target)

    def _extract_display_miller_slice(
        self,
        h: int = 0,
        k: int = 0,
        l: int = 1,
        offset: float = 0.5,
        num_contours: int = 16,
        resolution: int = 256,
        target: str = "charge",
        shift=(0.0, 0.0, 0.0),
        buffer=(0.0, 0.0, 0.0),
        fft_factor=1.0,
    ) -> Dict[str, Any]:
        """Function: Sample a fixed Miller plane of the periodic scalar field.

        Args:
            h: First Miller index.
            k: Second Miller index.
            l: Third Miller index.
            offset: Plane position within the original cell projection, in [0, 1].
            num_contours: Number of scalar contour levels.
            resolution: Number of sample nodes along each in-plane axis.
            target: Scalar channel to sample.
            shift: Periodic fractional translation, applied after refinement.
            buffer: Fractional extension of the displayed cell on each axis.
            fft_factor: Fourier refinement factor shared with the isosurface.
        Returns:
            dict: Plane frame, scalar nodes, ranges, and float32 Cartesian contour endpoints.
            line_segments_2d is a flat float64 list (u0,v0,u1,v1 per segment), in
            angstrom, projected from the published 3D endpoints using the full frame.
        Usage:
            section = field._extract_display_miller_slice(buffer=(0.2, 0, 0))
        """
        if not _HAS_SCIPY or not _HAS_SKIMAGE:
            raise ImportError("scipy and scikit-image are required for Miller slice and contour extraction.")

        from scipy import ndimage
        from scipy.interpolate import RegularGridInterpolator

        field = self.interpolate(zoom=fft_factor) if fft_factor > 1.01 else self
        data = field._get_target_data(target)
        fractions = np.asarray(shift, dtype=float) % 1.0
        if np.any(np.abs(fractions) > 1e-6):
            offsets = fractions[::-1] * np.asarray(data.shape)
            if np.all(np.abs(offsets - np.round(offsets)) < 1e-4):
                data = np.roll(data, np.round(offsets).astype(int),
                               axis=(0, 1, 2))
            else:
                data = ndimage.shift(data, offsets, mode="grid-wrap", order=3,
                                     prefilter=True).astype(np.float32)
        lattice = np.asarray(self.lattice, dtype=np.float64)
        if not np.isfinite(lattice).all():
            raise ValueError("Grid steps must be independent")
        try:
            inv_lat = np.linalg.inv(lattice)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Grid steps must be independent") from exc
        if not np.isfinite(inv_lat).all():
            raise ValueError("Grid steps must be independent")
        a, b, c = lattice[0], lattice[1], lattice[2]

        indices = np.asarray([h, k, l], dtype=float)
        index_scale = float(np.max(np.abs(indices)))
        if index_scale == 0:
            norm_vec = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            lattice_scale = float(np.max(np.abs(lattice)))
            try:
                inverse_scaled = np.linalg.inv(lattice / lattice_scale)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Grid steps must be independent") from exc
            norm_vec = _miller_unit(row_map(indices / index_scale, inverse_scaled.T))

        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        if abs(float(norm_vec[2])) < 0.9:
            v_proj = z_axis - float(np.dot(z_axis, norm_vec)) * norm_vec
            v_len = float(np.linalg.norm(v_proj))
            v_dir = _miller_unit(v_proj) if v_len > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            u_dir = np.cross(v_dir, norm_vec)
            u_dir = _miller_unit(u_dir)
        else:
            u_proj = x_axis - float(np.dot(x_axis, norm_vec)) * norm_vec
            u_len = float(np.linalg.norm(u_proj))
            u_dir = _miller_unit(u_proj) if u_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            v_dir = np.cross(norm_vec, u_dir)
            v_dir = _miller_unit(v_dir)

        unit_corners = [
            np.zeros(3, dtype=np.float64), a, b, c,
            a + b, a + c, b + c, a + b + c
        ]
        projections = [float(np.dot(pt, norm_vec)) for pt in unit_corners]
        min_proj, max_proj = min(projections), max(projections)

        origin = np.asarray(getattr(self, "origin", [0.0, 0.0, 0.0]), dtype=np.float64)
        cell_center = 0.5 * (a + b + c) + origin
        target_proj = (float(np.dot(origin, norm_vec)) + min_proj
                       + float(np.clip(offset, 0.0, 1.0))
                       * (max_proj - min_proj))
        plane_center = cell_center + (target_proj - float(np.dot(cell_center, norm_vec))) * norm_vec

        max_dim = float(max(np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)) * 2.0)

        bounds = np.maximum(np.asarray(buffer, dtype=float), 0.0)
        if np.any(bounds > 0):
            corners = np.array([
                [u, v, w]
                for u in (-bounds[0], 1 + bounds[0])
                for v in (-bounds[1], 1 + bounds[1])
                for w in (-bounds[2], 1 + bounds[2])
            ]) @ lattice + origin
            relative = corners - plane_center
            max_dim = max(max_dim, 2 * float(np.max(np.abs(
                relative @ np.column_stack((u_dir, v_dir))))))

        u_lin = np.linspace(-0.5, 0.5, resolution, dtype=np.float64) * max_dim
        v_lin = np.linspace(-0.5, 0.5, resolution, dtype=np.float64) * max_dim
        U_grid, V_grid = np.meshgrid(u_lin, v_lin, indexing="xy")

        pts_cart = (
            plane_center[None, None, :]
            + U_grid[..., None] * u_dir[None, None, :]
            + V_grid[..., None] * v_dir[None, None, :]
        )

        # Calculate fractional crystal coordinates: cart = frac @ lattice  =>  frac = cart @ inv(lattice)
        frac_pts = (pts_cart - origin) @ inv_lat

        # Strictly wrap fractional coordinates to [0.0, 1.0] using periodic continuous modulo
        # Adding an infinitesimal offset prevents floating-point edge bounce exactly at 1.0
        frac_wrapped = np.mod(frac_pts, 1.0)

        nz, ny, nx = data.shape

        # Construct a periodic padded grid by stitching the 0-th index layer to the end of each axis
        # This guarantees C0-continuous seamless boundaries for [0.0, 1.0] coordinates
        padded_data = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode="wrap")

        grid_z = np.linspace(0.0, 1.0, nz + 1, endpoint=True, dtype=np.float64)
        grid_y = np.linspace(0.0, 1.0, ny + 1, endpoint=True, dtype=np.float64)
        grid_x = np.linspace(0.0, 1.0, nx + 1, endpoint=True, dtype=np.float64)

        interpolator = RegularGridInterpolator(
            (grid_z, grid_y, grid_x),
            padded_data,
            method="linear",
            bounds_error=False,
            fill_value=None
        )

        # Prepare query coordinates in (z, y, x) order matching data shape
        query_points = np.stack([
            frac_wrapped[..., 2],
            frac_wrapped[..., 1],
            frac_wrapped[..., 0]
        ], axis=-1)

        slice_2d = interpolator(query_points).astype(np.float32)

        if not getattr(self, "has_negative", False) and getattr(self, "_val_min", 0.0) >= -1e-5:
            slice_2d = np.clip(slice_2d, 0.0, None)

        s_min, s_max = float(np.min(slice_2d)), float(np.max(slice_2d))
        s_bound = float(max(abs(s_min), abs(s_max)))

        has_neg = getattr(self, "has_negative", False) or getattr(self, "is_bipolar", False)
        if has_neg:
            half = max(1, num_contours // 2)
            levels = np.concatenate([
                np.linspace(-s_bound * 0.85, -s_bound * 0.06, half),
                np.linspace(s_bound * 0.06, s_bound * 0.85, half)
            ])
        else:
            levels = np.linspace(s_min + (s_max - s_min) * 0.05, s_max * 0.95, num_contours)

        line_segments_3d: List[float] = []
        for lvl in levels:
            if lvl < s_min or lvl > s_max:
                continue
            try:
                contours = measure.find_contours(slice_2d, level=float(lvl))
            except Exception:
                continue

            for path in contours:
                if len(path) < 2:
                    continue
                r_coords, c_coords = path[:, 0], path[:, 1]
                u_vals = ((c_coords / (resolution - 1.0)) - 0.5) * max_dim
                v_vals = ((r_coords / (resolution - 1.0)) - 0.5) * max_dim

                pts_3d = (
                    plane_center[None, :]
                    + u_vals[:, None] * u_dir[None, :]
                    + v_vals[:, None] * v_dir[None, :]
                ).astype(np.float32)

                for i in range(len(pts_3d) - 1):
                    p0, p1 = pts_3d[i], pts_3d[i + 1]
                    line_segments_3d.extend([p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]])

        rounded_endpoints = np.asarray(line_segments_3d, dtype=np.float32).reshape(-1, 3)
        relative_endpoints = rounded_endpoints.astype(np.float64) - plane_center
        projection = np.column_stack([u_dir, v_dir, np.zeros(3)])
        line_segments_2d = row_map(relative_endpoints, projection)[:, :2].ravel().tolist()
        return {
            "plane_center": plane_center.astype(np.float32),
            "plane_u": u_dir.astype(np.float32),
            "plane_v": v_dir.astype(np.float32),
            "plane_normal": norm_vec.astype(np.float32),
            "max_dim": max_dim,
            "slice_2d": slice_2d,
            "line_segments_3d": np.array(line_segments_3d, dtype=np.float32),
            "val_min": s_min,
            "val_max": s_max,
            "bound_abs": s_bound,
            "is_bipolar": has_neg,
            "line_segments_2d": line_segments_2d,
        }

    # =========================================================================
    # Charge Algebra & Operator Overloading
    # =========================================================================

    def difference_charge_density(self, other: "VolumetricData") -> "VolumetricData":
        """Calculates deformation charge density delta_rho = self - other."""
        return self - other

    def __add__(self, other: Union["VolumetricData", float, int]) -> "VolumetricData":
        return self._arithmetic_op(other, np.add)

    def __radd__(self, other: Union[float, int]) -> "VolumetricData":
        return self.__add__(other)

    def __sub__(self, other: Union["VolumetricData", float, int]) -> "VolumetricData":
        return self._arithmetic_op(other, np.subtract)

    def __rsub__(self, other: Union[float, int]) -> "VolumetricData":
        res = self._arithmetic_op(other, np.subtract)
        return VolumetricData(
            self.structure.copy(), -res.data, res.spin_data, self.origin.copy(),
            self.data_type, self.filename, self._suppress_warnings
        )

    def __mul__(self, other: Union["VolumetricData", float, int]) -> "VolumetricData":
        return self._arithmetic_op(other, np.multiply)

    def __rmul__(self, other: Union[float, int]) -> "VolumetricData":
        return self.__mul__(other)

    def __truediv__(self, other: Union["VolumetricData", float, int]) -> "VolumetricData":
        return self._arithmetic_op(other, np.true_divide)

    def __neg__(self) -> "VolumetricData":
        return VolumetricData(
            self.structure.copy(), -self.data, -self.spin_data if self.is_spin_polarized else None,
            self.origin.copy(), self.data_type, self.filename, self._suppress_warnings
        )

    def _arithmetic_op(self, other: Union["VolumetricData", float, int], op) -> "VolumetricData":
        if hasattr(self, '_dataset') or (isinstance(other, VolumetricData) and hasattr(other, '_dataset')):
            raise ValueError('Legacy arithmetic cannot preserve typed field channels and geometry.')

        if isinstance(other, (int, float, np.floating, np.integer)):
            res_data = op(self.data, other).astype(np.float32)
            res_spin = op(self.spin_data, other).astype(np.float32) if self.is_spin_polarized else None
            return VolumetricData(
                self.structure.copy(), res_data, res_spin, self.origin.copy(),
                self.data_type, self.filename, self._suppress_warnings
            )

        if not isinstance(other, VolumetricData):
            raise TypeError(f"Unsupported operand type for VolumetricData: {type(other)}")

        if self.grid != other.grid:
            other_aligned = other.interpolate(new_grid=self.grid)
        else:
            other_aligned = other

        res_data = op(self.data, other_aligned.data).astype(np.float32)
        res_spin = None
        if self.is_spin_polarized and other_aligned.is_spin_polarized:
            res_spin = op(self.spin_data, other_aligned.spin_data).astype(np.float32)

        return VolumetricData(
            self.structure.copy(), res_data, res_spin, self.origin.copy(),
            self.data_type, self.filename, self._suppress_warnings
        )


# ==============================================================================
# 2. VolumetricVisualizer (Dedicated Rendering Engine & WebGL Studio)
# ==============================================================================

class VolumetricVisualizer:
    r"""
    Compatibility entry for optional volumetric plotters in tools.atomkit.
    Pure numerical STM analysis lives in fields.volumetric_analysis.

    Features:
    - Launch interactive browser-based WebGL Studio.
    - Arbitrary Miller (hkl) continuous slice plotting with bicubic spline contour overlays.
    - Orthogonal 2D slices with atomic coordinate projection.
    - Constant-current Scanning Tunneling Microscopy (STM) height topography simulation.
    - Publication-ready planar average and macroscopic sliding averages.
    - Interactive 3D Plotly isosurface engine with dual-phase color separation.
    """

    CPK_COLORS = {
        "H": "#FFFFFF", "C": "#909090", "N": "#3050F8", "O": "#FF0D0D",
        "F": "#90E050", "P": "#FF8000", "S": "#FFFF30", "Cl": "#1FF01F",
        "Fe": "#E06633", "Mo": "#9333EA", "Si": "#DAA520", "X": "#CCCCCC"
    }

    def __init__(self, vol_data: VolumetricData):
        self.vol = vol_data

    # =========================================================================
    # 2D Orthogonal Slice & Atomic Overlays
    # =========================================================================

    def plot_slice(
        self,
        axis: str = "z",
        index: int = 0,
        target: str = "charge",
        save_path: Optional[str] = None,
        show_atoms: bool = False,
        atom_tolerance: float = 0.5,
        cmap: str = "viridis",
    ) -> None:
        """Renders an orthogonal 2D slice with optional in-plane atomic projections."""
        import matplotlib.pyplot as plt

        data = self.vol.slice(axis, index, target)
        # ZYX storage leaves (vertical, horizontal) image axes after slicing.
        # For instance, a Z cut has shape (Ny, Nx) and imshow expects (Y, X).
        u, v = "xyz".replace(axis.lower(), "")
        lengths = np.linalg.norm(self.vol.lattice, axis=1)
        extent = [0., lengths["xyz".index(u)], 0., lengths["xyz".index(v)]]
        fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
        image = ax.imshow(
            data, origin="lower", cmap=cmap, aspect="auto", extent=extent
        )
        fig.colorbar(image, ax=ax, label=target)
        if show_atoms:
            self._plot_atoms_on_slice(ax, axis, index, atom_tolerance)
        ax.set_xlabel(f"{u.upper()} (Angstrom)")
        ax.set_ylabel(f"{v.upper()} (Angstrom)")
        ax.set_title(f"Slice {axis.upper()} = {index}")
        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        plt.show()

    def _plot_atoms_on_slice(self, ax, axis: str, index: int, tol: float) -> None:
        """Helper to overlay atomic species within tolerance onto a 2D slice."""
        from tools.atomkit.volumetric_plotter import _plot_atoms_on_slice

        return _plot_atoms_on_slice(self, ax=ax, axis=axis, index=index, tol=tol)

    # =========================================================================
    # Arbitrary Miller (hkl) Slice & Vector Contour Engine
    # =========================================================================

    def plot_miller_slice(
        self,
        h: int = 0,
        k: int = 0,
        l: int = 1,
        offset: float = 0.5,
        num_contours: int = 16,
        resolution: int = 384,
        cmap: str = "jet",
        show_contours: bool = True,
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Renders an arbitrary crystal plane cut with continuous pseudocolor and vector contours."""
        from tools.atomkit.volumetric_plotter import plot_miller_slice

        return plot_miller_slice(
            self,
            h=h,
            k=k,
            l=l,
            offset=offset,
            num_contours=num_contours,
            resolution=resolution,
            cmap=cmap,
            show_contours=show_contours,
            save_path=save_path,
            show_plot=show_plot,
        )

    # =========================================================================
    # Planar and Macroscopic Sliding Averages
    # =========================================================================

    def plot_planar_average(
        self, axis: str = "z", target: str = "charge", save_path: Optional[str] = None
    ) -> None:
        """Plots the 1D integrated planar average along a specified axis."""
        from tools.atomkit.volumetric_plotter import plot_planar_average

        return plot_planar_average(self, axis=axis, target=target, save_path=save_path)

    def plot_macroscopic_average(
        self,
        axis: str = "z",
        target: str = "potential",
        window_length: Optional[float] = None,
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Overlays macroscopic sliding average over planar average."""
        from tools.atomkit.volumetric_plotter import plot_macroscopic_average

        return plot_macroscopic_average(
            self,
            axis=axis,
            target=target,
            window_length=window_length,
            save_path=save_path,
            show_plot=show_plot,
        )

    # =========================================================================
    # STM Topography Height Map Simulation
    # =========================================================================

    def plot_stm(
        self,
        isovalue: float = 1e-4,
        axis: str = "z",
        search_from: str = "top",
        cmap: str = "afmhot",
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Renders an STM-simulated 2D topology height map based on constant charge isovalues."""
        from tools.atomkit.volumetric_plotter import plot_stm

        return plot_stm(
            self,
            isovalue=isovalue,
            axis=axis,
            search_from=search_from,
            cmap=cmap,
            save_path=save_path,
            show_plot=show_plot,
        )

    def _compute_stm_heights(
        self, isovalue: float, axis: str, search_from: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Internal helper calculating constant-current tip heights for STM."""
        from canvas.geometry.fields.volumetric_analysis import calculate_stm_height_map

        return calculate_stm_height_map(self.vol, isovalue, axis, search_from)

    # =========================================================================
    # Basic Plotly 3D HTML Isosurface Export
    # =========================================================================

    def plot_3d(
        self,
        isovalue: float = 0.1,
        target: str = "charge",
        save_path: Optional[str] = None,
        show_plot: bool = True,
        supercell: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        """Generates an interactive 3D HTML plot of the field isosurface."""
        import plotly.graph_objects as go

        field = self.vol.expand_grid(supercell) if supercell else self.vol
        data = field._get_target_data(target)
        # The voxel index (x, y, z) labels data[z, y, x]. Keep the same
        # flattening order for all four arrays, including non-cubic grids.
        z, y, x = np.indices(data.shape)
        surface = go.Isosurface(
            x=x.ravel(), y=y.ravel(), z=z.ravel(), value=data.ravel(),
            isomin=isovalue, isomax=isovalue, surface_count=1, opacity=0.6,
            caps=dict(x_show=False, y_show=False),
        )
        fig = go.Figure(data=surface)
        fig.update_layout(title=f"3D Isosurface ({target} @ {isovalue})")
        if save_path:
            fig.write_html(save_path)
        if show_plot:
            fig.show()

    # =========================================================================
    # Interactive 3D Plotly Isosurface Engine with Dual-Phase Sliders
    # =========================================================================

    def plot_plotly_interactive(
        self,
        isovalue: float = 0.01,
        isovalue_range: Union[bool, Tuple[Optional[float], Optional[float], int]] = True,
        dual_mode: bool = False,
        target: str = "charge",
        interp_data: bool = False,
        interp_spacing: Optional[float] = None,
        interp_zoom: float = 2.0,
        show_atoms: bool = True,
        show_cell: bool = True,
        pos_color: str = "#f59e0b",
        neg_color: str = "#06b6d4",
        opacity: float = 0.85,
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> Any:
        """Interactive 3D isosurface viewer with metric-corrected normals and threshold sliders."""
        from tools.atomkit.volumetric_plotter import plot_plotly_interactive

        return plot_plotly_interactive(
            self,
            isovalue=isovalue,
            isovalue_range=isovalue_range,
            dual_mode=dual_mode,
            target=target,
            interp_data=interp_data,
            interp_spacing=interp_spacing,
            interp_zoom=interp_zoom,
            show_atoms=show_atoms,
            show_cell=show_cell,
            pos_color=pos_color,
            neg_color=neg_color,
            opacity=opacity,
            save_path=save_path,
            show_plot=show_plot,
        )


# ==============================================================================
# 3. VolumetricReader (Dedicated I/O Input Engine with Format Registry)
# ==============================================================================

class VolumetricReader:
    r"""
    Static factory facade for loading and parsing multi-format 3D volumetric field datasets.

    Features a format dispatch registry, intelligent file sniffing, unit conversions,
    and automatic mapping into canonical NumPy $(N_z, N_y, N_x)$ memory layout.
    Supports VASP (CHGCAR / LOCPOT / ELFCAR / PARCHG), Gaussian Cube (.cube),
    XCrySDen (.xsf / .bxsf), CASTEP (.den_fmt / .chdiff), and Quantum ESPRESSO (.pp).
    """

    _format_readers = {
        "vasp": "_from_vasp",
        "cube": "_from_cube",
        "xsf": "_from_xsf",
        "castep": "_from_castep",
        "qe": "_from_qe",
    }

    _format_aliases = {
        "chgcar": "vasp",
        "locpot": "vasp",
        "elfcar": "vasp",
        "parchg": "vasp",
        "aeccar": "vasp",
        "cub": "cube",
        "den_fmt": "castep",
        "chdiff": "castep",
        "pp": "qe",
    }

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        """Returns an alphabetically sorted list of canonical supported format identifiers."""
        from canvas.geometry.io.volumetric.capabilities import FORMATS
        return sorted(k for k,v in FORMATS.items() if v["read"])

    @classmethod
    def from_file(
        cls,
        filepath: Union[str, Path],
        fmt: Optional[str] = None,
        suppress_warnings: bool = False,
        force_charge_type: Optional[bool] = None,
    ) -> VolumetricData:
        """Universal entry point for parsing any supported 3D volumetric data file."""
        path_str = str(filepath)
        if not os.path.isfile(path_str):
            raise FileNotFoundError(f"Target volumetric file not found: {path_str}")

        from canvas.geometry.io.volumetric.api import detect_format, read_field
        detected = detect_format(path_str, fmt)
        if detected is not None:
            return VolumetricData.from_dataset(read_field(path_str, format=fmt))

        if fmt is None and not cls._is_volumetric_data(path_str):
            raise ValueError(f"File '{path_str}' is not a recognized 3D volumetric field format.")

        raw_fmt = fmt.lower() if fmt else cls._infer_format(path_str)
        canonical_fmt = cls._format_aliases.get(raw_fmt, raw_fmt)

        reader_name = cls._format_readers.get(canonical_fmt)
        if not reader_name or not hasattr(cls, reader_name):
            raise NotImplementedError(
                f"Reader for format '{raw_fmt}' (canonical: '{canonical_fmt}') is not implemented."
            )

        if canonical_fmt == 'vasp' and raw_fmt in ('elfcar','locpot','chgcar','parchg','aeccar'):
            from canvas.geometry.io.volumetric import vasp
            return VolumetricData.from_dataset(vasp.read(path_str, kind=raw_fmt.upper()))
        reader_func = getattr(cls, reader_name)
        return reader_func(
            path_str,
            suppress_warnings=suppress_warnings,
            force_charge_type=force_charge_type,
        )

    @classmethod
    def _infer_format(cls, filepath: str) -> str:
        """Infers file format from file extension suffixes and signature keywords."""
        ext = filepath.lower()
        if ext.endswith((".cube", ".cub")):
            return "cube"
        elif ext.endswith(".xsf"):
            return "xsf"
        elif ext.endswith((".den_fmt", ".chdiff")):
            return "castep"

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                header_lines = [f.readline() for _ in range(25)]
                head_text = "".join(header_lines).upper()

                if "DATAGRID_3D" in head_text or "BEGIN_DATAGRID_3D" in head_text:
                    return "xsf"
                elif "BEGIN HEADER" in head_text and "REAL LATTICE" in head_text:
                    return "castep"
                elif "CRYSTAL AXES" in head_text or "CELL_PARAMETERS" in head_text:
                    return "qe"

                if len(header_lines) >= 3:
                    l3 = header_lines[2].split()
                    if len(l3) >= 4 and l3[0].lstrip("-").isdigit():
                        return "cube"
        except Exception:
            pass

        return "vasp"

    @staticmethod
    def _is_volumetric_data(filepath: str) -> bool:
        """Validates whether a target file contains recognized 3D scalar field headers."""
        if not os.path.isfile(filepath):
            return False

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                header_lines = [f.readline().strip() for _ in range(25)]
                header_str = "\n".join(header_lines).upper()
                if "BANDGRID" in header_str or filepath.lower().endswith(".bxsf"):
                    return False

                if "BEGIN_DATAGRID_3D" in header_str or "DATAGRID_3D" in header_str:
                    return True

                if "BEGIN HEADER" in header_str and "REAL LATTICE" in header_str:
                    return True

                if "CRYSTAL AXES" in header_str or "3D GRID" in header_str:
                    return True

                if len(header_lines) >= 3:
                    t_l3 = header_lines[2].split()
                    if len(t_l3) == 4 and t_l3[0].lstrip("-").isdigit():
                        return True

                scale = float(header_lines[1].split()[0])
                if scale <= 0:
                    return False

                t_l6 = header_lines[5].split()
                s_line = 8 if t_l6[0].isalpha() else 7
                if header_lines[s_line - 1].lower().startswith("s"):
                    s_line += 1

                c_data = header_lines[6].split() if t_l6[0].isalpha() else t_l6
                counts = [int(x) for x in c_data]
                tot_atoms = sum(counts)

                f.seek(0)
                for _ in range(s_line + tot_atoms):
                    next(f)

                for _ in range(5):
                    line = next(f).strip()
                    parts = line.split()
                    if len(parts) == 3 and all(p.isdigit() for p in parts):
                        return True
        except Exception:
            return False

        return False

    @classmethod
    def _from_vasp(
        cls, filepath: str, suppress_warnings: bool = False, force_charge_type: Optional[bool] = None
    ) -> VolumetricData:
        return cls.from_chgcar(filepath, suppress_warnings=suppress_warnings, force_charge_type=force_charge_type)

    @classmethod
    def _from_cube(
        cls, filepath: str, suppress_warnings: bool = False, **kwargs
    ) -> VolumetricData:
        return cls.from_cube(filepath, suppress_warnings=suppress_warnings)

    @classmethod
    def _from_xsf(
        cls, filepath: str, suppress_warnings: bool = False, **kwargs
    ) -> VolumetricData:
        return cls.from_xsf(filepath, suppress_warnings=suppress_warnings)

    @classmethod
    def _from_castep(
        cls, filepath: str, suppress_warnings: bool = False, **kwargs
    ) -> VolumetricData:
        return cls.from_castep(filepath, suppress_warnings=suppress_warnings)

    @classmethod
    def _from_qe(
        cls, filepath: str, suppress_warnings: bool = False, **kwargs
    ) -> VolumetricData:
        return cls.from_qe_pp(filepath, suppress_warnings=suppress_warnings)

    @classmethod
    def from_chgcar(
        cls,
        filepath: str,
        suppress_warnings: bool = False,
        force_charge_type: Optional[bool] = None,
    ) -> VolumetricData:
        r"""
        Parses VASP volumetric datasets with volume normalization and spin channel extraction.
        """
        from canvas.geometry.io.volumetric import vasp
        name = Path(filepath).name.upper()
        kind = next((k for k in ('ELFCAR','LOCPOT','AECCAR','PARCHG','CHGCAR','CHG') if k in name), 'CHGCAR')
        if force_charge_type is not None and kind != 'ELFCAR':
            kind = 'CHGCAR' if force_charge_type else 'LOCPOT'
        return VolumetricData.from_dataset(vasp.read(filepath, kind=kind))

    @classmethod
    def from_cube(
        cls,
        filepath: str,
        suppress_warnings: bool = False,
    ) -> VolumetricData:
        """Parses Gaussian Cube format, converting Bohr coordinates and voxel steps into Angstroms."""
        from canvas.geometry.io.volumetric import cube
        return VolumetricData.from_dataset(cube.read(filepath))

    @classmethod
    def from_xsf(
        cls,
        filepath: str,
        suppress_warnings: bool = False,
    ) -> VolumetricData:
        """Parses XCrySDen DATAGRID_3D format files."""
        from canvas.geometry.io.volumetric import xsf
        return VolumetricData.from_dataset(xsf.read(filepath))

    @classmethod
    def from_castep(
        cls,
        filepath: str,
        suppress_warnings: bool = False,
    ) -> VolumetricData:
        """Parses CASTEP formatted charge density and difference density files."""
        from canvas.geometry.io.volumetric import castep
        return VolumetricData.from_dataset(castep.read(filepath))

    @classmethod
    def from_qe_pp(
        cls,
        filepath: str,
        suppress_warnings: bool = False,
    ) -> VolumetricData:
        """Parses Quantum ESPRESSO post-processing 3D scalar fields."""
        from canvas.geometry.io.volumetric import qe
        return VolumetricData.from_dataset(qe.read(filepath))


# ==============================================================================
# 4. VolumetricWriter (Dedicated I/O Output Engine with Format Registry)
# ==============================================================================

class VolumetricWriter:
    """
    Static factory facade for exporting 3D volumetric fields to various file formats.
    """

    _format_writers = {
        "vasp": "_to_vasp",
        "cube": "_to_cube",
        "json": "_to_json",
        "csv": "_to_csv",
        "xsf": "_to_xsf",
    }

    _format_aliases = {
        "chgcar": "vasp",
        "locpot": "vasp",
        "cub": "cube",
    }

    def __init__(self, vol_data: VolumetricData):
        self.vol = vol_data

    @classmethod
    def get_supported_export_formats(cls) -> List[str]:
        return sorted(set(cls._format_writers) | {"npz", "hdf5"})

    def to_string(self, fmt: str = "cube", target: str = "charge") -> str:
        """Generates a formatted text string stream in memory without writing to disk."""
        raw_fmt = fmt.lower()
        canonical_fmt = self._format_aliases.get(raw_fmt, raw_fmt)

        writer_method_name = self._format_writers.get(canonical_fmt)
        if not writer_method_name or not hasattr(self, writer_method_name):
            raise NotImplementedError(f"Writer for format '{raw_fmt}' is not implemented.")

        writer_func = getattr(self, writer_method_name)
        return writer_func(target=target)

    def _typed_text(self, fmt, target):
        """Function: Serialize source channels through the typed format adapter.
        Args: fmt: Format; target: Legacy alias or channel ID.
        Returns: Text. Usage: writer._typed_text('cube', 'charge').
        """
        from importlib import import_module
        dataset = self.vol.to_dataset()
        selected = None
        if target not in ('charge','density','total'):
            if target not in dataset.channels:
                raise ValueError('Select an explicit source channel for field export.')
            selected = [target]
        text, report = import_module('canvas.geometry.io.volumetric.' + fmt).to_string(dataset, channels=selected)
        self.last_export_report = report
        return text

    def to_pdb_string(self) -> str:
        """Function: Serialize host geometry in the conventional PDB cell frame.

        Returns:
            str: CRYST1 and ATOM records for a fully periodic host; a host with
            open axes has ATOM records in its original Cartesian frame. No density
            grid is serialized. Coordinates/lengths round to .001 angstrom and
            angles to .01 degree. Input structure and field remain unchanged.
        Raises:
            ValueError: A fully periodic cell is not right handed, or mixed PBC
                flags cannot be represented by CRYST1 or a molecular PDB.
        Notes:
            CRYST1 defines canonical row cell C (a along x, b in xy). Emit f C,
            where f=r A^-1, so the cell metric and fractional positions survive
            a rotated input A. Keeping lab-frame r would change periodic geometry.
        Usage:
            text = VolumetricWriter(field).to_pdb_string()
        """
        s = self.vol.structure
        periodic = np.asarray(getattr(s, "pbc", (True, True, True)), dtype=bool)
        if np.any(periodic) and not np.all(periodic):
            raise ValueError("PDB export cannot represent mixed periodic boundary flags.")
        a, b, c = np.linalg.norm(s.lattice_vectors, axis=1)

        cos_alpha = np.clip(
            np.dot(s.lattice_vectors[1], s.lattice_vectors[2]) / (b * c), -1.0, 1.0
        )
        cos_beta = np.clip(
            np.dot(s.lattice_vectors[0], s.lattice_vectors[2]) / (a * c), -1.0, 1.0
        )
        cos_gamma = np.clip(
            np.dot(s.lattice_vectors[0], s.lattice_vectors[1]) / (a * b), -1.0, 1.0
        )

        alpha_deg = np.rad2deg(np.arccos(cos_alpha))
        beta_deg = np.rad2deg(np.arccos(cos_beta))
        gamma_deg = np.rad2deg(np.arccos(cos_gamma))

        out = io.StringIO()
        positions = s.cart_coords
        if np.all(periodic):
            if np.linalg.det(s.lattice_vectors) <= 0:
                raise ValueError("PDB export requires a right-handed periodic cell.")
            sin_gamma = np.sqrt(1.0 - cos_gamma * cos_gamma)
            cx = c * cos_beta
            cy = c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
            canonical = np.array([
                [a, 0.0, 0.0], [b * cos_gamma, b * sin_gamma, 0.0],
                [cx, cy, np.sqrt(max(0.0, c * c - cx * cx - cy * cy))],
            ])
            positions = s.frac_coords @ canonical
            out.write(
                f"CRYST1{a:>9.3f}{b:>9.3f}{c:>9.3f}"
                f"{alpha_deg:>7.2f}{beta_deg:>7.2f}{gamma_deg:>7.2f} P 1           1\n"
            )

        for i, (sym, coord) in enumerate(zip(s.atomic_species, positions)):
            el = sym.capitalize() if sym != "X" else "X"
            out.write(
                f"ATOM  {i + 1:>5} {el.ljust(4) if len(el) > 1 else (' ' + el).ljust(4)} MOL A   1    "
                f"{coord[0]:>8.3f}{coord[1]:>8.3f}{coord[2]:>8.3f}  1.00  0.00          "
                f"{el.upper():>2}  \n"
            )

        out.write("END\n")
        content = out.getvalue()
        out.close()
        return content

    def to_file(
        self,
        filename: str,
        fmt: Optional[str] = None,
        target: str = "charge",
        supercell: Optional[Tuple[int, int, int]] = None,
        make_zip: bool = False,
        **kwargs
    ) -> None:
        """Universal export interface writing formatted streams directly to filesystem or ZIP archives."""
        writer_instance = VolumetricWriter(self.vol.expand_grid(supercell)) if supercell else self

        if fmt is None:
            ext = os.path.splitext(filename)[1].lower()
            ext_map = {".cube": "cube", ".cub": "cube", ".csv": "csv", ".xsf": "xsf", ".json": "json", ".npz": "npz", ".h5": "hdf5", ".hdf5": "hdf5"}
            fmt = ext_map.get(ext, "vasp")

        if fmt.lower() in ('npz','h5','hdf5','json'):
            from canvas.geometry.io.volumetric.api import write_field
            if make_zip:
                raise ValueError('Container export already provides compression; use an explicit archive operation.')
            selected = None if target in ('charge','density','total') else [target]
            self.last_export_report = write_field(filename, writer_instance.vol.to_dataset(), format=fmt, channels=selected, **kwargs)
            return

        content_string = writer_instance.to_string(fmt=fmt, target=target)
        f_path = Path(filename)

        if make_zip:
            zip_path = f_path.with_suffix(".zip") if not f_path.suffix == ".zip" else f_path
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(f_path.name, content_string)
        else:
            with open(f_path, "w", encoding="utf-8") as f:
                f.write(content_string)

    def _to_vasp(self, target: str = "charge") -> str:
        return self._generate_vasp_string(target)

    def _to_cube(self, target: str = "charge") -> str:
        return self._generate_cube_string(target)

    def _to_json(self, target: str = "charge") -> str:
        return self._generate_json_3d_string(target)

    def _to_csv(self, target: str = "charge") -> str:
        return self._generate_csv_string(target, delimiter=",")

    def _to_xsf(self, target: str = "charge") -> str:
        return self._typed_text('xsf', target)

    @staticmethod
    def _write_aligned_grid_to_stream(
        stream: io.StringIO, data_1d: np.ndarray, fmt_str: str, items_per_line: int
    ) -> None:
        remainder = len(data_1d) % items_per_line

        if remainder == 0:
            main_part = data_1d.reshape(-1, items_per_line)
            np.savetxt(stream, main_part, fmt=fmt_str, delimiter=" ")
        else:
            main_part = data_1d[:-remainder].reshape(-1, items_per_line)
            np.savetxt(stream, main_part, fmt=fmt_str, delimiter=" ")
            tail = data_1d[-remainder:]
            tail_str = " ".join([fmt_str % val for val in tail])
            stream.write(tail_str + "\n")

    def _generate_cube_string(self, target: str) -> str:
        return self._typed_text('cube', target)

    def _generate_vasp_string(self, target: str, precision: Optional[int] = None) -> str:
        return self._typed_text('vasp', target)

    def _generate_json_3d_string(self, target: str) -> str:
        from canvas.geometry.io.volumetric.containers import to_payload
        return json.dumps(to_payload(self.vol.to_dataset()), allow_nan=False)

    def _generate_csv_string(self, target: str, delimiter: str = ",") -> str:
        avg_data = self.vol.get_planar_average(axis="z", target=target)
        output = io.StringIO()
        np.savetxt(output, avg_data, delimiter=delimiter)
        content = output.getvalue()
        output.close()
        return content
