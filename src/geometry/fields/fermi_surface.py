# -*- coding: utf-8 -*-
# PRESERVED CODE NOTICE - DO NOT DELETE: Architectural Core [FermiSurfaceData Physics
# Container, FermiSurfaceReader Multi-Format Parser, FermiSurfaceWriter Exporter,
# FFTInterpolator Sinc Resampling Engine, FermiSurfaceAnalysis Topological Mesh Engine,
# Voronoi Brillouin Zone Tessellator, SeeK-path High-Symmetry Node Integrator,
# Multiphysics Reciprocal Property Mappers, Orbital Projection Engine, Pocket Carrier
# Integrator, 2D Onsager Quantum Slice Engine, FFT Fermi Nesting Correlation Engine,
# Dynamic Fermi Shift Modulator]. Future refactoring must preserve all mathematical
# formulations, file format dispatch registries, and public API interfaces intact.

r"""
fermi_surface.py - High-Performance Reciprocal Space Fermi Surface Analysis Engine.

Core Physics and Mathematical Formulations:
1. Fermi Velocity Vector Field:
   $$\mathbf{v}_F(\mathbf{k}) = \frac{1}{\hbar} \nabla_{\mathbf{k}} E(\mathbf{k})$$
   Evaluated via periodic finite-difference numerical gradients across 3D reciprocal
   grids.

2. Covariant Metric Lattice Basis Transformation (Non-Orthogonal Reciprocal Cell):
   $$\nabla_{\mathbf{k}} E = \nabla_{\mathbf{u}} E \cdot (\mathbf{B}^{-1})^T$$
   where $\mathbf{B}$ is the $3 \times 3$ matrix with reciprocal lattice vectors
   $(\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3)$ as rows, and $\mathbf{u} \in [0, 1]^3$
   represents fractional reciprocal coordinates.

3. 1st Wigner-Seitz Brillouin Zone Facet Clipping Condition:
   $$\mathbf{k} \cdot \mathbf{G} \le \frac{1}{2} |\mathbf{G}|^2$$
   where $\mathbf{G}$ represents reciprocal lattice translation vectors to neighboring
   cells.

4. Centered Fourier Spectrum Zero-Padding (Hermitian-Preserving Sinc Interpolation):
   $$Z_{\text{interp}}(\mathbf{k}) =
   \mathcal{F}^{-1}_{3D}\{\text{pad}(\mathcal{F}_{3D}\{Z(\mathbf{k})\})\} \times
   \frac{\prod N'_i}{\prod N_i}$$
   Zero-padding is performed symmetrically around the centered reciprocal spectrum
   via `fftshift` and `ifftshift` to preserve Hermitian conjugate symmetry and prevent
   anisotropic shearing distortions.

5. Dynamic Fermi Energy Level Shift ($\Delta E$):
   $$E_n(\mathbf{k}) - (E_F + \Delta E) = 0 \iff E_n(\mathbf{k}) - E_F = \Delta E$$
   Allows rigid-band electrostatic doping modeling and ARPES constant binding energy
   tomography.

6. Fermi Pocket Carrier Concentration via Gauss Divergence Theorem:
   $$V_{\text{pocket}} = \frac{1}{6} \left| \sum_{i=1}^{N_{\text{faces}}}
   \mathbf{v}_{i,0} \cdot (\mathbf{v}_{i,1} \times \mathbf{v}_{i,2}) \right|$$
   $$n = \frac{2 \cdot V_{\text{pocket}}}{(2\pi)^3}$$
   where the factor of 2 accounts for spin degeneracy in non-magnetic systems.
   Pocket character is identified via the sign of $\mathbf{v}_F \cdot
   \mathbf{n}_{\text{outward}}$:
   positive indicates an electron pocket, negative indicates a hole pocket.

7. Onsager Quantum Oscillation Fundamental Frequency:
   $$F = \frac{\hbar}{2\pi e} S_F$$
   where $S_F$ is the extremal cross-sectional area of the Fermi surface orthogonal
   to an applied magnetic field $\mathbf{B}$.

8. Peak-Normalized Fermi Surface Nesting Joint Density of States (JDoS):
   $$J(\mathbf{q}) = \int_{\text{BZ}} \delta(E(\mathbf{k}) - E_F) \, \delta(E(\mathbf{k}
   + \mathbf{q}) - E_F) \, d^3\mathbf{k}$$
   Computed via reciprocal-space auto-correlation using the Convolution Theorem:
   $$J(\mathbf{q}) = \mathcal{F}^{-1}_{3D} \left\{ \left| \mathcal{F}_{3D} \{
   W(\mathbf{k}) \} \right|^2 \right\}$$
   where $W(\mathbf{k}) \approx \frac{1}{\sqrt{2\pi}\sigma}
   \exp\left(-\frac{(E(\mathbf{k}) - E_F)^2}{2\sigma^2}\right)$.

9. SeeK-path High-Symmetry Node and Dual Real-Space Primitive Cell Inversion:
   $$\mathbf{A} = 2\pi (\mathbf{B}^{-1})^T \iff \mathbf{B} = 2\pi (\mathbf{A}^{-1})^T$$
   Reconstructs the dual real-space crystal cell $\mathbf{A}$ to allow spglib and
   SeeK-path
   to resolve space groups, high-symmetry k-points, and recommended band path
   trajectories.

10. Atomic Orbital Character and Matrix Element Weight Projection:
    $$P_{n\mathbf{k}} = |\langle \phi_{\text{orb}} | \psi_{n\mathbf{k}} \rangle|^2 \in
    [0, 1]$$
    Extracted from the secondary data block of .frmsf files (mode 2) via C-contiguous
    row-major order:
    loop hierarchy: band index -> k1 -> k2 -> k3.
"""

from __future__ import annotations

import base64
import collections
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.geometry.structures._coordinate_arithmetic import row_map

# --- Scientific Dependencies ---

try:
    from skimage import measure
    from skimage.measure import marching_cubes

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

try:
    from scipy.ndimage import map_coordinates

    _HAS_SCIPY_NDIMAGE = True
except ImportError:
    _HAS_SCIPY_NDIMAGE = False

try:
    import scipy.spatial as _scipy_spatial

    _ = _scipy_spatial

    _HAS_SCIPY_SPATIAL = True
except ImportError:
    _HAS_SCIPY_SPATIAL = False

# --- Crystallographic K-Path Analysis Dependency ---
from canvas.geometry.operations.optional import UnavailableFeature, optional_attribute

KPath = optional_attribute("canvas.geometry.analysis.structure_kpath", "KPath")
_HAS_STRUCTURE_KPATH = not isinstance(KPath, UnavailableFeature)

# --- Physical and Mathematical Constants ---
RYD2EV = 13.605693122994
HBAR = 1.054571817e-34  # Reduced Planck constant in J*s
E_CHARGE = 1.602176634e-19  # Elementary electric charge in Coulombs
EV_TO_JOULE = 1.602176634e-19  # Conversion factor: 1 eV in Joules
ANG_TO_METER = 1.0e-10  # Conversion factor: 1 Angstrom in meters
# Onsager conversion constant: (hbar / (2 * pi * e)) * 10^20 in Tesla * Angstrom^2
ONSAGER_FACTOR = (HBAR / (2.0 * np.pi * E_CHARGE)) * 1.0e20


# ==============================================================================
# Helper Serialization and Dual Real-Space Crystal Builders
# ==============================================================================


def to_base64_string(numpy_array: np.ndarray, data_type=np.float32) -> str:
    r"""
    Function: Encodes a contiguous NumPy array into a Base64 ASCII string.

    Args:
        numpy_array (np.ndarray): Input NumPy ndarray.
        data_type: Target numerical primitive type (default: np.float32).

    Returns:
        str: Base64 encoded string representation of the raw byte buffer.

    Usage:
        to_base64_string(numpy_array=numpy_array, data_type=data_type)
    """
    return base64.b64encode(
        np.ascontiguousarray(numpy_array, dtype=data_type).tobytes()
    ).decode("ascii")


def _canonical_render_mesh(mesh: Dict[str, Any]) -> Dict[str, Any]:
    """Return losslessly relabelled render arrays without changing winding or attributes.

    Args: mesh: Owned/aligned float32 vertices, normals, values and uint32 faces.
    Returns: Shallow metadata copy with independently reordered arrays. Exact coordinate
        and attribute records determine labels; identical records keep stable input order.
    Raises: NumPy indexing/allocation errors for malformed arrays. No input is mutated.
    Usage: Both render-package methods canonicalize the physical extraction before encoding.
    """
    vertices = mesh["vertices"]
    if not len(vertices):
        return mesh
    records = np.column_stack([vertices, mesh["normals"], mesh["values"]]).astype(np.float32)
    # Numeric keys precede exact bit keys so signed zero retains a deterministic tie break.
    bits = records.view(np.uint32)
    order = np.array(sorted(range(len(records)), key=lambda i: (
        tuple(records[i]), tuple(bits[i]))), dtype=np.int64)
    inverse = np.empty(len(order), dtype=np.uint32)
    inverse[order] = np.arange(len(order), dtype=np.uint32)
    faces = inverse[mesh["faces"]]
    for i, face in enumerate(faces):
        faces[i] = np.roll(face, -int(np.argmin(face)))
    if len(faces):
        faces = faces[np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))]
    return {**mesh, "vertices": vertices[order], "normals": mesh["normals"][order],
            "values": mesh["values"][order], "faces": faces}


def _create_reciprocal_pseudo_structure(
    reciprocal_lattice: np.ndarray, filename: str
) -> Any:
    r"""
    Function: Synthesizes a real-space primitive crystal Structure corresponding to the
    reciprocal
    matrix B = 2*pi*(A^-1)^T. Uses hydrogen ('H', atomic number 1) as the dummy
    representative
    atom to guarantee valid spglib and periodictable symmetry reduction.

    Mathematical Relation:
        A = 2 * pi * (B^-1)^T

    Args:
        reciprocal_lattice: Reciprocal row basis in inverse angstroms.
        filename: Source label used for structure metadata.

    Returns:
        Result: Create reciprocal pseudo structure.

    Usage:
        _create_reciprocal_pseudo_structure(reciprocal_lattice=reciprocal_lattice,
        filename=filename)
    """
    try:
        from canvas.geometry.structures.model import Structure
    except ImportError:
        try:
            from canvas.geometry.structures.model import Structure
        except ImportError:
            return None

    # Invert reciprocal lattice B to reconstruct real-space lattice vectors A: A = 2 *
    # pi * (B^-1)^T
    inv_b = np.linalg.inv(reciprocal_lattice)
    real_lattice = 2.0 * np.pi * inv_b.T

    # CRITICAL FIX: Use 'H' instead of 'X' to prevent NoSuchElementException in
    # periodictable
    return Structure(
        lattice=real_lattice,
        species=["H"],
        coords=np.array([[0.0, 0.0, 0.0]]),
        coords_are_cartesian=False,
        comment=f"Dual Real-Space Primitive Cell for {filename}",
    )


# ==============================================================================
# 1. FFTInterpolator (Reciprocal Frequency Spectrum Zero-Padding Engine)
# ==============================================================================


class FFTInterpolator:
    r"""
    Fourier Transform-based interpolation engine for 3D volumetric band data.
    Performs centered frequency-domain zero-padding to achieve $C^\infty$ smooth
    sinc interpolation while strictly preserving Hermitian conjugate symmetry.
    """

    @staticmethod
    def interpolate_3d(
        z: np.ndarray, num_points_z: int, num_points_y: int, num_points_x: int
    ) -> np.ndarray:
        r"""
        Function: Resample a real periodic field using Fourier modes.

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
        return result.astype(np.result_type(z.dtype, np.float64))


# ==============================================================================
# 2. FermiSurfaceData (Pure Physics Container - Fully Vectorized)
# ==============================================================================


class FermiSurfaceData:
    r"""
    A pure mathematical and physical container for reciprocal space electronic
    structures.
    Manages 3D k-grid band eigenvalues, Fermi level shifts, attached physical scalar
    and vector property fields, and reciprocal cell definitions.
    """

    def __init__(
        self,
        reciprocal_lattice: np.ndarray,
        k_grid: Tuple[int, int, int],
        bands_energy: np.ndarray,
        fermi_energy: float = 0.0,
        band_properties: Optional[Dict[str, np.ndarray]] = None,
        structure: Optional[Any] = None,
        filename: str = "fermi_surface.bxsf",
    ):
        r"""
        Function: Initializes the FermiSurfaceData container.

                Args:
                    reciprocal_lattice (np.ndarray): 3x3 matrix representing reciprocal
        vectors
                    (b1, b2, b3).
                    k_grid (Tuple[int, int, int]): Number of k-points along (Nk1, Nk2,
        Nk3).
                    bands_energy (np.ndarray): 4D array of band energies with shape
        (N_bands,
                    Nk1, Nk2, Nk3).
                    fermi_energy (float): Reference Fermi level E_F in eV (default:
        0.0).
                    band_properties (Optional[Dict[str, np.ndarray]]): Attached fields
        (e.g.,
                    orbital projections).
                    structure (Optional[Any]): Dual real-space crystal Structure object.
                    filename (str): Source filename identifier.

        Returns:
            The result described above; mutating operations return None.

        Usage:
            Invoke `__init__` with the documented arguments.
        """
        self.reciprocal_lattice = np.array(reciprocal_lattice, dtype=float)
        self.k_grid = tuple(k_grid)
        self.bands_energy = np.array(bands_energy, dtype=float)
        self.fermi_energy = float(fermi_energy)
        self.band_properties = band_properties if band_properties is not None else {}
        self.structure = structure
        self.filename = filename
        self.grid_origin = np.zeros(3)
        if (
            self.reciprocal_lattice.shape != (3, 3)
            or not np.isfinite(self.reciprocal_lattice).all()
            or np.linalg.matrix_rank(self.reciprocal_lattice) != 3
        ):
            raise ValueError("Reciprocal lattice must be finite and nonsingular.")
        if len(self.k_grid) != 3 or any(
            isinstance(n, (bool, np.bool_)) or int(n) != n or n < 2 for n in self.k_grid
        ):
            raise ValueError("k_grid must contain three integer sizes >= 2.")
        if self.bands_energy.shape[1:] != self.k_grid:
            raise ValueError("Band energy shape does not match k_grid.")
        if not np.isfinite(self.bands_energy).all() or not np.isfinite(
            self.fermi_energy
        ):
            raise ValueError("Band energies and Fermi energy must be finite.")
        self.band_properties = {
            key: np.asarray(value, dtype=float).copy()
            for key, value in self.band_properties.items()
        }
        for name, value in self.band_properties.items():
            if (
                value.shape
                not in (self.bands_energy.shape, (self.num_bands, 3, *self.k_grid))
                or (name == "spin_texture" and value.ndim != 5)
                or not np.isfinite(value).all()
            ):
                raise ValueError("Invalid band property shape or values.")

        if self.bands_energy.ndim != 4:
            raise ValueError(
                "bands_energy must be a 4D array of shape (N_bands, Nk1, Nk2, Nk3)."
            )

    @property
    def num_bands(self) -> int:
        r"""
        Function: Total number of electronic bands stored in the dataset.

        Args:
            None.

        Returns:
            Result: Num bands.

        Usage:
            num_bands()
        """
        return self.bands_energy.shape[0]

    @property
    def reciprocal_volume(self) -> float:
        r"""
        Function: Volume of the reciprocal primitive parallelepiped cell in
        $\text{\AA}^{-3}$.

        Args:
            None.

        Returns:
            Result: Reciprocal volume.

        Usage:
            reciprocal_volume()
        """
        return float(abs(np.linalg.det(self.reciprocal_lattice)))

    def shift_fermi_energy(self, new_fermi: float) -> None:
        r"""
        Function: Dynamically shifts the reference Fermi level $E_F$.

        Args:
            new_fermi: Input new fermi.

        Returns:
            Result: Shift fermi energy.

        Usage:
            shift_fermi_energy(new_fermi=new_fermi)
        """
        self.fermi_energy = float(new_fermi)

    def get_crossing_bands(
        self, tolerance: float = 0.5, fermi_shift: float = 0.0
    ) -> List[int]:
        r"""
        Function: Identifies indices of bands whose energy window crosses the shifted
        Fermi level (E_F + fermi_shift).

        Args:
            tolerance (float): Energy tolerance window around Fermi level in eV.
            fermi_shift (float): Dynamic Fermi level shift Delta E in eV.

        Returns:
            List[int]: Sorted list of 0-based band indices crossing the energy
            threshold.

        Usage:
            get_crossing_bands(tolerance=tolerance, fermi_shift=fermi_shift)
        """
        target_ef = self.fermi_energy + fermi_shift
        crossing = []
        for ib in range(self.num_bands):
            band_data = self.bands_energy[ib] - target_ef
            if np.min(band_data) <= tolerance and np.max(band_data) >= -tolerance:
                crossing.append(ib)
        return crossing

    def compute_fermi_velocity(self, band_idx: int) -> np.ndarray:
        r"""
        Function: Calculates the 3D Fermi velocity vector field using vectorized central
        finite differences:
        $$\mathbf{v}_F(\mathbf{k}) = \frac{1}{\hbar} \nabla_{\mathbf{k}} E(\mathbf{k})$$

        Covariant basis transform:
        $$\nabla_{\mathbf{k}} E = \nabla_{\mathbf{u}} E \cdot (\mathbf{B}^{-1})^T$$

        Args:
            band_idx (int): Band index to compute velocity field for.

        Returns:
            np.ndarray: Cartesian velocity field of shape (3, Nk1, Nk2, Nk3) in m/s.

        Usage:
            compute_fermi_velocity(band_idx=band_idx)
        """
        if not (0 <= band_idx < self.num_bands):
            raise IndexError(
                f"Band index {band_idx} out of range [0, {self.num_bands - 1}]."
            )

        e_grid = self.bands_energy[band_idx]
        nk1, nk2, nk3 = self.k_grid

        # Periodically pad boundaries to evaluate central finite-difference gradients
        e_padded = np.pad(e_grid, pad_width=1, mode="wrap")
        g0 = np.gradient(e_padded, axis=0)[1:-1, 1:-1, 1:-1] * nk1
        g1 = np.gradient(e_padded, axis=1)[1:-1, 1:-1, 1:-1] * nk2
        g2 = np.gradient(e_padded, axis=2)[1:-1, 1:-1, 1:-1] * nk3

        g_frac = np.stack([g0, g1, g2], axis=-1)
        b_inv = np.linalg.inv(self.reciprocal_lattice)
        v_cart_grid = g_frac @ b_inv.T

        v_cart = v_cart_grid.transpose(3, 0, 1, 2)
        ev_a_to_ms = (EV_TO_JOULE * ANG_TO_METER) / HBAR
        return v_cart * ev_a_to_ms


# ==============================================================================
# 3. FermiSurfaceReader (Multi-Format Deserializer Engine)
# ==============================================================================


class FermiSurfaceReader:
    """
    Static factory facade for loading and parsing reciprocal space electronic fields.
    Supports XCrySDen (.bxsf) and FermiSurfer (.frmsf / .frm) data streams.
    """

    _format_readers = {
        "bxsf": "_from_bxsf",
        "frmsf": "_from_frmsf",
        "grd": "_from_spin_grd",
    }

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        r"""
        Function: Returns a sorted list of supported input formats.

        Args:
            None.

        Returns:
            Result: Get supported formats.

        Usage:
            get_supported_formats()
        """
        return sorted(list(set(cls._format_readers.keys())))

    @classmethod
    def from_file(
        cls,
        filepath: Union[str, Path],
        fmt: Optional[str] = None,
        energy_unit: str = "auto",
    ) -> FermiSurfaceData:
        r"""
        Function: Universal entry point routing by format specification or smart
        sniffing.

        Args:
            filepath (Union[str, Path]): Path to volumetric Fermi surface file.
            fmt (Optional[str]): Explicit format string ('bxsf' or 'frmsf').
            Auto-inferred if None.
            energy_unit (str): Unit specifier for bxsf ('auto', 'ryd', or 'ev').

        Returns:
            FermiSurfaceData: Populated FermiSurfaceData instance.

        Usage:
            from_file(filepath=filepath, fmt=fmt, energy_unit=energy_unit)
        """
        fp = Path(filepath)
        if not fp.is_file():
            raise FileNotFoundError(f"Fermi surface file not found: {fp}")

        file_format = fmt.lower() if fmt else cls._infer_format(fp)
        reader_method_name = cls._format_readers.get(file_format)
        if not reader_method_name or not hasattr(cls, reader_method_name):
            raise NotImplementedError(
                f"Reader for format '{file_format}' is not implemented."
            )

        reader_func = getattr(cls, reader_method_name)
        return reader_func(fp, energy_unit=energy_unit)

    @classmethod
    def _infer_format(cls, filepath: Path) -> str:
        r"""
        Function: Infers format from file extension and header signature tokens.

        Args:
            filepath: Input file path.

        Returns:
            Result: Infer format.

        Usage:
            _infer_format(filepath=filepath)
        """
        ext = filepath.suffix.lower()
        if ext == ".bxsf":
            return "bxsf"
        elif ext == ".grd":
            return "grd"
        elif ext in [".frmsf"]:
            return "frmsf"

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                head_text = "".join([f.readline() for _ in range(10)]).upper()
                if "BEGIN_INFO" in head_text or "BEGIN_BLOCK_BANDGRID_3D" in head_text:
                    return "bxsf"
        except Exception:
            pass

        return "frmsf"

    @classmethod
    def _from_bxsf(
        cls, filepath: Path, energy_unit: str = "auto", **kwargs
    ) -> FermiSurfaceData:
        return cls.from_bxsf(filepath, energy_unit=energy_unit)

    @classmethod
    def _from_frmsf(cls, filepath: Path, **kwargs) -> FermiSurfaceData:
        return cls.from_frmsf(filepath)

    @classmethod
    def _from_spin_grd(cls, filepath: Path, **kwargs) -> FermiSurfaceData:
        """Read VASPKIT's single-band spin volume in eV relative to the Fermi level."""
        from .spin_texture_grd import read_spin_grid, spin_grid_dimension

        text = filepath.read_text(encoding="utf-8")
        if spin_grid_dimension(text[:8192]) != 3:
            raise ValueError("Expected a 3D VASPKIT spin texture GRD")
        shape, band, basis, samples = read_spin_grid(text, 3)
        result = FermiSurfaceData(
            basis,
            shape,
            samples[:, 3].reshape(1, *shape),
            band_properties={"spin_texture": samples[:, 4:].T.reshape(1, 3, *shape)},
            structure=_create_reciprocal_pseudo_structure(basis, filepath.name),
            filename=filepath.name,
        )
        result.source_band_indices = [band - 1]
        result.grid_coordinates = samples[:, :3].reshape(*shape, 3)
        return result

    @classmethod
    def from_bxsf(
        cls,
        filepath: Union[str, Path],
        energy_unit: str = "auto",
    ) -> FermiSurfaceData:
        r"""
        Function: Parse a BXSF band grid and retain all endpoint-free VASPKIT samples
        (axis 2 fastest). Other grids use axis 0 fastest and duplicate endpoint planes.
        Retain the Cartesian origin as
        fractional grid_origin. Energy units follow energy_unit; ambiguous auto
        detection retains the historical Rydberg convention.

        Args:
            filepath: Input file path.
            energy_unit: ev, ryd, or auto energy convention.

        Returns:
            FermiSurfaceData: Endpoint-free periodic energy grids.

        Usage:
            from_bxsf(filepath=filepath, energy_unit=energy_unit)
        """
        real_name = Path(filepath).name
        fermi_energy = 0.0
        reciprocal_lattice = None
        nk1 = nk2 = nk3 = 0

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]

        for line in lines:
            if "FERMI" in line.upper() and ":" in line:
                try:
                    fermi_energy = float(line.split(":")[-1].strip().split()[0])
                    break
                except (ValueError, IndexError):
                    pass

        is_ryd = True
        if energy_unit.lower() == "ev":
            is_ryd = False
        elif energy_unit.lower() == "ryd":
            is_ryd = True
        elif (
            "EV" in "".join(lines[:15]).upper()
            or "VASPKIT" in "".join(lines[:15]).upper()
        ):
            is_ryd = False

        scale_factor = RYD2EV if is_ryd else 1.0
        fermi_energy *= scale_factor

        block_start_idx = -1
        for idx, line in enumerate(lines):
            if "BEGIN_BLOCK_BANDGRID_3D" in line.upper():
                block_start_idx = idx
                break

        if block_start_idx == -1:
            raise ValueError(
                f"Invalid BXSF: Missing BEGIN_BLOCK_BANDGRID_3D block in {real_name}"
            )

        meta_cursor = block_start_idx + 1
        vaspkit_grid = False
        found_grid = False

        while meta_cursor < len(lines):
            vaspkit_grid |= "THIS_FILE_WAS_GENERATED_BY_VASPKIT" in lines[meta_cursor].upper()
            tokens = lines[meta_cursor].split()
            meta_cursor += 1
            if (
                "END_BLOCK" in lines[meta_cursor - 1].upper()
                or "BAND:" in lines[meta_cursor - 1].upper()
            ):
                meta_cursor -= 1
                break
            if len(tokens) >= 3:
                try:
                    candidate_nk = [int(x) for x in tokens[:3]]
                    if all(n > 0 for n in candidate_nk):
                        nk1, nk2, nk3 = candidate_nk
                        found_grid = True
                        break
                except ValueError:
                    continue

        if not found_grid or nk1 == 0:
            raise ValueError(
                f"Corrupted or invalid BXSF grid dimensions in {real_name}"
            )

        matrix_rows = []
        while meta_cursor < len(lines) and len(matrix_rows) < 4:
            line = lines[meta_cursor]
            meta_cursor += 1
            tokens = line.split()
            if len(tokens) >= 3:
                try:
                    vec = [float(x) for x in tokens[:3]]
                    matrix_rows.append(vec)
                except ValueError:
                    continue

        if len(matrix_rows) < 4:
            raise ValueError(
                f"Corrupted or missing reciprocal lattice vectors in {real_name}"
            )

        reciprocal_lattice = np.array(matrix_rows[1:4], dtype=float)
        n_kpts = nk1 * nk2 * nk3
        bands_data = []
        current_band_tokens: List[str] = []
        reading_band = False

        for i in range(meta_cursor, len(lines)):
            line = lines[i]
            upper_l = line.upper()

            if upper_l.startswith("BAND:"):
                if current_band_tokens:
                    vals = np.fromstring(" ".join(current_band_tokens), sep=" ")
                    if len(vals) != n_kpts:
                        raise ValueError("Incomplete BXSF band payload.")
                    shape = (nk1, nk2, nk3)
                    arr_3d = vals.reshape(shape, order="C" if vaspkit_grid else "F")
                    bands_data.append(arr_3d * scale_factor)
                reading_band = True
                current_band_tokens = []
                continue

            if "END_BANDGRID_3D" in upper_l or "END_BLOCK_BANDGRID_3D" in upper_l:
                if current_band_tokens:
                    vals = np.fromstring(" ".join(current_band_tokens), sep=" ")
                    if len(vals) != n_kpts:
                        raise ValueError("Incomplete BXSF band payload.")
                    shape = (nk1, nk2, nk3)
                    arr_3d = vals.reshape(shape, order="C" if vaspkit_grid else "F")
                    bands_data.append(arr_3d * scale_factor)
                break

            if reading_band:
                current_band_tokens.append(line)

        if not bands_data:
            raise ValueError(f"Failed to extract valid 3D band energy from {real_name}")

        energies = np.asarray(bands_data, dtype=float)
        # BXSF includes the equivalent endpoint on every reciprocal axis.
        if not vaspkit_grid and not all(
            np.allclose(
                np.take(energies, 0, axis=axis),
                np.take(energies, -1, axis=axis),
                rtol=1e-7,
                atol=1e-9,
            )
            for axis in (1, 2, 3)
        ):
            raise ValueError("BXSF grid must include periodic endpoint planes.")
        if not vaspkit_grid:
            energies = energies[:, :-1, :-1, :-1]
        result = FermiSurfaceData(
            reciprocal_lattice,
            energies.shape[1:],
            energies,
            fermi_energy,
            structure=_create_reciprocal_pseudo_structure(
                reciprocal_lattice, real_name
            ),
            filename=real_name,
        )
        result.grid_origin = np.asarray(matrix_rows[0]) @ np.linalg.inv(
            reciprocal_lattice
        )
        return result

    @classmethod
    def from_frmsf(cls, filepath: Union[str, Path]) -> FermiSurfaceData:
        r"""
        Function: Parse a FermiSurfer grid and zero to three complete property blocks.
        The grid switch is 0 (Monkhorst-Pack), 1 (Gamma-centered), or 2 (half-step); it
        never specifies the property type. Component blocks precede band and C-order
        grid indices. Preserve the fractional grid origin without resampling.

        Args:
            filepath: Input file path.

        Returns:
            FermiSurfaceData: Energy and property grids with fractional origin.

        Usage:
            from_frmsf(filepath=filepath)
        """
        real_name = Path(filepath).name

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]

        if len(lines) < 6:
            raise ValueError(f"Invalid FRMSF: Insufficient line count in {real_name}")

        # 1. Parse metadata header
        nk1, nk2, nk3 = map(int, lines[0].split()[:3])
        iswitch_tokens = lines[1].split()
        mode_flag = int(iswitch_tokens[0]) if iswitch_tokens else 1
        num_bands = int(lines[2].split()[0])

        b1 = [float(x) for x in lines[3].split()[:3]]
        b2 = [float(x) for x in lines[4].split()[:3]]
        b3 = [float(x) for x in lines[5].split()[:3]]
        reciprocal_lattice = np.array([b1, b2, b3], dtype=float)

        # 2. Ingest all numerical tokens starting from line 6 onwards
        remaining_text = " ".join(lines[6:])
        raw_values = np.fromstring(remaining_text, sep=" ", dtype=np.float64)

        n_kpoints = nk1 * nk2 * nk3
        energy_tokens = num_bands * n_kpoints

        if len(raw_values) < energy_tokens:
            raise ValueError(
                f"Corrupted FRMSF {real_name!r}: "
                f"Expected at least {energy_tokens} floats, "
                f"but read only {len(raw_values)}."
            )

        # 3. Extract eigenvalues: Direct C-contiguous reshape into (num_bands, nk1, nk2,
        # nk3)
        energy_flat = raw_values[:energy_tokens]
        bands_energy = energy_flat.reshape((num_bands, nk1, nk2, nk3))

        # 4. Extract attached property fields (orbital character, matrix elements, or
        # spin)
        if mode_flag not in (0, 1, 2):
            raise ValueError("FRMSF grid switch must be 0, 1, or 2.")
        extra = len(raw_values) - energy_tokens
        if extra not in (0, energy_tokens, 2 * energy_tokens, 3 * energy_tokens):
            raise ValueError("Incomplete FRMSF property payload.")
        properties = {}
        if extra == energy_tokens:
            scalar = raw_values[energy_tokens:].reshape(bands_energy.shape)
            properties = {"scalar_color": scalar, "orbital_projection": scalar}
        elif extra:
            # Components are consecutive complete band/grid blocks.
            count = extra // energy_tokens
            fields = raw_values[energy_tokens:].reshape(count, num_bands, nk1, nk2, nk3)
            if count == 3:
                properties["vector_color"] = fields.transpose(1, 0, 2, 3, 4)
            else:
                properties["scalar_color"] = fields[0]
                properties["property_2"] = fields[1]
        result = FermiSurfaceData(
            reciprocal_lattice,
            (nk1, nk2, nk3),
            bands_energy,
            band_properties=properties,
            structure=_create_reciprocal_pseudo_structure(
                reciprocal_lattice, real_name
            ),
            filename=real_name,
        )
        sizes = np.asarray(result.k_grid)
        if mode_flag == 0:
            result.grid_origin = (1.0 - sizes) / (2.0 * sizes)
        elif mode_flag == 2:
            result.grid_origin = 0.5 / sizes
        return result


# ==============================================================================
# 4. FermiSurfaceWriter (Multi-Format Serializer Engine)
# ==============================================================================


class FermiSurfaceWriter:
    """
    Static factory facade for exporting Fermi surface datasets into .bxsf and .frmsf
    formats.
    """

    _format_writers = {
        "bxsf": "_to_bxsf",
        "frmsf": "_to_frmsf",
    }

    def __init__(self, fs_data: FermiSurfaceData):
        self.fs = fs_data

    @classmethod
    def get_supported_export_formats(cls) -> List[str]:
        r"""
        Function: Returns supported export format identifiers.

        Args:
            None.

        Returns:
            Result: Get supported export formats.

        Usage:
            get_supported_export_formats()
        """
        return sorted(list(set(cls._format_writers.keys())))

    def to_string(self, fmt: str = "bxsf", color_field: Optional[str] = None) -> str:
        r"""
        Function: Generates formatted text payload in memory.

        Args:
            fmt: Input fmt.
            color_field: Input color field.

        Returns:
            Result: To string.

        Usage:
            to_string(fmt=fmt, color_field=color_field)
        """
        fmt_key = fmt.lower()
        writer_method_name = self._format_writers.get(fmt_key)
        if not writer_method_name or not hasattr(self, writer_method_name):
            raise NotImplementedError(
                f"Writer for format '{fmt_key}' is not implemented."
            )

        writer_func = getattr(self, writer_method_name)
        return writer_func(color_field=color_field)

    def to_file(
        self,
        filepath: Union[str, Path],
        fmt: Optional[str] = None,
        color_field: Optional[str] = None,
    ) -> None:
        r"""
        Function: Writes formatted text payload to disk.

        Args:
            filepath: Input file path.
            fmt: Input fmt.
            color_field: Input color field.

        Returns:
            Result: To file.

        Usage:
            to_file(filepath=filepath, fmt=fmt, color_field=color_field)
        """
        fp = Path(filepath)
        if fmt is None:
            ext = fp.suffix.lower()
            fmt = "frmsf" if ext in [".frmsf"] else "bxsf"

        content_string = self.to_string(fmt=fmt, color_field=color_field)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(content_string)

    def _to_bxsf(self, **kwargs) -> str:
        return self.to_bxsf_string()

    def _to_frmsf(self, color_field: Optional[str] = None, **kwargs) -> str:
        return self.to_frmsf_string(color_field=color_field)

    def to_bxsf_string(self) -> str:
        r"""
        Function: Generates XCrySDen .bxsf text payload.

        Args:
            None.

        Returns:
            Result: To bxsf string.

        Usage:
            to_bxsf_string()
        """
        output = io.StringIO()
        output.write("BEGIN_INFO\n")
        output.write("  # Generated by FermiSurfaceWriter\n")
        output.write(f"  Fermi Energy: {self.fs.fermi_energy / RYD2EV:24.17e}\n")
        output.write("END_INFO\n\n")

        output.write("BEGIN_BLOCK_BANDGRID_3D\n")
        output.write("  band_grid_3d_fermi\nBEGIN_BANDGRID_3D\n")
        output.write(f"  {self.fs.num_bands}\n")
        output.write(" ".join(str(n + 1) for n in self.fs.k_grid) + "\n")
        output.write(
            " ".join(
                f"{v:.17e}" for v in self.fs.grid_origin @ self.fs.reciprocal_lattice
            )
            + "\n"
        )

        for vec in self.fs.reciprocal_lattice:
            output.write(f"  {vec[0]:24.17e} {vec[1]:24.17e} {vec[2]:24.17e}\n")

        for ib in range(self.fs.num_bands):
            output.write(f"  BAND: {ib + 1}\n")
            e_ryd = self.fs.bands_energy[ib] / RYD2EV
            flat_data = np.pad(e_ryd, ((0, 1),) * 3, mode="wrap").flatten(order="F")
            for i in range(0, len(flat_data), 6):
                chunk = flat_data[i : i + 6]
                output.write("".join([f" {v:.17e}" for v in chunk]) + "\n")

        output.write("END_BANDGRID_3D\nEND_BLOCK_BANDGRID_3D\n")
        content = output.getvalue()
        output.close()
        return content

    def to_frmsf_string(self, color_field: Optional[str] = None) -> str:
        r"""
        Function: Generates FermiSurfer .frmsf text payload complying strictly
        with canonical C/Fortran format specifications.

        Args:
            color_field: Input color field.

        Returns:
            Result: To frmsf string.

        Usage:
            to_frmsf_string(color_field=color_field)
        """
        output = io.StringIO()
        nk1, nk2, nk3 = self.fs.k_grid
        output.write(f"{nk1} {nk2} {nk3}\n")

        mode = 1
        if color_field and color_field in self.fs.band_properties:
            prop = self.fs.band_properties[color_field]
            mode = 3 if prop.ndim == 5 else 2

        output.write("1\n")
        output.write(f"{self.fs.num_bands}\n")

        for vec in self.fs.reciprocal_lattice:
            output.write(f"  {vec[0]:24.17e} {vec[1]:24.17e} {vec[2]:24.17e}\n")

        # 1. Write band eigenvalues in row-major C-contiguous order
        for ib in range(self.fs.num_bands):
            e_rel = self.fs.bands_energy[ib] - self.fs.fermi_energy
            if np.any(self.fs.grid_origin):
                raise ValueError("Export shifted grids to BXSF to preserve origin.")
            flat_e = e_rel.flatten(order="C")
            for i in range(0, len(flat_e), 5):
                chunk = flat_e[i : i + 5]
                output.write("".join([f" {v:.17e}" for v in chunk]) + "\n")

        # 2. Write attached matrix element or orbital character field
        if mode > 1:
            prop_data = self.fs.band_properties[color_field]
            for ib in range(3 if mode == 3 else 1):
                flat_p = (prop_data[:, ib] if mode == 3 else prop_data).flatten(
                    order="C"
                )
                for i in range(0, len(flat_p), 5):
                    chunk = flat_p[i : i + 5]
                    output.write("".join([f" {v:.17e}" for v in chunk]) + "\n")

        content = output.getvalue()
        output.close()
        return content


# ==============================================================================
# 5. FermiSurfaceAnalysis (Topological Mesh and Multiphysics Engine)
# ==============================================================================


class FermiSurfaceAnalysis:
    r"""
    Core computational engine for 3D Fermi isosurfaces, Wigner-Seitz polygon clipping,
    SeeK-path high-symmetry k-point detection, multiphysics surface mappings,
    pocket carrier integration, 2D quantum oscillation extremal areas, and Fermi surface
    nesting JDoS autocorrelation.
    """

    _SUPPORTED_PROPERTIES = {
        "plain": {
            "label": "Solid Color",
            "unit": r"\text{a.u.}",
            "description": "Uniform monochromatic PBR surface",
        },
        "band_index": {
            "label": "Band Index",
            "unit": r"\text{Index}",
            "description": "Discrete band index mapping",
        },
        "velocity": {
            "label": r"Fermi Velocity (|\mathbf{v}_F|)",
            "unit": r"\text{m/s}",
            "description": "Gradient of band energy spectrum at Fermi level",
        },
        "wavevector": {
            "label": r"Wavevector Magnitude (|\mathbf{k}|)",
            "unit": r"\text{\AA}^{-1}",
            "description": "Distance from reciprocal origin Gamma to Fermi surface",
        },
        "curvature": {
            "label": "Mean Curvature (H)",
            "unit": r"\text{\AA}",
            "description": "Signed mean curvature: half the divergence of the unit energy gradient",
        },
        "orbital_projection": {
            "label": "Orbital Projection",
            "unit": r"\text{Weight}",
            "description": "Orbital or matrix element projected weight",
        },
    }

    def __init__(self, fs_data: FermiSurfaceData):
        if not isinstance(fs_data, FermiSurfaceData):
            raise TypeError("fs_data must be an instance of FermiSurfaceData.")
        self.fs = fs_data

    @classmethod
    def get_supported_properties(cls) -> Dict[str, Dict[str, str]]:
        r"""
        Function: Returns dictionary of supported property identifiers and physical
        metadata.

        Args:
            None.

        Returns:
            Result: Get supported properties.

        Usage:
            get_supported_properties()
        """
        return cls._SUPPORTED_PROPERTIES

    def _get_translation_vectors(self, bz_mode: str) -> List[np.ndarray]:
        r"""
        Function: Calculates periodic translation vectors for extended cell
        representations.

        Args:
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.

        Returns:
            Result: Get translation vectors.

        Usage:
            _get_translation_vectors(bz_mode=bz_mode)
        """
        translation_vectors = [np.array([0.0, 0.0, 0.0])]
        if bz_mode in ["extended_wigner_seitz", "full"]:
            ijk_indices = np.indices((2, 2, 2)).reshape(3, -1).T
            ijk_indices = ijk_indices[np.any(ijk_indices != 0, axis=1)]
            translation_vectors.extend(np.dot(ijk_indices, self.fs.reciprocal_lattice))
        return translation_vectors

    def _get_primitive_bz_edges(
        self, translation_vectors: Optional[List[np.ndarray]] = None
    ) -> List[List[List[float]]]:
        r"""
        Function: Calculates 12 line edges of the primitive parallelepiped cell.

        Args:
            translation_vectors: Input translation vectors.

        Returns:
            Result: Get primitive bz edges.

        Usage:
            _get_primitive_bz_edges(translation_vectors=translation_vectors)
        """
        b1, b2, b3 = self.fs.reciprocal_lattice
        corners = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            dtype=float,
        )
        cart_corners = corners @ np.array([b1, b2, b3])
        edges_idx = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]

        trans = (
            translation_vectors if translation_vectors is not None else [np.zeros(3)]
        )
        edge_lines: List[List[List[float]]] = []
        for t_vec in trans:
            for start, end in edges_idx:
                p1 = (cart_corners[start] + t_vec).tolist()
                p2 = (cart_corners[end] + t_vec).tolist()
                edge_lines.append([p1, p2])
        return edge_lines

    def _get_ws_bz_edges(
        self, translation_vectors: Optional[List[np.ndarray]] = None
    ) -> List[List[List[float]]]:
        r"""
        Function: Calculates 3D polygonal wireframe edges of the 1st Wigner-Seitz
        Brillouin zone.

        Args:
            translation_vectors: Input translation vectors.

        Returns:
            Result: Get ws bz edges.

        Usage:
            _get_ws_bz_edges(translation_vectors=translation_vectors)
        """
        vertices, faces = KPath._compute_wigner_seitz_cell(self.fs.reciprocal_lattice)
        vertices = np.asarray(vertices)
        translations = (
            translation_vectors if translation_vectors is not None else [np.zeros(3)]
        )
        edges = set()
        for face in faces:
            for i, j in zip(face, face[1:] + face[:1]):
                edges.add(tuple(sorted((i, j))))
        return [
            [(vertices[i] + shift).tolist(), (vertices[j] + shift).tolist()]
            for shift in translations
            for i, j in sorted(edges)
        ]

    def _get_ws_clipping_planes(self) -> List[Tuple[np.ndarray, float]]:
        r"""
        Function: Calculates analytic half-space boundaries of the 1st Wigner-Seitz
        cell.

        Args:
            None.

        Returns:
            Result: Get ws clipping planes.

        Usage:
            _get_ws_clipping_planes()
        """
        vertices, faces = KPath._compute_wigner_seitz_cell(self.fs.reciprocal_lattice)
        vertices = np.asarray(vertices)
        planes = []
        for face in faces:
            polygon = vertices[face]
            normal = np.cross(polygon[1] - polygon[0], polygon[2] - polygon[0])
            normal /= np.linalg.norm(normal)
            distance = float(polygon[0] @ normal)
            if distance < 0:
                normal, distance = -normal, -distance
            planes.append((normal, distance))
        return planes

    def _get_high_symmetry_kpath_data(self) -> Dict[str, Any]:
        r"""
        Function: Executes the SeeK-path algorithm via KPath in structure_kpath.py to
        detect
        crystallographic high-symmetry k-points and band path segments.

        Mathematical Formulation:
            1. Real-space cell: A = 2 * pi * (B^-1)^T
            2. High-symmetry node in Cartesian reciprocal space:
               k_cart = u * B = u1*b1 + u2*b2 + u3*b3
            3. Segment trajectory:
               k(t) = (1 - t) * k_start + t * k_end,  t in [0, 1]

        Returns:
            Dict[str, Any]:
                - 'kpoints': List of dicts containing labels, LaTeX strings,
                  fractional coordinates, and Cartesian coordinates in Angstrom^-1.
                - 'kpath_lines': List of 3D line segments [[start_x, start_y, start_z],
                [end_x, end_y, end_z]].
                - 'bravais_lattice': Extended Bravais lattice classification string.

        Args:
            None.

        Usage:
            _get_high_symmetry_kpath_data()
        """
        if not _HAS_STRUCTURE_KPATH:
            print("structure_kpath is unavailable; returning Gamma only.")
            return {
                "kpoints": [
                    {
                        "raw_label": "GAMMA",
                        "label": r"\Gamma",
                        "cart_coords": [0.0, 0.0, 0.0],
                        "frac_coords": [0.0, 0.0, 0.0],
                    }
                ],
                "kpath_lines": [],
                "bravais_lattice": "Unknown",
            }

        target_struct = self.fs.structure
        if target_struct is None:
            target_struct = _create_reciprocal_pseudo_structure(
                self.fs.reciprocal_lattice, self.fs.filename
            )

        if target_struct is None:
            print("Cannot construct the dual structure; returning Gamma only.")
            return {
                "kpoints": [
                    {
                        "raw_label": "GAMMA",
                        "label": r"\Gamma",
                        "cart_coords": [0.0, 0.0, 0.0],
                        "frac_coords": [0.0, 0.0, 0.0],
                    }
                ],
                "kpath_lines": [],
                "bravais_lattice": "Unknown",
            }

        try:
            # Resolve the path with the native KPath primitive construction.
            kpath_engine = KPath(target_struct.copy(), dimension=3)
            if not getattr(kpath_engine, "points", None):
                kpath_engine._find_kpath()
            bravais_type = kpath_engine.extended_bravais_type
            points_dict = getattr(kpath_engine, "points", {})
            path_segments = getattr(kpath_engine, "path", [])

            kpoints: List[Dict[str, Any]] = []
            cart_coord_lookup: Dict[str, List[float]] = {}

            # CRITICAL FIX 2: Project fractional coordinates directly onto user's
            # reciprocal basis B
            # This guarantees that Cartesian coordinates align with the viewport's Fermi
            # surface mesh.
            for raw_lbl, frac_coords in points_dict.items():
                frac_arr = np.array(frac_coords, dtype=float)
                path_basis = (
                    2
                    * np.pi
                    * np.linalg.inv(kpath_engine.primitive_structure.lattice_vectors).T
                    @ kpath_engine._cartesian_rotation
                )
                cart_coords = (frac_arr @ path_basis).tolist()
                frac_coords = (
                    np.asarray(cart_coords) @ np.linalg.inv(self.fs.reciprocal_lattice)
                ).tolist()

                disp_lbl = kpath_engine._format_klabel(raw_lbl).replace(
                    "\u0393", r"\Gamma"
                )
                kp_entry = {
                    "raw_label": raw_lbl,
                    "label": disp_lbl,
                    "cart_coords": [round(float(x), 8) for x in cart_coords],
                    "frac_coords": [round(float(x), 8) for x in frac_coords],
                }
                kpoints.append(kp_entry)
                cart_coord_lookup[raw_lbl] = kp_entry["cart_coords"]
                cart_coord_lookup[kp_entry["label"]] = kp_entry["cart_coords"]

            # CRITICAL FIX 3: Construct 3D Cartesian line segments for the suggested
            # band path
            kpath_lines: List[List[List[float]]] = []
            for seg in path_segments:
                if len(seg) >= 2:
                    start_key, end_key = seg[0], seg[1]
                    if start_key in cart_coord_lookup and end_key in cart_coord_lookup:
                        kpath_lines.append(
                            [cart_coord_lookup[start_key], cart_coord_lookup[end_key]]
                        )

            return {
                "kpoints": kpoints,
                "kpath_lines": kpath_lines,
                "bravais_lattice": bravais_type,
            }

        except Exception as exc:
            import traceback

            print(f"High-symmetry path analysis failed: {exc}")
            traceback.print_exc()
            return {
                "kpoints": [
                    {
                        "raw_label": "GAMMA",
                        "label": r"\Gamma",
                        "cart_coords": [0.0, 0.0, 0.0],
                        "frac_coords": [0.0, 0.0, 0.0],
                    }
                ],
                "kpath_lines": [],
                "bravais_lattice": "Error",
            }

    def _get_basis_geometry(self) -> Dict[str, Any]:
        r"""
        Function: Calculates Cartesian arrows and labels for reciprocal basis vectors
        (b1, b2, b3) and Gamma.

        Args:
            None.

        Returns:
            Result: Get basis geometry.

        Usage:
            _get_basis_geometry()
        """
        basis_lines, basis_labels = [], []
        basis_label_strings = ["b1", "b2", "b3"]
        basis_colors_list = [0xEF4444, 0x22C55E, 0x3B82F6]

        for index in range(3):
            vector = self.fs.reciprocal_lattice[index].tolist()
            basis_lines.append(
                {
                    "point1": [0.0, 0.0, 0.0],
                    "point2": vector,
                    "color": basis_colors_list[index],
                }
            )
            basis_labels.append(
                {
                    "position": [vector[0] * 1.12, vector[1] * 1.12, vector[2] * 1.12],
                    "text": basis_label_strings[index],
                    "color": basis_colors_list[index],
                }
            )

        kpath_info = self._get_high_symmetry_kpath_data()

        return {
            "lines": basis_lines,
            "labels": basis_labels,
            "kpoints": kpath_info["kpoints"],
            "kpath_lines": kpath_info["kpath_lines"],
            "bravais_lattice": kpath_info["bravais_lattice"],
        }

    @staticmethod
    def _clip_mesh_by_plane(
        vertices: np.ndarray,
        faces: np.ndarray,
        normals: np.ndarray,
        values: np.ndarray,
        plane_normal: np.ndarray,
        plane_distance: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""
        Function: Pure Vectorized Half-Space Clipping with singularity guard (n . x <=
        d).
        Guarantees unit-normalized normal interpolation and manifold boundary seams.

        Args:
            vertices: Cartesian mesh vertices.
            faces: Zero-based triangular vertex indices.
            normals: Cartesian unit normals aligned with vertices.
            values: Scalar field aligned with vertices.
            plane_normal: Nonzero Cartesian plane normal.
            plane_distance: Input plane distance.

        Returns:
            Result: Clip mesh by plane.

        Usage:
            _clip_mesh_by_plane(vertices=vertices, faces=faces, normals=normals,
            values=values, plane_normal=plane_normal, plane_distance=plane_distance)
        """
        if len(faces) == 0 or len(vertices) == 0:
            return vertices, faces, normals, values

        dist = np.dot(vertices, plane_normal) - plane_distance
        face_dist = dist[faces]
        inside_mask = face_dist <= 1e-5
        inside_count = np.sum(inside_mask, axis=1)

        faces_fully_inside = faces[inside_count == 3]
        faces_1_in = faces[inside_count == 1]
        mask_1_in = inside_mask[inside_count == 1]

        faces_2_in = faces[inside_count == 2]
        mask_2_in = inside_mask[inside_count == 2]

        if len(faces_1_in) == 0 and len(faces_2_in) == 0:
            return vertices, faces_fully_inside, normals, values

        new_verts_list = [vertices]
        new_norms_list = [normals]
        new_props_list = [values]
        new_faces_list = [faces_fully_inside]
        curr_v_count = len(vertices)

        def intersect_directed_edges(idx_a: np.ndarray, idx_b: np.ndarray):
            da = dist[idx_a]
            db = dist[idx_b]
            denom = da - db
            denom = np.where(denom == 0, np.finfo(float).tiny, denom)
            t = np.clip((da / denom)[:, None], 0.0, 1.0)

            va = vertices[idx_a]
            vb = vertices[idx_b]
            p_inter = va + t * (vb - va)

            na = normals[idx_a]
            nb = normals[idx_b]
            n_inter = na + t * (nb - na)
            n_len = np.linalg.norm(n_inter, axis=1, keepdims=True)
            n_inter = np.divide(n_inter, n_len, out=n_inter, where=n_len > 1e-12)

            pa = values[idx_a]
            pb = values[idx_b]
            prop_inter = pa + t.squeeze(1) * (pb - pa)

            return (
                p_inter.astype(np.float32),
                n_inter.astype(np.float32),
                prop_inter.astype(np.float32),
            )

        if len(faces_1_in) > 0:
            in_col = np.argmax(mask_1_in, axis=1)
            row_idx = np.arange(len(faces_1_in))
            v0 = faces_1_in[row_idx, in_col]
            v1 = faces_1_in[row_idx, (in_col + 1) % 3]
            v2 = faces_1_in[row_idx, (in_col + 2) % 3]

            p_01, n_01, prop_01 = intersect_directed_edges(v0, v1)
            p_02, n_02, prop_02 = intersect_directed_edges(v0, v2)

            idx_01 = np.arange(
                curr_v_count, curr_v_count + len(faces_1_in), dtype=np.uint32
            )
            idx_02 = idx_01 + np.uint32(len(faces_1_in))
            curr_v_count += 2 * len(faces_1_in)

            new_verts_list.extend([p_01, p_02])
            new_norms_list.extend([n_01, n_02])
            new_props_list.extend([prop_01, prop_02])
            new_faces_list.append(np.column_stack([v0, idx_01, idx_02]))

        if len(faces_2_in) > 0:
            out_col = np.argmin(mask_2_in, axis=1)
            row_idx = np.arange(len(faces_2_in))
            v_out = faces_2_in[row_idx, out_col]
            v_in1 = faces_2_in[row_idx, (out_col + 1) % 3]
            v_in2 = faces_2_in[row_idx, (out_col + 2) % 3]

            p_1out, n_1out, prop_1out = intersect_directed_edges(v_in1, v_out)
            p_2out, n_2out, prop_2out = intersect_directed_edges(v_in2, v_out)

            idx_1out = np.arange(
                curr_v_count, curr_v_count + len(faces_2_in), dtype=np.uint32
            )
            idx_2out = idx_1out + np.uint32(len(faces_2_in))
            curr_v_count += 2 * len(faces_2_in)

            new_verts_list.extend([p_1out, p_2out])
            new_norms_list.extend([n_1out, n_2out])
            new_props_list.extend([prop_1out, prop_2out])

            tri_a = np.column_stack([v_in1, v_in2, idx_1out])
            tri_b = np.column_stack([v_in2, idx_2out, idx_1out])
            new_faces_list.extend([tri_a, tri_b])

        out_verts = np.vstack(new_verts_list).astype(np.float32)
        out_norms = np.vstack(new_norms_list).astype(np.float32)
        out_props = np.concatenate(new_props_list).astype(np.float32)
        out_faces = np.vstack(new_faces_list).astype(np.uint32)

        return out_verts, out_faces, out_norms, out_props

    @staticmethod
    def _clean_unreferenced_vertices(
        vertices: np.ndarray,
        faces: np.ndarray,
        normals: np.ndarray,
        values: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""
        Function: Weld coincident clipping vertices to a relative tolerance of 2e-7,
        discard index-degenerate faces, and compact referenced vertices with aligned
        normals and scalar fields.

        Args:
            vertices: Cartesian mesh vertices.
            faces: Zero-based triangular vertex indices.
            normals: Cartesian unit normals aligned with vertices.
            values: Scalar field aligned with vertices.

        Returns:
            tuple: Compacted vertices, faces, normals, and values.

        Usage:
            _clean_unreferenced_vertices(vertices=vertices, faces=faces,
            normals=normals, values=values)
        """
        if len(faces) == 0 or len(vertices) == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint32),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        scale = max(float(np.ptp(vertices, axis=0).max()), 1e-12)
        keys = np.round(vertices / (scale * 2e-7)).astype(np.int64)
        _, representatives, mapping = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        vertices = vertices[representatives]
        if len(normals) == len(mapping):
            normals = normals[representatives]
        if len(values) == len(mapping):
            values = values[representatives]
        faces = mapping[faces]
        faces = faces[
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 2] != faces[:, 0])
        ]
        # 1. Identify unique referenced vertices and reconstruct consecutive face
        # indices
        unique_indices, reindexed_faces = np.unique(faces, return_inverse=True)
        reindexed_faces = reindexed_faces.reshape(faces.shape).astype(np.uint32)

        # 2. Re-index primary vertex positions
        cleaned_vertices = vertices[unique_indices].astype(np.float32)

        # 3. Guard against empty or mismatched normals: only index if length matches
        # vertices
        cleaned_normals = (
            normals[unique_indices].astype(np.float32)
            if len(normals) == len(vertices)
            else normals.astype(np.float32)
        )

        # 4. Guard against empty or mismatched property fields
        cleaned_values = (
            values[unique_indices].astype(np.float32)
            if len(values) == len(vertices)
            else values.astype(np.float32)
        )

        return cleaned_vertices, reindexed_faces, cleaned_normals, cleaned_values

    def get_property_bounds(
        self,
        property_name: str = "velocity",
        zoom_factor: float = 1.0,
        bz_mode: str = "wigner_seitz",
        fermi_shift: float = 0.0,
    ) -> Tuple[float, float]:
        r"""
        Function: Determines physical colorbar bounds across all Fermi-crossing bands
        under the specified Fermi level shift Delta E.
        Percentile clamping (2% to 98%) is applied to velocity and curvature fields
        to prevent van Hove singularities from dominating the color gradient.
        For orbital projections, strict data extrema are preserved.

        Args:
            property_name: Requested velocity, curvature, wavevector, band, or stored
            field.
            zoom_factor: Input zoom factor.
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
            fermi_shift: Rigid Fermi-level shift in eV.

        Returns:
            Result: Get property bounds.

        Usage:
            get_property_bounds(property_name=property_name, zoom_factor=zoom_factor,
            bz_mode=bz_mode, fermi_shift=fermi_shift)
        """
        if property_name == "plain":
            return 0.0, 1.0

        target_ef = self.fs.fermi_energy + fermi_shift
        crossing_bands = [
            ib
            for ib in range(self.fs.num_bands)
            if np.min(self.fs.bands_energy[ib] - target_ef)
            <= 0.0
            <= np.max(self.fs.bands_energy[ib] - target_ef)
        ]

        if not crossing_bands:
            crossing_bands = [0]

        all_props: List[float] = []
        for ib in crossing_bands:
            mesh_dict = self.extract_isosurface(
                band_idx=ib,
                property_name=property_name,
                bz_mode=bz_mode,
                fermi_shift=fermi_shift,
                interp_data=(zoom_factor > 1.01),
                interp_zoom=zoom_factor,
            )
            if len(mesh_dict["faces"]) > 0 and len(mesh_dict["values"]) > 0:
                active_idx = np.unique(mesh_dict["faces"])
                all_props.extend(mesh_dict["values"][active_idx].tolist())

        if not all_props:
            return 0.0, 1.0

        prop_arr = np.array(all_props, dtype=float)
        if property_name in ["velocity", "curvature"]:
            p_min = float(np.percentile(prop_arr, 2.0))
            p_max = float(np.percentile(prop_arr, 98.0))
        elif property_name in ["orbital_projection", "scalar_color", "property"]:
            p_min = float(np.min(prop_arr))
            p_max = float(np.max(prop_arr))
            if abs(p_max - p_min) < 1e-6:
                p_min = max(0.0, p_min - 0.05)
                p_max = min(1.0, p_max + 0.05)
        else:
            p_min = float(np.min(prop_arr))
            p_max = float(np.max(prop_arr))

        if abs(p_max - p_min) < 1e-6:
            p_max += 1e-4

        return p_min, p_max

    def extract_isosurface(
        self,
        band_idx: int = 0,
        property_name: str = "velocity",
        bz_mode: str = "wigner_seitz",
        fermi_shift: float = 0.0,
        interp_data: bool = False,
        interp_spacing: Optional[float] = None,
        interp_zoom: float = 1.0,
        interp_grid: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, Any]:
        r"""
        Function: Extract a periodic Cartesian Fermi mesh inside the requested zone.
        Velocity is the Cartesian energy gradient divided by hbar in m/s. Curvature is
        signed mean curvature, half the divergence of the unit energy gradient, in
        angstroms. Certified zone bounds cover sheared bases. Property sampling uses the
        stored fractional grid origin.

        Args:
            band_idx: Zero-based band index.
            property_name: Requested velocity, curvature, wavevector, band, or stored
            field.
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
            fermi_shift: Rigid Fermi-level shift in eV.
            interp_data: Whether to resample the periodic energy grid.
            interp_spacing: Requested reciprocal grid spacing, or None.
            interp_zoom: Grid refinement factor.
            interp_grid: Explicit target grid dimensions, or None.

        Returns:
            dict: Vertices, faces, normals, values, and color bounds.

        Usage:
            extract_isosurface(band_idx=band_idx, property_name=property_name,
            bz_mode=bz_mode, fermi_shift=fermi_shift, interp_data=interp_data,
            interp_spacing=interp_spacing, interp_zoom=interp_zoom,
            interp_grid=interp_grid)
        """
        if not _HAS_SKIMAGE:
            raise ImportError(
                "scikit-image is required for Marching Cubes isosurface extraction."
            )

        if not (0 <= band_idx < self.fs.num_bands):
            raise IndexError(
                f"Band index {band_idx} out of range [0, {self.fs.num_bands - 1}]."
            )

        if not np.isfinite(fermi_shift):
            raise ValueError("fermi_shift must be finite.")
        target_ef = self.fs.fermi_energy + fermi_shift
        e_grid = (self.fs.bands_energy[band_idx] - target_ef).astype(np.float32)
        nk1, nk2, nk3 = self.fs.k_grid
        reciprocal_lattice = self.fs.reciprocal_lattice
        inv_lattice = np.linalg.inv(reciprocal_lattice)
        inv_lattice_T = inv_lattice.T

        should_interp = (
            interp_data
            or (interp_spacing is not None)
            or (interp_grid is not None)
            or (interp_zoom > 1.01)
        )
        if should_interp:
            if interp_grid is not None:
                tnk1, tnk2, tnk3 = interp_grid
            elif interp_spacing is not None and interp_spacing > 0:
                b_norms = np.linalg.norm(reciprocal_lattice, axis=1)
                calculated_nk = np.ceil(b_norms / interp_spacing).astype(int)
                tnk1, tnk2, tnk3 = np.maximum(calculated_nk, [nk1, nk2, nk3])
            else:
                tnk1 = int(round(nk1 * interp_zoom))
                tnk2 = int(round(nk2 * interp_zoom))
                tnk3 = int(round(nk3 * interp_zoom))

            e_grid = FFTInterpolator.interpolate_3d(e_grid, tnk1, tnk2, tnk3)
            nk1, nk2, nk3 = tnk1, tnk2, tnk3

        if bz_mode not in (
            "primitive",
            "full",
            "wigner_seitz",
            "extended_wigner_seitz",
        ):
            raise ValueError("Unknown Brillouin-zone mode.")
        lower, upper = np.zeros(3), np.ones(3)
        if bz_mode in ("wigner_seitz", "extended_wigner_seitz"):
            zone, _ = KPath._compute_wigner_seitz_cell(reciprocal_lattice)
            fractional_zone = np.asarray(zone) @ inv_lattice
            lower, upper = fractional_zone.min(0), fractional_zone.max(0)
        grid_origin = self.fs.grid_origin
        start = np.floor((lower - grid_origin) * [nk1, nk2, nk3]).astype(int)
        stop = np.ceil((upper - grid_origin) * [nk1, nk2, nk3]).astype(int)
        axes = [
            np.arange(a, b + 1) % n for a, b, n in zip(start, stop, (nk1, nk2, nk3))
        ]
        supercell_e = e_grid[np.ix_(*axes)]
        supercell_nx, supercell_ny, supercell_nz = supercell_e.shape

        try:
            verts_frac_coords, faces, normals, _ = marching_cubes(
                supercell_e,
                level=0.0,
                spacing=(1.0 / nk1, 1.0 / nk2, 1.0 / nk3),
                allow_degenerate=False,
            )
        except (RuntimeError, ValueError):
            return {
                "vertices": np.empty((0, 3), dtype=np.float32),
                "faces": np.empty((0, 3), dtype=np.uint32),
                "normals": np.empty((0, 3), dtype=np.float32),
                "values": np.empty((0,), dtype=np.float32),
                "bounds": {"min": 0.0, "max": 0.0},
            }

        verts_cart = np.dot(
            verts_frac_coords + start / [nk1, nk2, nk3] + grid_origin,
            reciprocal_lattice,
        ).astype(np.float32)

        cart_normals = -np.dot(normals * [nk1, nk2, nk3], inv_lattice_T)
        norm_lens = np.linalg.norm(cart_normals, axis=1, keepdims=True)
        cart_normals = np.divide(
            cart_normals,
            norm_lens,
            out=np.zeros_like(cart_normals),
            where=norm_lens != 0,
        ).astype(np.float32)

        # ----------------------------------------------------------------------
        # Multiphysics Property Sampling & Vertex Field Interpolation
        # ----------------------------------------------------------------------
        # Keep the marching grid; avoid float32 cancellation in physical differences.
        derivative_grid = e_grid.astype(np.float64)
        if property_name == "velocity":
            gradients = (
                np.stack(
                    [
                        (np.roll(derivative_grid, -1, axis=i) - np.roll(derivative_grid, 1, axis=i))
                        * n
                        / 2
                        for i, n in enumerate((nk1, nk2, nk3))
                    ],
                    axis=-1,
                )
                @ inv_lattice_T
            )
            sample = (verts_frac_coords * [nk1, nk2, nk3] + start).T
            sampled = np.column_stack(
                [
                    map_coordinates(
                        gradients[..., i], sample, order=1, mode="grid-wrap"
                    )
                    for i in range(3)
                ]
            )
            vertex_values = (
                np.linalg.norm(sampled, axis=1) * EV_TO_JOULE * ANG_TO_METER / HBAR
            ).astype(np.float32)

        elif property_name == "wavevector":
            vertex_values = np.linalg.norm(verts_cart, axis=1).astype(np.float32)

        elif property_name == "curvature":
            gradient = np.stack(
                [
                    (np.roll(derivative_grid, -1, i) - np.roll(derivative_grid, 1, i)) * n / 2
                    for i, n in enumerate((nk1, nk2, nk3))
                ],
                axis=-1,
            )
            gradient = gradient @ inv_lattice_T
            length = np.linalg.norm(gradient, axis=-1, keepdims=True)
            # Curvature is undefined at critical points. Treat roundoff-sized
            # gradients as zero consistently across FFT implementations.
            noise_floor = 64 * np.finfo(gradient.dtype).eps * max(1., float(length.max()))
            unit = np.divide(
                gradient, length, out=np.zeros_like(gradient), where=length > noise_floor
            )
            divergence = np.zeros_like(e_grid)
            for i, n in enumerate((nk1, nk2, nk3)):
                derivative = (np.roll(unit, -1, i) - np.roll(unit, 1, i)) * n / 2
                divergence += derivative @ inv_lattice_T[i]
            sample = (verts_frac_coords * [nk1, nk2, nk3] + start).T
            vertex_values = map_coordinates(
                divergence / 2, sample, order=1, mode="grid-wrap"
            ).astype(np.float32)

        elif property_name == "band_index":
            vertex_values = np.full(
                len(verts_cart), float(band_idx + 1), dtype=np.float32
            )

        elif property_name in ["orbital_projection", "scalar_color", "property"]:
            target_key = (
                "orbital_projection"
                if "orbital_projection" in self.fs.band_properties
                else "scalar_color"
            )
            if target_key in self.fs.band_properties:
                prop_3d = self.fs.band_properties[target_key][band_idx]
            elif "vector_color" in self.fs.band_properties:
                prop_3d = np.linalg.norm(
                    self.fs.band_properties["vector_color"][band_idx], axis=0
                )
            else:
                raise ValueError("Requested property is absent from the dataset.")

            if should_interp:
                prop_3d = FFTInterpolator.interpolate_3d(prop_3d, nk1, nk2, nk3)

            prop_supercell = prop_3d
            voxel_indices = verts_frac_coords * [nk1, nk2, nk3] + start
            vertex_values = map_coordinates(
                prop_supercell, voxel_indices.T, order=1, mode="grid-wrap"
            ).astype(np.float32)

        else:
            vertex_values = np.ones(len(verts_cart), dtype=np.float32)

        faces = faces.astype(np.uint32)

        if bz_mode in ["wigner_seitz", "extended_wigner_seitz"]:
            ws_planes = self._get_ws_clipping_planes()
            for p_norm, p_dist in ws_planes:
                verts_cart, faces, cart_normals, vertex_values = (
                    self._clip_mesh_by_plane(
                        verts_cart, faces, cart_normals, vertex_values, p_norm, p_dist
                    )
                )
        elif bz_mode in ("primitive", "full"):
            primitive_clipping_planes: List[Tuple[np.ndarray, float]] = []
            for i in range(3):
                plane_normal = inv_lattice[:, i]
                normal_mag = float(np.linalg.norm(plane_normal))
                unit_norm = plane_normal / (normal_mag + 1e-12)
                primitive_clipping_planes.append((-unit_norm.astype(np.float32), 0.0))
                primitive_clipping_planes.append(
                    (unit_norm.astype(np.float32), float(1.0 / normal_mag))
                )

            for p_norm, p_dist in primitive_clipping_planes:
                verts_cart, faces, cart_normals, vertex_values = (
                    self._clip_mesh_by_plane(
                        verts_cart, faces, cart_normals, vertex_values, p_norm, p_dist
                    )
                )

        verts_cart, faces, cart_normals, vertex_values = (
            self._clean_unreferenced_vertices(
                verts_cart, faces, cart_normals, vertex_values
            )
        )

        # Sample after clipping: translated seam vertices must see the same field,
        # independent of the finite extraction domain and clipping triangulation.
        gradient = np.stack([
            (np.roll(derivative_grid, -1, axis=i) - np.roll(derivative_grid, 1, axis=i)) * n / 2
            for i, n in enumerate((nk1, nk2, nk3))
        ], axis=-1) @ inv_lattice_T
        sample = ((verts_cart.astype(float) @ inv_lattice - grid_origin)
                  * [nk1, nk2, nk3]).T
        sampled_gradient = np.column_stack([
            map_coordinates(gradient[..., i], sample, order=1, mode="grid-wrap")
            for i in range(3)
        ])
        lengths = np.linalg.norm(sampled_gradient, axis=1, keepdims=True)
        cart_normals = np.divide(
            sampled_gradient, lengths, out=cart_normals.astype(float),
            where=lengths > 0,
        ).astype(np.float32)

        translation_vectors = self._get_translation_vectors(bz_mode)
        if len(translation_vectors) > 1 and len(faces) > 0:
            all_v, all_f, all_n, all_val = [], [], [], []
            offset = 0
            for t_vec in translation_vectors:
                all_v.append(verts_cart + t_vec)
                all_f.append(faces + offset)
                all_n.append(cart_normals)
                if property_name == "wavevector":
                    all_val.append(
                        np.linalg.norm(verts_cart + t_vec, axis=1).astype(np.float32)
                    )
                else:
                    all_val.append(vertex_values)
                offset += len(verts_cart)

            verts_cart = np.vstack(all_v).astype(np.float32)
            faces = np.vstack(all_f).astype(np.uint32)
            cart_normals = np.vstack(all_n).astype(np.float32)
            vertex_values = np.concatenate(all_val).astype(np.float32)

        return {
            "vertices": verts_cart,
            "faces": faces.astype(np.uint32),
            "normals": cart_normals,
            "values": vertex_values,
            "bounds": {
                "min": float(np.min(vertex_values)) if len(vertex_values) > 0 else 0.0,
                "max": float(np.max(vertex_values)) if len(vertex_values) > 0 else 1.0,
            },
        }

    def get_render_package(
        self,
        zoom_factor: float = 1.0,
        bz_mode: str = "wigner_seitz",
        property_name: str = "velocity",
        fermi_shift: float = 0.0,
    ) -> Dict[str, Any]:
        r"""
        Function: Batch-extracts and serializes all Fermi-crossing bands into Base64
        payloads.

        Args:
            zoom_factor: Input zoom factor.
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
            property_name: Requested velocity, curvature, wavevector, band, or stored
            field.
            fermi_shift: Rigid Fermi-level shift in eV.

        Returns:
            Result: Get render package.

        Usage:
            get_render_package(zoom_factor=zoom_factor, bz_mode=bz_mode,
            property_name=property_name, fermi_shift=fermi_shift)
        """
        target_ef = self.fs.fermi_energy + fermi_shift
        bands_geometry_list: List[Dict[str, Any]] = []

        for ib in range(self.fs.num_bands):
            band_energy_rel = self.fs.bands_energy[ib] - target_ef
            if not (np.min(band_energy_rel) <= 0.0 <= np.max(band_energy_rel)):
                continue

            mesh_dict = self.extract_isosurface(
                band_idx=ib,
                property_name=property_name,
                bz_mode=bz_mode,
                fermi_shift=fermi_shift,
                interp_data=(zoom_factor > 1.01),
                interp_zoom=zoom_factor,
            )
            if len(mesh_dict["faces"]) == 0:
                continue

            mesh_dict = _canonical_render_mesh(mesh_dict)
            bands_geometry_list.append(
                {
                    "band_index": ib,
                    "num_vertices": int(len(mesh_dict["vertices"])),
                    "num_faces": int(len(mesh_dict["faces"])),
                    "vertices_base64": to_base64_string(mesh_dict["vertices"]),
                    "normals_base64": to_base64_string(mesh_dict["normals"]),
                    "props_base64": to_base64_string(mesh_dict["values"]),
                    "indices_base64": to_base64_string(
                        mesh_dict["faces"], data_type=np.uint32
                    ),
                }
            )

        translation_vectors = self._get_translation_vectors(bz_mode)
        bz_edges = (
            self._get_ws_bz_edges(translation_vectors)
            if "wigner_seitz" in bz_mode
            else self._get_primitive_bz_edges(translation_vectors)
        )
        basis_geometry = self._get_basis_geometry()

        prop_min, prop_max = self.get_property_bounds(
            property_name=property_name,
            zoom_factor=zoom_factor,
            bz_mode=bz_mode,
            fermi_shift=fermi_shift,
        )
        prop_meta = self._SUPPORTED_PROPERTIES.get(
            property_name, {"label": property_name, "unit": r"\text{a.u.}"}
        )

        return {
            "bands_geometry": bands_geometry_list,
            "brillouin_zone_edges": bz_edges,
            "basis_geometry": basis_geometry,
            "high_symmetry_kpoints": basis_geometry.get("kpoints", []),
            "kpath_lines": basis_geometry.get("kpath_lines", []),
            "reciprocal_lattice": self.fs.reciprocal_lattice.tolist(),
            "number_of_bands": self.fs.num_bands,
            "fermi_energy": self.fs.fermi_energy,
            "fermi_shift": fermi_shift,
            "grid_dim": list(self.fs.k_grid),
            "property_name": property_name,
            "unit_label": f"{prop_meta['label']}\\ ({prop_meta['unit']})",
            "data_min": prop_min,
            "data_max": prop_max,
        }

    def to_frontend_payload(
        self,
        band_idx: int = 0,
        property_name: str = "velocity",
        bz_mode: str = "wigner_seitz",
        fermi_shift: float = 0.0,
        interp_data: bool = False,
        interp_spacing: Optional[float] = None,
        interp_zoom: float = 1.0,
        interp_grid: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, Any]:
        r"""
        Function: Exports single-band Fermi surface geometry into binary Base64 payload
        format.

        Args:
            band_idx: Zero-based band index.
            property_name: Requested velocity, curvature, wavevector, band, or stored
            field.
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
            fermi_shift: Rigid Fermi-level shift in eV.
            interp_data: Whether to resample the periodic energy grid.
            interp_spacing: Requested reciprocal grid spacing, or None.
            interp_zoom: Grid refinement factor.
            interp_grid: Explicit target grid dimensions, or None.

        Returns:
            Result: To frontend payload.

        Usage:
            to_frontend_payload(band_idx=band_idx, property_name=property_name,
            bz_mode=bz_mode, fermi_shift=fermi_shift, interp_data=interp_data,
            interp_spacing=interp_spacing, interp_zoom=interp_zoom,
            interp_grid=interp_grid)
        """
        iso = self.extract_isosurface(
            band_idx=band_idx,
            property_name=property_name,
            bz_mode=bz_mode,
            fermi_shift=fermi_shift,
            interp_data=interp_data,
            interp_spacing=interp_spacing,
            interp_zoom=interp_zoom,
            interp_grid=interp_grid,
        )

        iso = _canonical_render_mesh(iso)
        verts = iso["vertices"].astype(np.float32)
        normals = iso["normals"].astype(np.float32)
        values = iso["values"].astype(np.float32)
        faces = iso["faces"].astype(np.uint32)

        return {
            "band_idx": band_idx,
            "property_name": property_name,
            "bz_mode": bz_mode,
            "fermi_shift": fermi_shift,
            "num_vertices": len(verts),
            "num_faces": len(faces),
            "bounds": iso["bounds"],
            "vertices_b64": base64.b64encode(verts.tobytes()).decode("ascii"),
            "normals_b64": base64.b64encode(normals.tobytes()).decode("ascii"),
            "values_b64": base64.b64encode(values.tobytes()).decode("ascii"),
            "faces_b64": base64.b64encode(faces.tobytes()).decode("ascii"),
        }

    # =========================================================================
    # ADVANCED EXTENSIONS: Pocket Carrier Integrator, 2D Onsager Slice & Nesting
    # =========================================================================

    def extract_pocket_topology(
        self, band_idx: int = 0, fermi_shift: float = 0.0
    ) -> List[Dict[str, Any]]:
        r"""
        Function: Classify connected mesh components and integrate closed surfaces.
        Return is_closed=False and pocket_type="Open" for noncontractible or
        nonmanifold components; volume_ang3 and carrier_density_cm3 are None.
        Periodic endpoint vertices are identified in a grid-aligned primitive cell,
        then connected components are lifted to Cartesian space. A nonzero lattice
        winding prevents assigning a finite pocket volume. Closed-surface carrier
        density assumes spin degeneracy two. Signed volume determines electron or
        hole character after correcting for reciprocal-basis handedness.

        Args:
            band_idx: Zero-based band index.
            fermi_shift: Rigid Fermi-level shift in eV.

        Returns:
            list: Component metadata with closed-surface volumes or None.

        Usage:
            extract_pocket_topology(band_idx=band_idx, fermi_shift=fermi_shift)
        """
        if not _HAS_SKIMAGE or not _HAS_SCIPY_SPATIAL:
            raise ImportError("scikit-image and scipy are required for pocket topology.")
        if not (0 <= band_idx < self.fs.num_bands):
            raise IndexError("Band index out of range.")
        if not np.isfinite(fermi_shift):
            raise ValueError("fermi_shift must be finite.")
        lattice = self.fs.reciprocal_lattice
        sizes = np.asarray(self.fs.k_grid)
        field = (self.fs.bands_energy[band_idx] - self.fs.fermi_energy
                 - fermi_shift).astype(np.float32)
        # A grid-aligned fundamental parallelepiped avoids WS clipping seams.
        # Its duplicated endpoints are identified on the fractional three-torus.
        try:
            vertices, faces, _, _ = marching_cubes(
                np.pad(field, ((0, 1),) * 3, mode="wrap"), level=0.,
                spacing=tuple(1. / sizes), allow_degenerate=False,
            )
        except (ValueError, RuntimeError):
            return []
        fractional = vertices.astype(float) + self.fs.grid_origin
        wrapped = fractional % 1.
        pairs = _scipy_spatial.cKDTree(wrapped, boxsize=1.).query_pairs(2e-7)
        parent = np.arange(len(wrapped))

        def root(index):
            """Function: Find and compress a periodic vertex equivalence class.

            Args: index: Original vertex index.
            Returns: Representative index.
            Usage: representative = root(index).
            """
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for left, right in pairs:
            # Identify opposite endpoint copies, not nearby distinct interior sites.
            if np.max(np.abs(vertices[left] - vertices[right])) > .5:
                parent[root(right)] = root(left)
        labels = np.array([root(i) for i in range(len(parent))])
        representatives, mapping = np.unique(labels, return_inverse=True)
        fractional = wrapped[representatives]
        faces = mapping[faces]
        valid = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                 & (faces[:, 2] != faces[:, 0]))
        faces = faces[valid]
        # Lift each torus component along its short grid edges. An inconsistent
        # integer displacement around a loop detects a noncontractible sheet;
        # such a sheet has no finite enclosed Euclidean pocket volume.
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        neighbors = collections.defaultdict(list)
        for left, right in edges:
            neighbors[left].append(right)
            neighbors[right].append(left)
        lifted = np.full_like(fractional, np.nan)
        winding_vertices = np.zeros(len(fractional), dtype=bool)
        for first in neighbors:
            if np.isfinite(lifted[first, 0]):
                continue
            queue = collections.deque([first])
            lifted[first] = fractional[first]
            component, winding = [], False
            while queue:
                left = queue.popleft()
                component.append(left)
                for right in neighbors[left]:
                    delta = fractional[right] - fractional[left]
                    delta -= np.rint(delta)
                    candidate = lifted[left] + delta
                    if not np.isfinite(lifted[right, 0]):
                        lifted[right] = candidate
                        queue.append(right)
                    elif np.max(np.abs(candidate - lifted[right])) > 1e-5:
                        winding = True
            if winding:
                winding_vertices[component] = True
        verts = lifted @ lattice
        normals = np.zeros_like(verts)
        if len(faces) == 0:
            return []

        # 1. Build vertex-to-face adjacency map for graph breadth-first traversal
        adj_faces = collections.defaultdict(list)
        for f_idx, face in enumerate(faces):
            for v_idx in face:
                adj_faces[v_idx].append(f_idx)

        visited_faces = np.zeros(len(faces), dtype=bool)
        pockets: List[Dict[str, Any]] = []

        # 2. Traverse connected triangular components
        for f_start in range(len(faces)):
            if visited_faces[f_start]:
                continue

            queue = collections.deque([f_start])
            visited_faces[f_start] = True
            component_faces = []

            while queue:
                curr_face = queue.popleft()
                component_faces.append(curr_face)
                for v in faces[curr_face]:
                    for neighbor_f in adj_faces[v]:
                        if not visited_faces[neighbor_f]:
                            visited_faces[neighbor_f] = True
                            queue.append(neighbor_f)

            c_faces = faces[np.array(component_faces)]

            # Compact the lifted component for edge incidence and integration.
            c_verts, c_faces_reindex, _, _ = self._clean_unreferenced_vertices(
                verts, c_faces, normals, np.empty(len(verts), dtype=np.float32)
            )

            edges = np.sort(
                np.vstack(
                    (
                        c_faces_reindex[:, [0, 1]],
                        c_faces_reindex[:, [1, 2]],
                        c_faces_reindex[:, [2, 0]],
                    )
                ),
                axis=1,
            )
            _, counts = np.unique(edges, axis=0, return_counts=True)
            closed = bool(np.all(counts == 2) and not
                          np.any(winding_vertices[np.unique(c_faces)]))
            # Center in float64 before triple products: a closed mesh volume is
            # translation invariant, while float32 products near a lifted cell lose precision.
            volume_vertices = c_verts.astype(np.float64)
            volume_vertices -= np.mean(volume_vertices, axis=0)
            v0, v1, v2 = (volume_vertices[c_faces_reindex[:, i]] for i in range(3))
            # Marching-cubes winding is defined in fractional grid coordinates.
            signed_volume = float(np.sum(v0 * np.cross(v1, v2)) / 6
                                  * np.sign(np.linalg.det(lattice)))
            vol = abs(signed_volume) if closed else None
            carrier_density = 2 * vol / (2 * np.pi) ** 3 * 1e24 if closed else None
            center = np.mean(c_verts, axis=0)
            pocket_type = (
                ("Electron" if signed_volume > 0 else "Hole") if closed else "Open"
            )

            pockets.append(
                {
                    "pocket_index": len(pockets) + 1,
                    "is_closed": closed,
                    "spin_degeneracy_assumed": 2,
                    "pocket_type": pocket_type,
                    "center_k": center.tolist(),
                    "volume_ang3": vol,
                    "carrier_density_cm3": carrier_density,
                    "num_vertices": int(len(c_verts)),
                    "num_faces": int(len(c_faces_reindex)),
                }
            )

        return pockets

    def _reconstruct_periodic_section(
        self, normal, offset, u_dir, v_dir, max_extent, resolution, field,
        initial_values,
    ):
        """Function: Trace full planar orbits before applying first-zone ownership.

        Args:
            normal/offset: Unit Cartesian plane normal and signed distance.
            u_dir/v_dir: Orthonormal Cartesian plane axes.
            max_extent/resolution: Original sampling window and pixel density.
            field: Endpoint-free periodic energy relative to the requested level.
            initial_values: Unmasked samples on the original plane window.

        Returns:
            tuple: Complete orbit polylines, signed area magnitude or None, and
            open state. Only in-plane reciprocal translations identify copies.
            Nested boundaries retain their signs. Unresolved curves at the finite
            tracing limit remain open; endpoints are never artificially joined.

        Usage:
            loops, area, is_open = self._reconstruct_periodic_section(...).
        """
        lattice = self.fs.reciprocal_lattice
        inv_lat = np.linalg.inv(lattice)
        step = 2 * max_extent / (resolution - 1)
        planes = self._get_ws_clipping_planes()
        plane_normals = np.array([p[0] for p in planes])
        plane_distances = np.array([p[1] for p in planes])
        axes = np.stack([u_dir, v_dir])

        def crosses_zone(points):
            """Function: Test polyline/convex-zone intersection by segment clipping.

            Args: points: Plane coordinates with shape (N, 2).
            Returns: bool; at least one segment intersects the first BZ.
            Usage: owned = crosses_zone(points).
            """
            distances = (points @ axes + normal * offset) @ plane_normals.T
            distances -= plane_distances
            start, delta = distances[:-1], np.diff(distances, axis=0)
            low, high = np.zeros(len(start)), np.ones(len(start))
            valid = np.ones(len(start), dtype=bool)
            for j in range(len(planes)):
                moving = np.abs(delta[:, j]) > 1e-14
                crossing = np.divide(-start[:, j], delta[:, j],
                                     out=np.zeros(len(start)), where=moving)
                high = np.where(delta[:, j] > 1e-14,
                                np.minimum(high, crossing), high)
                low = np.where(delta[:, j] < -1e-14,
                               np.maximum(low, crossing), low)
                valid &= moving | (start[:, j] <= 1e-12)
            return bool(np.any(valid & (low <= high + 1e-12)))

        def contains(polygon, point):
            """Function: Test polygon nesting with an even-odd horizontal ray.

            Args: polygon: Closed planar vertices. point: A point on another loop.
            Returns: bool; point is inside the polygon.
            Usage: nested = contains(outer, inner[0]).
            """
            a, b = polygon[:-1], polygon[1:]
            crossing = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
            a, b = a[crossing], b[crossing]
            x = a[:, 0] + (point[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
            return bool(np.count_nonzero(x > point[0]) % 2)

        # Preserve the original pixel spacing and grid phase when adding a halo.
        # Two expansions bound work; a still-unclosed orbit is reported as Open.
        for expansion in range(3):
            padding = (resolution - 1) * (2**expansion - 1) // 2
            lower = -max_extent - padding * step
            count = resolution + 2 * padding
            if expansion == 0:
                values = initial_values
            else:
                line = lower + np.arange(count) * step
                u, v = np.meshgrid(line, line, indexing="xy")
                cart = normal * offset + u[..., None] * u_dir + v[..., None] * v_dir
                sample = ((row_map(cart, inv_lat) - self.fs.grid_origin) % 1.) * self.fs.k_grid
                values = map_coordinates(field, sample.reshape(-1, 3).T,
                                         order=3, mode="grid-wrap").reshape(count, count)
            closed, open_owned = [], []
            for contour in measure.find_contours(values, level=0.):
                points = lower + contour[:, ::-1] * step
                owned = crosses_zone(points)
                if len(points) > 3 and np.allclose(contour[0], contour[-1], atol=1e-8):
                    closed.append((points, owned))
                elif owned:
                    open_owned.append(points)
            if not open_owned:
                break

        # Include nested holes/regions even when the inner boundary itself lies
        # outside the first BZ. Signed contour orientation supplies subtraction.
        owned_polygons = [polygon for polygon, owned in closed if owned]
        selected = [polygon for polygon, owned in closed if owned or any(
            contains(other, polygon[0]) or contains(polygon, other[0])
            for other in owned_polygons
        )]
        unique, descriptors = [], []
        for polygon in selected:
            cross = (polygon[:-1, 0] * polygon[1:, 1]
                     - polygon[1:, 0] * polygon[:-1, 1])
            area = float(np.sum(cross) / 2)
            if abs(area) < 1e-20:
                continue
            center = np.sum((polygon[:-1] + polygon[1:]) * cross[:, None], axis=0) / (6 * area)
            duplicate = False
            for other, other_area, other_center in descriptors:
                shift_indices = np.rint(((center - other_center) @ axes) @ inv_lat)
                if not np.any(shift_indices) or area * other_area <= 0:
                    continue
                shift_cart = shift_indices @ lattice
                if abs(shift_cart @ normal) > 1e-10 * max(1., np.linalg.norm(shift_cart)):
                    continue
                shift = axes @ shift_cart
                if np.linalg.norm(center - other_center - shift) > step:
                    continue
                # Identical periodic curves can have different polygon sampling
                # phases. Require bidirectional agreement within two pixels.
                shifted = other + shift
                if (np.max(_scipy_spatial.cKDTree(shifted).query(polygon)[0]) <= 2 * step
                        and np.max(_scipy_spatial.cKDTree(polygon).query(shifted)[0]) <= 2 * step):
                    duplicate = True
                    break
            if not duplicate:
                unique.append(polygon.tolist())
                descriptors.append((polygon, area, center))
        unique.extend(points.tolist() for points in open_owned)
        area = None if open_owned else abs(float(sum(item[1] for item in descriptors)))
        return unique, area, bool(open_owned)

    def extract_slice_cross_section(
        self,
        band_idx: int = 0,
        plane_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        offset: float = 0.0,
        fermi_shift: float = 0.0,
        resolution: int = 256,
    ) -> Dict[str, Any]:
        r"""
        Function: Sample a plane and reconstruct complete periodic section orbits
        intersecting the certified first Brillouin zone. Continue boundary-cut curves
        in the periodic field without changing the plane or joining their endpoints.
        Count in-plane reciprocal translations once; signed nested boundaries retain
        holes. Report area/Onsager frequency only when all owned orbits close within
        the bounded tracing window. This evaluates the requested offset, not an
        extremum. The returned slice matrix remains NaN outside the first zone;
        complete contour coordinates may extend beyond that displayed window.

        Args:
            band_idx: Zero-based band index.
            plane_normal: Nonzero Cartesian plane normal.
            offset: Signed Cartesian plane distance from Gamma.
            fermi_shift: Rigid Fermi-level shift in eV.
            resolution: Number of samples along each plane axis.

        Returns:
            dict: Contours, masked samples, area, frequency, and closure state.

        Usage:
            extract_slice_cross_section(band_idx=band_idx, plane_normal=plane_normal,
            offset=offset, fermi_shift=fermi_shift, resolution=resolution)
        Numerical profile: E-(Ef+shift) is filtered before periodic cubic sampling;
        ordered row-FMA maps Cartesian coordinates. Published oriented loops integrate
        sequentially in their retained order, preserving signed holes and open totals.
        """
        if not isinstance(resolution, (int, np.integer)) or resolution < 3:
            raise ValueError("resolution must be an integer >= 3.")
        norm_vec = np.array(plane_normal, dtype=float)
        if norm_vec.shape != (3,) or not np.isfinite(norm_vec).all():
            raise ValueError("plane_normal must be a finite triple.")
        n_len = np.linalg.norm(norm_vec)
        if n_len < 1e-6:
            raise ValueError("plane_normal must be nonzero.")
        else:
            norm_vec /= n_len

        z_axis = np.array([0.0, 0.0, 1.0])
        x_axis = np.array([1.0, 0.0, 0.0])
        if abs(norm_vec[2]) < 0.9:
            v_proj = z_axis - np.dot(z_axis, norm_vec) * norm_vec
            v_dir = v_proj / np.linalg.norm(v_proj)
            u_dir = np.cross(v_dir, norm_vec)
        else:
            u_proj = x_axis - np.dot(x_axis, norm_vec) * norm_vec
            u_dir = u_proj / np.linalg.norm(u_proj)
            v_dir = np.cross(norm_vec, u_dir)

        zone, _ = KPath._compute_wigner_seitz_cell(self.fs.reciprocal_lattice)
        zone = np.asarray(zone)
        max_extent = float(np.linalg.norm(zone, axis=1).max() * 1.01)

        u_lin = np.linspace(-max_extent, max_extent, resolution)
        v_lin = np.linspace(-max_extent, max_extent, resolution)
        U, V = np.meshgrid(u_lin, v_lin, indexing="xy")

        pts_cart = (
            norm_vec[None, None, :] * offset
            + U[..., None] * u_dir[None, None, :]
            + V[..., None] * v_dir[None, None, :]
        )

        inv_lat = np.linalg.inv(self.fs.reciprocal_lattice)
        frac_pts = (row_map(pts_cart, inv_lat) - self.fs.grid_origin) % 1.0
        gx = frac_pts[..., 0] * self.fs.k_grid[0]
        gy = frac_pts[..., 1] * self.fs.k_grid[1]
        gz = frac_pts[..., 2] * self.fs.k_grid[2]

        target_ef = self.fs.fermi_energy + fermi_shift
        e_grid = self.fs.bands_energy[band_idx] - target_ef
        slice_vals = map_coordinates(
            e_grid, [gx.ravel(), gy.ravel(), gz.ravel()], order=3, mode="grid-wrap"
        ).reshape((resolution, resolution))

        inside = np.ones(slice_vals.shape, dtype=bool)
        for normal, distance in self._get_ws_clipping_planes():
            inside &= pts_cart @ normal <= distance + 1e-12
        contours = measure.find_contours(slice_vals, level=0.0, mask=inside)
        has_open_contours = False
        total_area = 0.0
        contour_lines_2d = []

        du = 2.0 * max_extent / (resolution - 1.0)
        dv = 2.0 * max_extent / (resolution - 1.0)

        for c in contours:
            u_pts = -max_extent + c[:, 1] * du
            v_pts = -max_extent + c[:, 0] * dv
            contour_lines_2d.append(np.column_stack([u_pts, v_pts]).tolist())

            if len(u_pts) > 2 and np.allclose(c[0], c[-1], atol=1e-8):
                total_area += 0.5 * np.sum(
                    u_pts[:-1] * v_pts[1:] - u_pts[1:] * v_pts[:-1]
                )
            else:
                has_open_contours = True

        total_area = abs(float(total_area)) if not has_open_contours else None
        if has_open_contours:
            contour_lines_2d, total_area, has_open_contours = (
                self._reconstruct_periodic_section(
                    norm_vec, offset, u_dir, v_dir, max_extent, resolution,
                    e_grid, slice_vals,
                )
            )
        slice_vals = np.where(inside, slice_vals, np.nan)
        published_loops = []
        for loop in contour_lines_2d:
            if len(loop) > 1 and loop[0] == loop[-1]:
                body = loop[:-1]
                first = min(range(len(body)), key=lambda i: tuple(body[i]))
                body = body[first:] + body[:first]
                loop = body + [body[0]]
            published_loops.append(loop)
        contour_lines_2d = sorted(published_loops)
        # Integrate the actual published oriented loops in their retained order.
        # Opposite hole orientation remains signed; open totals stay undefined.
        signed_area = 0.0
        for loop in contour_lines_2d:
            if len(loop) > 1 and loop[0] == loop[-1]:
                for first, second in zip(loop[:-1], loop[1:]):
                    signed_area += (float(first[0])*float(second[1])
                                    - float(second[0])*float(first[1])) / 2.0
        total_area = None if has_open_contours else abs(signed_area)
        onsager_freq = ONSAGER_FACTOR * total_area if total_area is not None else None

        return {
            "cross_section_area_ang2": total_area,
            "has_open_contours": has_open_contours,
            "is_extremal": False,
            "onsager_frequency_tesla": onsager_freq,
            "contour_loops_2d": contour_lines_2d,
            "slice_matrix": slice_vals,
            "max_extent": max_extent,
        }

    def compute_fermi_nesting_jdos(
        self,
        band_idx: int = 0,
        fermi_shift: float = 0.0,
        energy_broadening: float = 0.04,
        q_grid: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        r"""
        Function: Compute peak-normalized single-band Gaussian Fermi-surface nesting by
        periodic FFT autocorrelation. Return a finite zero array when all Gaussian
        weights underflow. This dimensionless joint density of states is not a Lindhard
        susceptibility; energy_broadening must be finite and positive.

        Args:
            band_idx: Zero-based band index.
            fermi_shift: Rigid Fermi-level shift in eV.
            energy_broadening: Positive Gaussian energy width in eV.
            q_grid: Optional periodic energy-grid dimensions before correlation.

        Returns:
            ndarray: Finite peak-normalized correlation on the shifted q grid.

        Usage:
            compute_fermi_nesting_jdos(band_idx=band_idx, fermi_shift=fermi_shift,
            energy_broadening=energy_broadening, q_grid=q_grid)
        """
        target_ef = self.fs.fermi_energy + fermi_shift
        e_grid = self.fs.bands_energy[band_idx] - target_ef

        if q_grid is not None:
            e_grid = FFTInterpolator.interpolate_3d(
                e_grid, q_grid[0], q_grid[1], q_grid[2]
            )

        if not np.isfinite(energy_broadening) or energy_broadening <= 0:
            raise ValueError("energy_broadening must be finite and positive.")
        sigma = energy_broadening
        weight_field = (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * np.exp(
            -0.5 * (e_grid / sigma) ** 2
        )

        w_k = np.fft.fftn(weight_field)
        autocorr = np.fft.ifftn(np.abs(w_k) ** 2)
        jdos_q = np.real(np.fft.fftshift(autocorr))
        peak = np.max(jdos_q)
        return ((jdos_q / peak) if peak > 0 else np.zeros_like(jdos_q)).astype(
            np.float32
        )

    # =========================================================================
    # Terminal and Jupyter Plotly Standalone Visualizers
    # =========================================================================

    def plot_plotly(
        self,
        band_idx: int = 0,
        property_name: str = "velocity",
        bz_mode: str = "wigner_seitz",
        colormap: str = "Jet",
        fermi_shift: float = 0.0,
        interp_data: bool = False,
        interp_spacing: Optional[float] = None,
        interp_zoom: float = 1.0,
        show: bool = True,
    ) -> Any:
        r"""
        Function: Renders an interactive 3D Fermi surface mesh using standalone Plotly.

        Args:
            band_idx: Zero-based band index.
            property_name: Requested velocity, curvature, wavevector, band, or stored
            field.
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
            colormap: Input colormap.
            fermi_shift: Rigid Fermi-level shift in eV.
            interp_data: Whether to resample the periodic energy grid.
            interp_spacing: Requested reciprocal grid spacing, or None.
            interp_zoom: Grid refinement factor.
            show: Input show.

        Returns:
            Result: Plot plotly.

        Usage:
            plot_plotly(band_idx=band_idx, property_name=property_name, bz_mode=bz_mode,
            colormap=colormap, fermi_shift=fermi_shift, interp_data=interp_data,
            interp_spacing=interp_spacing, interp_zoom=interp_zoom, show=show)
        """
        from tools.atomkit.fermi_surface_plotter import plot_fermi_surface

        return plot_fermi_surface(
            self,
            band_idx=band_idx,
            property_name=property_name,
            bz_mode=bz_mode,
            colormap=colormap,
            fermi_shift=fermi_shift,
            interp_data=interp_data,
            interp_spacing=interp_spacing,
            interp_zoom=interp_zoom,
            show=show,
        )

    def plot_all_fermi_anisotropy(
        self,
        bz_mode: str = "wigner_seitz",
        colormap: str = "Jet",
        fermi_shift: float = 0.0,
        interp_zoom: float = 1.0,
        show: bool = True,
    ) -> Any:
        r"""
        Function: Overlays all Fermi-crossing bands in a single standalone Plotly
        viewport.

        Args:
            bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
            colormap: Input colormap.
            fermi_shift: Rigid Fermi-level shift in eV.
            interp_zoom: Grid refinement factor.
            show: Input show.

        Returns:
            Result: Plot all fermi anisotropy.

        Usage:
            plot_all_fermi_anisotropy(bz_mode=bz_mode, colormap=colormap,
            fermi_shift=fermi_shift, interp_zoom=interp_zoom, show=show)
        """
        from tools.atomkit.fermi_surface_plotter import plot_all_bands

        return plot_all_bands(
            self,
            bz_mode=bz_mode,
            colormap=colormap,
            fermi_shift=fermi_shift,
            interp_zoom=interp_zoom,
            show=show,
        )


# ==============================================================================
# 6. Multi-Band Comparison Standalone Helpers
# ==============================================================================


def plot_all_fermi_anisotropy(
    fs_data: FermiSurfaceData,
    bz_mode: str = "wigner_seitz",
    colormap: str = "Jet",
    fermi_shift: float = 0.0,
    interp_data: bool = False,
    interp_spacing: Optional[float] = None,
    interp_zoom: float = 1.0,
    interp_grid: Optional[Tuple[int, int, int]] = None,
    show: bool = True,
) -> Any:
    r"""
    Function: Overlays all Fermi-crossing bands in a single standalone Plotly viewport.

    Args:
        fs_data: Input fs data.
        bz_mode: primitive, full, wigner_seitz, or extended_wigner_seitz.
        colormap: Input colormap.
        fermi_shift: Rigid Fermi-level shift in eV.
        interp_data: Whether to resample the periodic energy grid.
        interp_spacing: Requested reciprocal grid spacing, or None.
        interp_zoom: Grid refinement factor.
        interp_grid: Explicit target grid dimensions, or None.
        show: Input show.

    Returns:
        Result: Plot all fermi anisotropy.

    Usage:
        plot_all_fermi_anisotropy(fs_data=fs_data, bz_mode=bz_mode, colormap=colormap,
        fermi_shift=fermi_shift, interp_data=interp_data, interp_spacing=interp_spacing,
        interp_zoom=interp_zoom, interp_grid=interp_grid, show=show)
    """
    # The external plotter imports a different FermiSurfaceData class.
    # Keep the CANVAS analysis owner and supply interpolation controls when
    # the host requests a mesh for each band crossing the shifted Fermi level.
    class _BandPlotAnalysis(FermiSurfaceAnalysis):
        def extract_isosurface(self, **kwargs):
            kwargs.update(
                interp_data=interp_data or kwargs.get("interp_data", False),
                interp_spacing=interp_spacing,
                interp_grid=interp_grid,
            )
            return super().extract_isosurface(**kwargs)

    return _BandPlotAnalysis(fs_data).plot_all_fermi_anisotropy(
        bz_mode=bz_mode,
        colormap=colormap,
        fermi_shift=fermi_shift,
        interp_zoom=interp_zoom,
        show=show,
    )
