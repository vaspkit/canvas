# structure_kpath.py
# Implements the SeeK-path algorithm by faithfully reproducing the logic
# from the kpath3d.f90 Fortran code. This includes manually calculating
# the primitive cell from the conventional cell using transformation matrices.

from __future__ import annotations
from bisect import bisect_left
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Dict, Any, List, Tuple
import numpy as np
import warnings
import math
import spglib
import periodictable
from typing import Dict, Any
import argparse
import os

# Use TYPE_CHECKING to avoid runtime circular imports
if TYPE_CHECKING:
    try:
        # Case A: Relative Import (Standard Package Mode)
        # Used when opening the project root in IDE.
        from .structure import Structure
    except ImportError:
        # Case B: Direct Import (Script/Debug Mode)
        # Used when opening the 'core' folder directly in IDE.
        from structure import Structure

def detect_structure_dimension(structure: Any, vacuum_threshold: float = 4.5) -> int:
    """
    Detects physical dimensionality (0D/1D/2D/3D).
    Safely handles both Structure domain instances and raw dict payloads.
    """
    try:
        # Support both Structure objects and raw JSON dicts
        if isinstance(structure, dict):
            lattice_raw = structure.get('lattice_vectors') or structure.get('lattice')
            species_raw = structure.get('atomic_species') or structure.get('species')
            coords_raw = structure.get('fractional_positions') or structure.get('frac_coords') or structure.get('coords')
        else:
            lattice_raw = getattr(structure, 'lattice_vectors', getattr(structure, 'lattice', None))
            species_raw = getattr(structure, 'atomic_species', getattr(structure, 'species', []))
            coords_raw = getattr(structure, 'frac_coords', getattr(structure, 'coords', None))

        if callable(lattice_raw): lattice_raw = lattice_raw()
        if callable(species_raw): species_raw = species_raw()
        if callable(coords_raw): coords_raw = coords_raw()

        if lattice_raw is None or coords_raw is None:
            return 3

        lattice = np.array(lattice_raw, dtype=np.float64)
        if np.abs(np.linalg.det(lattice)) < 1e-5:
            return 3

        num_atoms = len(species_raw) if species_raw is not None else len(coords_raw)
        if num_atoms == 0:
            return 3

        frac_coords = np.array(coords_raw, dtype=np.float64) % 1.0

        reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(lattice).T
        b_norms = np.linalg.norm(reciprocal_matrix, axis=1)
        d_perp = 2.0 * np.pi / b_norms

        vacuum_flags = [False, False, False]
        for axis in range(3):
            coords_1d = np.sort(frac_coords[:, axis])
            if num_atoms == 1:
                max_gap = 1.0
            else:
                gaps = np.diff(coords_1d)
                periodic_gap = 1.0 + coords_1d[0] - coords_1d[-1]
                max_gap = max(float(np.max(gaps)), float(periodic_gap))

            vacuum_thickness = max_gap * d_perp[axis]
            if vacuum_thickness > vacuum_threshold:
                vacuum_flags[axis] = True

        vacuum_count = sum(vacuum_flags)
        if vacuum_count == 0: return 3
        if vacuum_count == 1: return 2
        if vacuum_count == 2: return 1
        return 0
    except Exception as e:
        print(f"[WARN] Dimension detection fallback to 3D due to error: {e}")
        return 3

class KPath:
    """
    Analyzes and stores the high-symmetry k-point path for a crystal structure,
    following the explicit SeeK-path methodology.

    This class is intended to be accessed via the `structure.kpath` property.
    It rigorously follows the procedure outlined by Hinuma et al.:
    1. Find the standardized conventional cell using spglib.
    2. Look up the standard transformation matrix 'P' for the given Bravais type.
    3. Manually compute the standardized primitive cell by applying 'P'.
    4. Determine the specific SeeK-path case (extended Bravais type).
    5. Load the corresponding k-path data from a built-in database.

    Attributes:
        path (List[List[str]]): The suggested list of k-path segments.
        points (Dict[str, List[float]]): A dictionary of high-symmetry point labels
            and their fractional coordinates in the reciprocal space of the primitive cell.
        primitive_structure (Structure): The standardized primitive cell for which the
            k-path is defined. Band structure calculations should use this structure.
        conventional_structure (Structure): The standardized conventional cell from which
            the primitive cell was derived.
        extended_bravais_type (str): The specific SeeK-path label (e.g., 'cF1', 'tI2').
    """

    def __init__(
        self, 
        structure: 'Structure', 
        dimension: Optional[int] = None, 
        symprec: float = 1e-5, 
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True
    ) -> None:
        """
        Analyzes and computes the high-symmetry k-point path and Brillouin Zone geometry.

        Args:
            structure (Structure): Input crystal structure object.
            dimension (Optional[int]): Physical dimensionality (1D, 2D, or 3D). Auto-detected if None.
            symprec (float): Symmetry tolerance in Angstroms for spglib cell refinement.
            include_mirrored_path (bool): If True, applies time-reversal symmetry to generate mirrored k-paths.
            primitive_reduction (bool): If True, executes spglib cell standardization and reduction to primitive cell.
                If False, bypasses reduction to preserve exact input lattice (e.g., for supercells or defect cells).
        """
        try:
            from .structure import Structure
        except ImportError:
            import sys, os
            core_dir = os.path.dirname(os.path.abspath(__file__))
            if core_dir not in sys.path:
                sys.path.insert(0, core_dir)
            from structure import Structure

        self._structure_class = Structure
        self.symprec = symprec
        self._initial_structure = structure
        self.include_mirrored_path = include_mirrored_path
        self.primitive_reduction = primitive_reduction

        # Automatically detect structure dimension if not explicitly provided
        self.dimension = dimension if dimension is not None else detect_structure_dimension(structure)

        self.path: List[List[str]] = []
        self.points: Dict[str, List[float]] = {}
        self.primitive_structure: Optional[Structure] = None
        self.conventional_structure: Optional[Structure] = None
        self.extended_bravais_type: Optional[str] = None

        # Intercept routing: Execute standard physics engine if primitive reduction is enabled;
        # otherwise, initialize unreduced supercell context directly with zero overhead.
        if self.primitive_reduction:
            self._find_kpath()
        else:
            self._init_unreduced_context()

    @classmethod
    def get_supported_formats(cls) -> Dict[str, str]:
        """
        [Class Method] Returns a dictionary mapping all supported K-Path export formats 
        to their descriptive names.
        """
        return {
            "vasp": "VASP (Line-mode KPOINTS)",
            "vasp_explicit": "VASP (Explicit Unrolled K-Points)",
            "qe": "Quantum ESPRESSO (K_POINTS crystal_b)",
            "abacus": "ABACUS (KPT Line-mode)",
            "cp2k": "CP2K (&BAND_STRUCTURE block)",
            "castep": "CASTEP (%BLOCK KPOINT_PATH)",
            "siesta": "SIESTA (%block BandLines)",
            "phonopy": "Phonopy (band.conf)",
            "wannier90": "Wannier90 (begin kpoint_path)",
            "abinit": "ABINIT (kptbounds & ndivk)",
            "fhi_aims": "FHI-aims (output k_point_path)",
            "dftb_plus": "DFTB+ (Klines syntax)",
            "openmx": "OpenMX (Band.kpath)",
            "wien2k": "WIEN2k (case.klist_band)",
            "crystal": "CRYSTAL (BAND block)",
            "elk": "Elk (plot1d card)",
            "exciting": "EXCITING (<bandstructure> XML)",
            "jdftx": "JDFTx (kpoint-path cards)",
            "bigdft": "BigDFT (YAML kpt_path)",
            "octopus": "Octopus (%KPointsPath)",
            "rmg": "RMG (kpoint_path block)",
            "ams_band": "AMS BAND (Kspace Path)",
            "shengbte": "ShengBTE (BTE.qpoints)",
            "tdep": "TDEP (infile.qpoints_path)",
            "phono3py": "Phono3py (band.conf pair format)",
            "berkeleygw": "BerkeleyGW (k.in format)",
            "yambo": "Yambo (BSKptL syntax)",
            "west": "WEST GW (WEST_kpoints)",
            "wanniertools": "WannierTools (&KPATH_BULK)",
            "atk": "Quantum ATK (BandRoute script)",
            "kwant": "Kwant (Segment tuple list)",
            "kite": "KITE (Tight-binding path)",
            "wannierberri": "WannierBerri (wberri.Path)",
            "tb2j": "TB2J (Exchange coupling path)",
            "rescu": "RESCU / Nanodcal (Matrix style)",
            "pyscf": "PySCF (Continuous interpolated)",
            "gpaw": "GPAW / ASE (BandPath object)",
            "pymatgen": "Pymatgen (HighSymmKPath payload)",
            "deepks": "DeepKS / DP-GEN (Reference path)",
        }


    def _init_unreduced_context(self) -> None:
        """
        Initializes the KPath context directly using the unreduced input structure.

        Bypasses spglib conventional cell refinement and SeeK-path standardization.
        Retains the exact input cell vectors for accurate folded Brillouin Zone geometry 
        calculations while populating only the Gamma point [0.0, 0.0, 0.0] and clearing paths.
        """
        self.primitive_structure = self._initial_structure
        self.conventional_structure = self._initial_structure
        self.extended_bravais_type = f"Unreduced_{self.dimension}D"

        # Assign origin k-point [0.0, 0.0, 0.0] and clear topological path segments
        self.points = {'GAMMA': [0.0, 0.0, 0.0]}
        self.path = []

    @classmethod
    def get_kpath(
        cls,
        structure: 'Structure',
        dimension: Optional[int] = None,
        symprec: float = 1e-5,
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Class method entry point to analyze k-paths and return the structured data payload.
        """
        resolved_dim = dimension if dimension is not None else detect_structure_dimension(structure)
        print(f"\n[DEBUG get_kpath] Raw input dimension: {dimension} | Resolved dimension: {resolved_dim}D")

        if resolved_dim == 1:
            instance = KPath_1D(structure, symprec=symprec, include_mirrored_path=include_mirrored_path)
        elif resolved_dim == 2:
            instance = KPath_2D(structure, symprec=symprec, include_mirrored_path=include_mirrored_path)
        else:
            instance = cls(
                structure, 
                dimension=resolved_dim, 
                symprec=symprec, 
                include_mirrored_path=include_mirrored_path,
                primitive_reduction=primitive_reduction
            )

        return instance.find_kpath()

    @staticmethod
    def _compute_primitive_reciprocal_box(reciprocal_matrix: np.ndarray) -> Tuple[List[List[float]], List[List[int]]]:
        """
        Computes the Primitive Brillouin Zone (Reciprocal Unit Cell Parallelepiped)
        centered at the origin Gamma point [0, 0, 0] formed by b1, b2, b3 vectors.
        """
        frac_corners = np.array([
            [-0.5, -0.5, -0.5],
            [ 0.5, -0.5, -0.5],
            [ 0.5,  0.5, -0.5],
            [-0.5,  0.5, -0.5],
            [-0.5, -0.5,  0.5],
            [ 0.5, -0.5,  0.5],
            [ 0.5,  0.5,  0.5],
            [-0.5,  0.5,  0.5]
        ], dtype=np.float64)

        verts = np.dot(frac_corners, reciprocal_matrix)

        faces = [
            [0, 1, 2, 3],  # Bottom (-z)
            [4, 5, 6, 7],  # Top (+z)
            [0, 1, 5, 4],  # Front (-y)
            [2, 3, 7, 6],  # Back (+y)
            [0, 3, 7, 4],  # Left (-x)
            [1, 2, 6, 5]   # Right (+x)
        ]
        return verts.tolist(), faces

    def get_brillouin_zone_geometry(
        self, 
        cell_type: str = "primitive", 
        bz_type: str = "first_bz"
    ) -> Dict[str, Any]:
        """
        Public API: Computes and returns 3D Brillouin Zone geometry payload.
        Supports dynamic selection across cell representations ('primitive', 'current', 'conventional')
        and BZ geometry types ('first_bz', 'primitive_bz').

        Args:
            cell_type (str): Target cell representation ('primitive', 'current', or 'conventional').
            bz_type (str): BZ geometry representation ('first_bz' or 'primitive_bz').

        Returns:
            Dict[str, Any]: Complete Brillouin Zone 3D geometry payload for rendering.
        """
        import numpy as np

        normalized_cell_type = str(cell_type).lower().strip()
        normalized_bz_type = str(bz_type).lower().strip()

        # Target structure selection based on specified cell_type
        if normalized_cell_type in ("current", "initial", "unreduced"):
            target_struct = self._initial_structure
        elif normalized_cell_type in ("conventional", "conv"):
            if self.conventional_structure is not None:
                target_struct = self.conventional_structure
            else:
                try:
                    conv_cell, _, _ = self._conventional_geometry()
                    if conv_cell is not None:
                        target_struct = self._structure_class(
                            lattice=conv_cell.lattice_vectors,
                            species=conv_cell.atomic_species,
                            coords=conv_cell.frac_coords,
                            coords_are_cartesian=False
                        )
                    else:
                        target_struct = self._initial_structure
                except Exception:
                    target_struct = self._initial_structure
        else:
            # Default fallback: primitive cell representation
            target_struct = self.primitive_structure or self._initial_structure

        # Compute reciprocal matrix for target structure: B = 2*pi * (A^-1)^T
        if target_struct and hasattr(target_struct, "lattice_vectors"):
            real_lattice = np.array(target_struct.lattice_vectors, dtype=np.float64)
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        else:
            reciprocal_matrix = np.eye(3)

        # Dispatch BZ geometry calculation based on bz_type
        if "primitive" in normalized_bz_type:
            verts, faces = self._compute_primitive_reciprocal_box(reciprocal_matrix)
        else:
            verts, faces = self._compute_wigner_seitz_cell(reciprocal_matrix)

        clean_verts = [[round(float(v), 10) for v in vertex] for vertex in verts]
        clean_faces = [[int(idx) for idx in face] for face in faces]

        # Calculate high-symmetry node Cartesian positions for target reciprocal basis
        kpoint_labels = []
        if hasattr(self, "points") and self.points:
            for label, frac_coords in self.points.items():
                frac_array = np.array(frac_coords, dtype=np.float64)
                k_cart = np.dot(frac_array, reciprocal_matrix)
                kpoint_labels.append({
                    "raw_label": label,
                    "label": self._format_klabel(label),
                    "cart_coords": [round(float(x), 10) for x in k_cart],
                    "frac_coords": [round(float(x), 10) for x in frac_array]
                })

        primitive_dict = None
        if self.primitive_structure:
            prim = self.primitive_structure
            prim_lattice = prim.lattice_vectors.tolist() if isinstance(prim.lattice_vectors, np.ndarray) else prim.lattice_vectors
            prim_species = getattr(prim, "atomic_species", getattr(prim, "species", []))
            prim_coords = getattr(prim, "frac_coords", getattr(prim, "coords", []))
            if isinstance(prim_coords, np.ndarray):
                prim_coords = prim_coords.tolist()

            primitive_dict = {
                "lattice_vectors": prim_lattice,
                "atomic_species": prim_species,
                "fractional_positions": prim_coords
            }

        return {
            "bravais_lattice": self.extended_bravais_type,
            "dimension": getattr(self, "dimension", 3),
            "cell_type": normalized_cell_type,
            "bz_type": normalized_bz_type,
            "basis": reciprocal_matrix.tolist(),
            "kpoint_labels": kpoint_labels,
            "verts": clean_verts,
            "faces": clean_faces,
            "primitive_structure": primitive_dict
        }

    @staticmethod
    def _format_klabel(label: str) -> str:
        """
        [Internal Helper] Converts raw SeeK-path high-symmetry k-point labels into 
        standardized academic Unicode typography (Greek letters + subscript numbers/letters).
        """
        if not label:
            return ""

        GREEK_MAP = {
            "ALPHA": "\u0391", "BETA": "\u0392", "GAMMA": "\u0393", "DELTA": "\u0394",
            "EPSILON": "\u0395", "ZETA": "\u0396", "ETA": "\u0397", "THETA": "\u0398",
            "IOTA": "\u0399", "KAPPA": "\u039A", "LAMBDA": "\u039B", "MU": "\u039C",
            "NU": "\u039D", "XI": "\u039E", "OMICRON": "\u039F", "PI": "\u03A0",
            "RHO": "\u03A1", "SIGMA": "\u03A3", "TAU": "\u03A4", "UPSILON": "\u03A5",
            "PHI": "\u03A6", "CHI": "\u03A7", "PSI": "\u03A8", "OMEGA": "\u03A9"
        }

        SUB_MAP = {
            '0': '\u2080', '1': '\u2081', '2': '\u2082', '3': '\u2083', '4': '\u2084',
            '5': '\u2085', '6': '\u2086', '7': '\u2087', '8': '\u2088', '9': '\u2089',
            'a': '\u2090', 'e': '\u2091', 'h': '\u2095', 'i': '\u1D62', 'j': '\u2C7C', 
            'k': '\u2096', 'l': '\u2097', 'm': '\u2098', 'n': '\u2099', 'o': '\u2092',
            'p': '\u209A', 'r': '\u1D63', 's': '\u209B', 't': '\u209C', 'u': '\u1D64',
            'v': '\u1D65', 'x': '\u2093',
            'A': '\u2090', 'E': '\u2091', 'H': '\u2095', 'I': '\u1D62', 'J': '\u2C7C',  
            'K': '\u2096', 'L': '\u2097', 'M': '\u2098', 'N': '\u2099', 'O': '\u2092',
            'P': '\u209A', 'R': '\u1D63', 'S': '\u209B', 'T': '\u209C', 'U': '\u1D64',
            'V': '\u1D65', 'X': '\u2093'
        }

        parts = label.split('_')
        base_raw = parts[0]
        base = GREEK_MAP.get(base_raw.upper(), base_raw)

        if len(parts) > 1:
            sub_raw = "_".join(parts[1:])
            sub_unicode = "".join(SUB_MAP.get(ch, ch) for ch in sub_raw)
            return f"{base}{sub_unicode}"

        return base

    def find_kpath(self, **kwargs) -> Dict[str, Any]:
        """
        Executes the full k-path analysis pipeline and constructs a comprehensive
        data payload containing summary text, reciprocal basis vectors, formatted k-point 
        labels, topological path segments, and Wigner-Seitz Brillouin Zone geometry.
        """
        import numpy as np

        if not hasattr(self, 'points') or not self.points:
            self._find_kpath()

        # Trigger terminal logging
        self.print_kpath()

        if self.primitive_structure:
            real_lattice = np.array(self.primitive_structure.lattice_vectors, dtype=np.float64)
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        else:
            real_lattice = np.array(self._initial_structure.lattice_vectors, dtype=np.float64)
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T

        kpoint_labels = []
        for label, frac_coords in self.points.items():
            frac_array = np.array(frac_coords, dtype=np.float64)
            k_cart = np.dot(frac_array, reciprocal_matrix)

            kpoint_labels.append({
                "raw_label": label,
                "label": self._format_klabel(label),
                "cart_coords": [round(float(x), 10) for x in k_cart],
                "frac_coords": [round(float(x), 10) for x in frac_array]
            })

        formatted_path_segments = [
            [self._format_klabel(seg[0]), self._format_klabel(seg[1])]
            for seg in self.path if len(seg) == 2
        ]

        verts, faces = self._compute_wigner_seitz_cell(reciprocal_matrix)
        clean_verts = [[round(float(v), 10) for v in vertex] for vertex in verts]
        clean_faces = [[int(idx) for idx in face] for face in faces]

        primitive_dict = None
        if self.primitive_structure:
            prim = self.primitive_structure
            primitive_dict = {
                "lattice_vectors": prim.lattice_vectors.tolist() if isinstance(prim.lattice_vectors, np.ndarray) else prim.lattice_vectors,
                "atomic_species": getattr(prim, "atomic_species", getattr(prim, "species", [])),
                "fractional_positions": prim.frac_coords.tolist() if isinstance(prim.frac_coords, np.ndarray) else prim.frac_coords
            }

        return {
            "summary_text": self.get_summary_text(), 
            "bravais_lattice": self.extended_bravais_type,
            "dimension": getattr(self, 'dimension', 3),
            "basis": reciprocal_matrix.tolist(),
            "kpoint_labels": kpoint_labels,
            "path_segments": self.path,
            "formatted_path_segments": formatted_path_segments,
            "verts": clean_verts,
            "faces": clean_faces,
            "primitive_structure": primitive_dict
        }

    def get_summary_text(self) -> str:
        """
        Generates the formatted ASCII summary text block of the K-Path analysis
        with strict 80-character total width, UTF-8 safe escapes, and Space Group metadata.
        """
        import numpy as np

        symprec_val = getattr(self, 'symprec', 1e-5)
        symprec_str = f"{symprec_val:.2E} \u00c5"
        dim_str = f"{getattr(self, 'dimension', 3)}D"
        bravais_str = getattr(self, 'extended_bravais_type', 'N/A')

        # 
        sg_symbol = getattr(self, 'spacegroup_symbol', None)
        sg_number = getattr(self, 'spacegroup_number', None)

        target_struct = self.primitive_structure or self._initial_structure
        if (not sg_symbol or not sg_number) and target_struct and hasattr(target_struct, 'symmetry'):
            sym = target_struct.symmetry
            sg_symbol = sg_symbol or getattr(sym, 'spacegroup_symbol', getattr(sym, 'international_short', None))
            sg_number = sg_number or getattr(sym, 'spacegroup_number', None)

        if sg_symbol and sg_number:
            sg_str = f"{sg_symbol} (#{sg_number})"
        elif sg_number:
            sg_str = f"#{sg_number}"
        elif sg_symbol:
            sg_str = str(sg_symbol)
        else:
            sg_str = "N/A"

        lines = [
            "=" * 80,
            "                 K-PATH ANALYSIS SUMMARY",
            "=" * 80,
            f"  Identified Bravais Type : {bravais_str:<22} Dimension    : {dim_str}",
            f"  Space Group             : {sg_str:<22} Symmetry Prec: {symprec_str}",
            "-" * 80
        ]

        if target_struct and hasattr(target_struct, 'lattice_vectors'):
            real_lattice = np.array(target_struct.lattice_vectors, dtype=np.float64)
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T

            lines.append("  Reciprocal Lattice Basis (b1, b2, b3) [unit: 1/Angstrom]:")
            for i, b in enumerate(reciprocal_matrix):
                lines.append(f"    b{i+1} : [ {b[0]:12.8f}, {b[1]:12.8f}, {b[2]:12.8f} ]")
        else:
            lines.append("  [ERROR] Target structure missing. Reciprocal basis unknown.")
            lines.append("=" * 80)
            return "\n".join(lines)

        lines.extend([
            "-" * 80,
            f" {'Label':<11} | {'Fractional Coordinates':^31} | {'Cartesian Coordinates':^31}",
            "-" * 80
        ])

        if hasattr(self, 'points') and self.points:
            for raw_label in sorted(self.points.keys()):
                label_display = self._format_klabel(raw_label)
                frac = np.array(self.points[raw_label], dtype=np.float64)
                cart = np.dot(frac, reciprocal_matrix)

                frac_str = f"{frac[0]:7.5f}, {frac[1]:7.5f}, {frac[2]:7.5f}"
                cart_str = f"{cart[0]:7.5f}, {cart[1]:7.5f}, {cart[2]:7.5f}"

                combined_label = f"{label_display} ({raw_label})"
                frac_box = f"[ {frac_str} ]"
                cart_box = f"[ {cart_str} ]"
                lines.append(f" {combined_label:<11} | {frac_box:^31} | {cart_box:^31}")
        else:
            lines.append("    No points defined.")

        lines.extend([
            "-" * 80,
            "  Suggested K-Path Segments:"
        ])
        if hasattr(self, 'path') and self.path:
            formatted_segments = [
                f"{self._format_klabel(p[0])}-{self._format_klabel(p[1])}"
                for p in self.path if len(p) == 2
            ]
            lines.append(f"    {' | '.join(formatted_segments)}")

        lines.append("=" * 80)
        return "\n".join(lines)





    def __call__(self, **kwargs) -> Dict[str, Any]:
        """Makes the KPath instance callable as a function with optional parameters."""
        return self.find_kpath(**kwargs)

    @staticmethod
    def _compute_wigner_seitz_cell(reciprocal_matrix: np.ndarray):
        """
        Computes the Wigner-Seitz cell (First Brillouin Zone) for a given reciprocal lattice
        using Voronoi decomposition.
        """
        from scipy.spatial import Voronoi

        # 1. Generate a 3x3x3 supercell of reciprocal lattice points around the origin
        # This guarantees we have enough neighboring points to bound the central Voronoi cell.
        i = np.arange(-1, 2)
        j = np.arange(-1, 2)
        k = np.arange(-1, 2)
        I, J, K = np.meshgrid(i, j, k)
        grid = np.column_stack((I.flatten(), J.flatten(), K.flatten()))

        # Map grid indices to Cartesian reciprocal space
        points = np.dot(grid, reciprocal_matrix)

        # 2. Perform Voronoi decomposition
        vor = Voronoi(points)

        # 3. Find the index of the origin point [0, 0, 0]
        # In our grid (-1 to 1), the origin is exactly at the center (index 13)
        origin_idx = 13 

        # 4. Extract the vertices and faces for the region associated with the origin
        region_idx = vor.point_region[origin_idx]
        region_vertices_indices = vor.regions[region_idx]

        # If -1 is in the list, it means the region goes to infinity (should not happen for a 3D lattice)
        if -1 in region_vertices_indices or len(region_vertices_indices) == 0:
            return [], []

        verts = vor.vertices[region_vertices_indices]

        # To construct faces, we look at the ridges (shared faces between Voronoi cells)
        faces = []
        for ridge_points, ridge_vertices in zip(vor.ridge_points, vor.ridge_vertices):
            # Only keep ridges that belong to our central cell (origin_idx)
            if origin_idx in ridge_points:
                # We must map the global vertex indices to the local 'verts' array
                local_face = []
                valid = True
                for v_idx in ridge_vertices:
                    if v_idx == -1:
                        valid = False
                        break
                    # Find where this global vertex is in our local subset
                    try:
                        local_idx = region_vertices_indices.index(v_idx)
                        local_face.append(local_idx)
                    except ValueError:
                        valid = False
                        break
                if valid and len(local_face) >= 3:
                    faces.append(local_face)

        return verts.tolist(), faces


    def _get_transformation_matrix(self, bravais_symbol: str):
        """
        Returns the SC2010 standard transformation matrix (P) based on the centering type 
        of the Bravais lattice.
        
        This satisfies the crystallographic equation: A_primitive = P @ A_conventional
        """
        import numpy as np

        # Extract the centering letter (e.g., 'mC' -> 'C', 'cF' -> 'F', 'tI' -> 'I')
        centering = bravais_symbol[1] if len(bravais_symbol) > 1 else 'P'

        if centering == 'C':
            # Base-centered (C-centered) 
            # This specific matrix prevents the x-axis inversion in mC systems.
            return np.array([
                [ 0.5,  0.5,  0.0],
                [-0.5,  0.5,  0.0],
                [ 0.0,  0.0,  1.0]
            ])
        elif centering == 'F':
            # Face-centered (F-centered)
            return np.array([
                [ 0.0,  0.5,  0.5],
                [ 0.5,  0.0,  0.5],
                [ 0.5,  0.5,  0.0]
            ])
        elif centering == 'I':
            # Body-centered (I-centered)
            return np.array([
                [-0.5,  0.5,  0.5],
                [ 0.5, -0.5,  0.5],
                [ 0.5,  0.5, -0.5]
            ])
        elif centering == 'A':
            # A-centered (relatively rare)
            return np.array([
                [ 1.0,  0.0,  0.0],
                [ 0.0,  0.5,  0.5],
                [ 0.0, -0.5,  0.5]
            ])
        elif centering == 'R':
            # Rhombohedral (based on a hexagonal conventional cell)
            return np.array([
                [ 2/3,  1/3,  1/3],
                [-1/3,  1/3,  1/3],
                [-1/3, -2/3,  1/3]
            ])
        else:
            # Primitive / Simple lattices (P)
            return np.identity(3)

    def _apply_time_reversal_symmetry(self):
        """
        Universally applies time-reversal symmetry to generate the mirrored 
        k-points and topological path segments. 
        Triggered only if 'include_mirrored_path' is True.
        """
        if not getattr(self, 'include_mirrored_path', False):
            return

        # 1. Generate mirrored coordinates (Prime points)
        prime_points = {}
        for label, coord in self.points.items():
            if label == 'GAMMA': 
                continue
            # Negate coordinates and filter out floating-point noise (< 1e-7)
            prime_points[f"{label}'"] = [(-x if abs(x) > 1e-7 else 0.0) for x in coord]

        # Merge prime points into the main points dictionary
        self.points.update(prime_points)

        # 2. Generate mirrored topological path segments
        mirrored_path = []
        for segment in self.path:
            # Append Prime (') to all node labels except the invariant GAMMA point
            mirrored_segment = [
                lbl if lbl == 'GAMMA' else f"{lbl}'" for lbl in segment
            ]
            mirrored_path.append(mirrored_segment)

        # Extend the global path with the mirrored segments
        self.path.extend(mirrored_path)

    def _conventional_geometry(self):
        """Return the conventional geometry, Bravais symbol and space group.

        Atomic constraints and velocities do not enter the k-point geometry;
        this temporary representation is never substituted for the input.
        """
        original = self._initial_structure
        if not all(original.pbc):
            raise ValueError("3D conventional geometry requires three periodic axes")
        # Standardization idealizes the metric. Redetecting symmetry afterwards
        # can change the centering and hence the primitive volume and mode count.
        # Use the same input dataset at symprec (angstrom) for both decisions.
        species = list(dict.fromkeys(original.elements))
        labels = {s: i + 1 for i, s in enumerate(species)}
        cell = (
            original.lattice,
            original.frac_coords,
            [labels[s] for s in original.elements],
        )
        dataset = spglib.get_symmetry_dataset(cell, symprec=self.symprec)
        if dataset is None:
            raise ValueError("[FATAL] spglib failed to evaluate the conventional cell.")
        if isinstance(dataset, dict):  # spglib < 2.5
            dataset = SimpleNamespace(**dataset)
        conventional = self._structure_class(
            lattice=dataset.std_lattice,
            species=[species[i - 1] for i in dataset.std_types],
            coords=dataset.std_positions,
            coords_are_cartesian=False,
        )
        # International group ranges. Trigonal and hexagonal share family h.
        number = int(dataset.number)
        family = "amothc"[bisect_left((2, 15, 74, 142, 194), number)]
        return conventional, family + dataset.international[0], number

    def _find_kpath(self) -> None:
        """
        Core physics engine for high-symmetry k-point path generation.
        Dynamically intercepts and routes processing based on the detected physical dimensionality.
        """
        if getattr(self, 'dimension', 3) == 2:
            self._find_2d_kpath()
            return
        elif getattr(self, 'dimension', 3) == 1:
            self._find_1d_kpath()
            return


        (
            self.conventional_structure,
            bravais_symbol,
            spacegroup_number,
        ) = self._conventional_geometry()

        self._get_primitive_from_conventional(bravais_symbol)

        a, b, c, alpha, beta, gamma = self._get_cell_params(self.conventional_structure.lattice_vectors)

        if getattr(self, 'extended_bravais_type', None) is None:
            self.extended_bravais_type = self._determine_extended_bravais_type(
                bravais_symbol, spacegroup_number, a, b, c, alpha, beta, gamma
            )

        target_method_name = f"_{self.extended_bravais_type}_get_kpath"

        if hasattr(self, target_method_name):
            calc_func = getattr(self, target_method_name)
            calc_func()  
            self._apply_time_reversal_symmetry()
        else:
            raise NotImplementedError(
                f"3D K-path solver method '{target_method_name}' is not implemented."
            )

    def _find_2d_kpath(self, tol: float = 1e-3) -> None:
        """
        2D Brillouin Zone Engine: Evaluates 2D Bravais lattice classification and executes 2D solvers.
        Automatically identifies the in-plane vectors regardless of vacuum axis orientation.
        """
        self.primitive_structure = self._initial_structure
        lattice = np.array(self.primitive_structure.lattice_vectors, dtype=np.float64)

        # Identify in-plane vectors (the two vectors with smaller lengths)
        lengths = np.linalg.norm(lattice, axis=1)
        inplane_indices = np.argsort(lengths)[:2]

        vec1 = lattice[inplane_indices[0]]
        vec2 = lattice[inplane_indices[1]]

        a = np.linalg.norm(vec1)
        b = np.linalg.norm(vec2)

        clip = lambda val: max(min(val, 1.0), -1.0)
        gamma = np.degrees(np.arccos(clip(np.dot(vec1, vec2) / (a * b))))

        if abs(a - b) < tol:
            if abs(gamma - 90.0) < tol:
                self.extended_bravais_type = 'Square_2D'
            elif abs(gamma - 120.0) < tol or abs(gamma - 60.0) < tol:
                self.extended_bravais_type = 'Hexagonal_2D'
            else:
                self.extended_bravais_type = 'Centered_Rectangular_2D'
        else:
            if abs(gamma - 90.0) < tol:
                self.extended_bravais_type = 'Rectangular_2D'
            else:
                self.extended_bravais_type = 'Oblique_2D'

        target_method_name = f"_{self.extended_bravais_type.lower()}_get_kpath"
        if hasattr(self, target_method_name):
            getattr(self, target_method_name)()
            self._apply_time_reversal_symmetry()
        else:
            raise NotImplementedError(f"2D K-path solver '{target_method_name}' is not implemented.")

    def _find_1d_kpath(self) -> None:
        """1D Brillouin Zone Engine for wires and chains."""
        self.primitive_structure = self._initial_structure
        self.extended_bravais_type = 'Chain_1D'
        flags = np.asarray(self._initial_structure.pbc, dtype=bool)
        if np.count_nonzero(flags) != 1:
            raise ValueError("A 1D path requires exactly one periodic lattice axis")
        endpoint = np.zeros(3)
        endpoint[np.flatnonzero(flags)[0]] = 0.5
        self.points = {"GAMMA": [0.0, 0.0, 0.0], "Z": endpoint.tolist()}
        self.path = [['GAMMA', 'Z']]
        self._apply_time_reversal_symmetry()

    # ==========================================================================
    # 2D BRAVAIS LATTICE SOLVERS (Inside KPath base class)
    # ==========================================================================

    def _square_2d_get_kpath(self) -> None:
        self.points = {'GAMMA': [0.0, 0.0, 0.0], 'M': [0.5, 0.5, 0.0], 'X': [0.5, 0.0, 0.0]}
        self.path = [['GAMMA', 'X'], ['X', 'M'], ['M', 'GAMMA']]

    def _rectangular_2d_get_kpath(self) -> None:
        self.points = {'GAMMA': [0.0, 0.0, 0.0], 'S': [0.5, 0.5, 0.0], 'X': [0.5, 0.0, 0.0], 'Y': [0.0, 0.5, 0.0]}
        self.path = [['GAMMA', 'X'], ['X', 'S'], ['S', 'Y'], ['Y', 'GAMMA'], ['GAMMA', 'S']]

    def _hexagonal_2d_get_kpath(self) -> None:
        a, b, _, _, _, gamma = self._get_cell_params(self.primitive_structure.lattice_vectors)
        if gamma >= 90.0:  
            self.points = {'GAMMA': [0.0, 0.0, 0.0], 'K': [1.0 / 3.0, 1.0 / 3.0, 0.0], 'M': [0.5, 0.0, 0.0]}
        else:  
            self.points = {'GAMMA': [0.0, 0.0, 0.0], 'K': [1.0 / 3.0, 2.0 / 3.0, 0.0], 'M': [0.5, 0.5, 0.0]}
        self.path = [['GAMMA', 'M'], ['M', 'K'], ['K', 'GAMMA']]

    def _oblique_2d_get_kpath(self) -> None:
        import numpy as np
        a, b, _, _, _, gamma = self._get_cell_params(self.primitive_structure.lattice_vectors)
        cos_g = np.cos(np.radians(gamma))
        sin_g = np.sin(np.radians(gamma))
        eta = (1.0 - a * cos_g / b) / (2.0 * sin_g**2)
        nu = 0.5 - eta * b * cos_g / a
        if gamma <= 90.0:
            self.points = {
                'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, 0.0, 0.0], 'H_1': [1.0 - eta, nu, 0.0],
                'C': [0.5, 0.5, 0.0], 'H': [eta, 1.0 - nu, 0.0], 'Y': [0.0, 0.5, 0.0]
            }
        else:
            self.points = {
                'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, -0.5, 0.0], 'H_1': [1.0 - eta, eta + nu - 1.0, 0.0],
                'C': [0.5, 0.0, 0.0], 'H': [eta, 1.0 - eta - nu, 0.0], 'Y': [0.0, 0.5, 0.0]
            }
        self.path = [['GAMMA', 'X'], ['X', 'H_1'], ['H_1', 'C'], ['C', 'H'], ['H', 'Y'], ['Y', 'GAMMA'], ['GAMMA', 'C']]

    def _centered_rectangular_2d_get_kpath(self) -> None:
        import numpy as np
        a, b, _, _, _, gamma = self._get_cell_params(self.primitive_structure.lattice_vectors)
        cos_g = np.cos(np.radians(gamma))
        sin_g = np.sin(np.radians(gamma))
        eta = (1.0 - a * cos_g / b) / (2.0 * sin_g**2)
        nu = 0.5 - eta * b * cos_g / a

        if gamma <= 90.0:
            self.points = {
                'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, 0.0, 0.0], 'H_1': [1.0 - eta, nu, 0.0],
                'C': [0.5, 0.5, 0.0], 'H': [eta, 1.0 - nu, 0.0]
            }
        else:
            self.points = {
                'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, -0.5, 0.0], 'H_1': [1.0 - eta, eta + nu - 1.0, 0.0],
                'C': [0.5, 0.0, 0.0], 'H': [eta, 1.0 - eta - nu, 0.0]
            }
        self.path = [['GAMMA', 'X'], ['X', 'H_1'], ['H_1', 'C'], ['C', 'H'], ['H', 'GAMMA']]

    # ==========================================================================
    # --- MULTI-FORMAT EXPORTER & FLUENT API EXTENSIONS ---
    # ==========================================================================

    _KPATH_MAP: Dict[str, str] = {
        # --- DFT & Electronic Structure Packages ---
        "vasp": "_to_vasp_kpath",
        "vasp_explicit": "_to_vasp_explicit_kpath",
        "abacus": "_to_abacus_kpath",
        "qe": "_to_qe_kpath",
        "quantum_espresso": "_to_qe_kpath",
        "cp2k": "_to_cp2k_kpath",
        "castep": "_to_castep_kpath",
        "siesta": "_to_siesta_kpath",
        "abinit": "_to_abinit_kpath",
        "fhi_aims": "_to_fhi_aims_kpath",
        "aims": "_to_fhi_aims_kpath",
        "dftb_plus": "_to_dftb_plus_kpath",
        "dftbplus": "_to_dftb_plus_kpath",
        "openmx": "_to_openmx_kpath",
        "wien2k": "_to_wien2k_kpath",
        "crystal": "_to_crystal_kpath",
        "elk": "_to_elk_kpath",
        "exciting": "_to_exciting_kpath",
        "jdftx": "_to_jdftx_kpath",
        "bigdft": "_to_bigdft_kpath",
        "octopus": "_to_octopus_kpath",
        "rmg": "_to_rmg_kpath",
        "ams_band": "_to_ams_band_kpath",

        # --- Phonon & Thermal Transport Packages ---
        "phonopy": "_to_phonopy_kpath",
        "shengbte": "_to_shengbte_kpath",
        "tdep": "_to_tdep_kpath",
        "phono3py": "_to_phono3py_kpath",

        # --- GW / BSE / Excited State Packages ---
        "berkeleygw": "_to_berkeleygw_kpath",
        "bgw": "_to_berkeleygw_kpath",
        "yambo": "_to_yambo_kpath",
        "west": "_to_west_kpath",

        # --- Wannier, Topology & Transport Packages ---
        "wannier90": "_to_wannier90_kpath",
        "wanniertools": "_to_wanniertools_kpath",
        "atk": "_to_atk_kpath",
        "quantum_atk": "_to_atk_kpath",
        "kwant": "_to_kwant_kpath",
        "kite": "_to_kite_kpath",
        "wannierberri": "_to_wannierberri_kpath",
        "tb2j": "_to_tb2j_kpath",
        "rescu": "_to_rescu_kpath",
        "nanodcal": "_to_rescu_kpath",

        # --- Python Science & AI/ML Frameworks ---
        "pyscf": "_to_pyscf_kpath",
        "gpaw": "_to_gpaw_kpath",
        "ase": "_to_gpaw_kpath",
        "pymatgen": "_to_pymatgen_kpath",
        "deepks": "_to_deepks_kpath",
        "dpgen": "_to_deepks_kpath",
    }

    @staticmethod
    def _normalize_klabel(label: str) -> str:
        """
        [Static Helper] Normalizes user or UI inputs containing Greek characters/subscripts
        (e.g., '', '') back to standardized internal ASCII keys (e.g., 'SIGMA_0', 'GAMMA').
        """
        if not label:
            return ""

        greek_rev = {
            "\u0391": "ALPHA", "\u0392": "BETA", "\u0393": "GAMMA", "\u0394": "DELTA", "\u0395": "EPSILON",
            "\u0396": "ZETA", "\u0397": "ETA", "\u0398": "THETA", "\u0399": "IOTA", "\u039A": "KAPPA",
            "\u039B": "LAMBDA", "\u039C": "MU", "\u039D": "NU", "\u039E": "XI", "\u03A0": "PI",
            "\u03A1": "RHO", "\u03A3": "SIGMA", "\u03A4": "TAU", "\u03A5": "UPSILON", "\u03A6": "PHI",
            "\u03A7": "CHI", "\u03A8": "PSI", "\u03A9": "OMEGA"
        }
        sub_rev = {
            '\u2080': '0', '\u2081': '1', '\u2082': '2', '\u2083': '3', '\u2084': '4',
            '\u2085': '5', '\u2086': '6', '\u2087': '7', '\u2088': '8', '\u2089': '9',
            '\u2093': 'x', '\u2095': 'h', '\u2090': 'a'
        }

        first_char = greek_rev.get(label[0], label[0])
        subs = [sub_rev.get(ch, ch) for ch in label[1:]]
        sub_str = "".join(subs)

        if sub_str:
            return f"{first_char}_{sub_str}" if '_' not in first_char else f"{first_char}{sub_str}"
        return first_char



    def get_segment_data(
        self,
        segments: Optional[List[Tuple[str, str]]] = None,
        kspacing: float = 0.03
    ) -> List[Dict[str, Any]]:
        """
        Public API: Evaluates high-symmetry k-point node pairs, normalizes labels,
        and calculates segment sampling counts based on reciprocal Cartesian distances
        and 2*pi normalized k-spacing resolution.

        Args:
            segments (Optional[List[Tuple[str, str]]]): Custom node pairs (e.g., [("", "X")]).
            kspacing (float): Reciprocal grid resolution in units of 2*pi Angstrom^-1 (default: 0.03).

        Returns:
            List[Dict[str, Any]]: Array of evaluated path segment metadata objects.
        """
        if segments is not None:
            raw_pairs = segments
        elif hasattr(self, 'path') and self.path:
            raw_pairs = self.path
        else:
            raw_pairs = []

        # Determine reciprocal basis matrix: B = 2*pi * (A^-1)^T
        target_struct = self.primitive_structure or self._initial_structure
        if target_struct and hasattr(target_struct, 'lattice_vectors'):
            real_lattice = np.array(target_struct.lattice_vectors, dtype=np.float64)
            rec_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        else:
            rec_matrix = np.eye(3)

        parsed_data = []
        for pair in raw_pairs:
            if len(pair) < 2:
                continue
            start_raw, end_raw = pair[0], pair[1]
            start_key = self._normalize_klabel(start_raw)
            end_key = self._normalize_klabel(end_raw)

            # Fallback lookup for direct ASCII labels
            if start_key not in self.points and start_raw in self.points:
                start_key = start_raw
            if end_key not in self.points and end_raw in self.points:
                end_key = end_raw

            if start_key not in self.points or end_key not in self.points:
                raise KeyError(
                    f"K-point node pair ({start_raw}, {end_raw}) -> resolved as ({start_key}, {end_key}) "
                    f"not found in calculated points map. Available points: {list(self.points.keys())}"
                )

            s_frac = np.array(self.points[start_key], dtype=np.float64)
            e_frac = np.array(self.points[end_key], dtype=np.float64)

            s_cart = np.dot(s_frac, rec_matrix)
            e_cart = np.dot(e_frac, rec_matrix)

            # Calculate Cartesian Euclidean distance in reciprocal space (unit: 1/Angstrom)
            dist = np.linalg.norm(e_cart - s_cart)

            # VASPKIT units alignment: kspacing is in 2*pi Angstrom^-1 (effective = kspacing * 2 * pi)
            # Formula: pts = max(5, ceil( dist / (kspacing * 2 * pi) ))
            effective_spacing = kspacing * 2.0 * np.pi
            if effective_spacing > 0:
                pts = max(5, int(np.ceil(dist / effective_spacing)))
            else:
                pts = 5

            parsed_data.append({
                "start_label": start_key,
                "end_label": end_key,
                "start_unicode": self._format_klabel(start_key),
                "end_unicode": self._format_klabel(end_key),
                "start_frac": s_frac,
                "end_frac": e_frac,
                "num_pts": pts
            })

        return parsed_data

    # Retain private alias for backwards compatibility with internal handlers
    _parse_segment_data = get_segment_data

    # --------------------------------------------------------------------------
    # Format-Specific Private Exporter Handlers (context: dict)
    # --------------------------------------------------------------------------

    def _to_vasp_kpath(self, context: dict) -> str:
        """Serializes K-Path into standard VASP Line-mode KPOINTS format."""
        segments_data = context["segments_data"]
        # VASP Line-mode uses max segment points for line 2 count
        max_pts = max(seg["num_pts"] for seg in segments_data) if segments_data else 20
        lines = [
            f"KPATH generated for VASP (k-spacing={context['kspacing']:.3f})",
            f"{max_pts}",
            "Line-mode",
            "Reciprocal"
        ]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"  {s[0]:12.8f} {s[1]:12.8f} {s[2]:12.8f}  ! {seg['start_label']}")
            lines.append(f"  {e[0]:12.8f} {e[1]:12.8f} {e[2]:12.8f}  ! {seg['end_label']}")
            lines.append("")
        return "\n".join(lines)

    def _to_vasp_explicit_kpath(self, context: dict) -> str:
        """Serializes fully unrolled explicit k-point list for VASP Hybrid Functional / GW calculations."""
        segments_data = context["segments_data"]
        total_pts = sum(seg["num_pts"] for seg in segments_data)
        lines = [
            f"Explicit KPOINTS for Hybrid Functional / GW (k-spacing={context['kspacing']:.3f})",
            f"{total_pts}",
            "Reciprocal"
        ]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            for i in range(pts):
                t = i / (pts - 1) if pts > 1 else 0.0
                k_pt = (1 - t) * s + t * e
                lbl = f" ! {seg['start_label']}" if i == 0 else (f" ! {seg['end_label']}" if i == pts - 1 else "")
                lines.append(f"  {k_pt[0]:12.8f} {k_pt[1]:12.8f} {k_pt[2]:12.8f}  1.0{lbl}")
        return "\n".join(lines)

    def _to_abacus_kpath(self, context: dict) -> str:
        """Serializes K-Path into ABACUS KPT (Line-mode) format."""
        segments_data = context["segments_data"]
        lines = ["K_POINTS", "0", "Line", f"{len(segments_data)}"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"  {s[0]:10.6f} {s[1]:10.6f} {s[2]:10.6f} "
                f"{e[0]:10.6f} {e[1]:10.6f} {e[2]:10.6f} {pts:4d}  "
                f"# {seg['start_label']} -> {seg['end_label']}"
            )
        return "\n".join(lines)

    def _to_qe_kpath(self, context: dict) -> str:
        """Serializes K-Path into Quantum ESPRESSO K_POINTS {crystal_b} cards handling segment jumps."""
        segments_data = context["segments_data"]
        if not segments_data:
            return "K_POINTS {crystal_b}\n0"

        # Build contiguous node list with jump indicators
        qe_nodes = []
        for i, seg in enumerate(segments_data):
            qe_nodes.append((seg["start_frac"], seg["num_pts"], seg["start_label"]))
            # Check if current segment end connects to next segment start
            is_last = (i == len(segments_data) - 1)
            next_starts_here = not is_last and np.allclose(seg["end_frac"], segments_data[i+1]["start_frac"], atol=1e-5)
            if is_last or not next_starts_here:
                # Terminal or jump point: assign 0 steps to indicate endpoint/break
                qe_nodes.append((seg["end_frac"], 0 if not is_last else 1, seg["end_label"]))

        lines = ["K_POINTS {crystal_b}", f"{len(qe_nodes)}"]
        for frac, pts, label in qe_nodes:
            lines.append(f"  {frac[0]:12.8f} {frac[1]:12.8f} {frac[2]:12.8f} {pts:<4d} ! {label}")
        return "\n".join(lines)

    def _to_cp2k_kpath(self, context: dict) -> str:
        """Serializes K-Path into CP2K &BAND_STRUCTURE input blocks with separate &KPOINT_SET blocks."""
        segments_data = context["segments_data"]
        lines = ["&BAND_STRUCTURE"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.extend([
                "  &KPOINT_SET",
                f"    SPECIAL_POINT {seg['start_label']:<10} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}",
                f"    SPECIAL_POINT {seg['end_label']:<10} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}",
                f"    NPOINTS {pts}",
                "  &END KPOINT_SET"
            ])
        lines.append("&END BAND_STRUCTURE")
        return "\n".join(lines)

    def _to_castep_kpath(self, context: dict) -> str:
        """Serializes K-Path into CASTEP %BLOCK KPOINT_PATH format."""
        segments_data = context["segments_data"]
        lines = ["%BLOCK KPOINT_PATH"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"  {s[0]:12.8f} {s[1]:12.8f} {s[2]:12.8f}  ! {seg['start_label']}")
            lines.append(f"  {e[0]:12.8f} {e[1]:12.8f} {e[2]:12.8f}  ! {seg['end_label']}")
        lines.append("%ENDBLOCK KPOINT_PATH")
        return "\n".join(lines)

    def _to_siesta_kpath(self, context: dict) -> str:
        """Serializes K-Path into SIESTA %block BandLines format."""
        segments_data = context["segments_data"]
        lines = ["%block BandLines"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"  1    {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  # {seg['start_label']}")
            lines.append(f"  {pts:<4d} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  # {seg['end_label']}")
        lines.append("%endblock BandLines")
        return "\n".join(lines)

    def _to_abinit_kpath(self, context: dict) -> str:
        """Serializes K-Path into ABINIT kptbounds and ndivk cards fixing off-by-one division counts."""
        segments_data = context["segments_data"]
        lines = ["# ABINIT K-Path definition", "kptbounds"]
        for seg in segments_data:
            s = seg["start_frac"]
            lines.append(f"  {s[0]:10.6f} {s[1]:10.6f} {s[2]:10.6f}  # {seg['start_label']}")
        if segments_data:
            e = segments_data[-1]["end_frac"]
            lines.append(f"  {e[0]:10.6f} {e[1]:10.6f} {e[2]:10.6f}  # {segments_data[-1]['end_label']}")

        # ABINIT ndivk represents divisions between bounds: divisions = num_pts - 1
        ndivk_str = " ".join(str(max(1, seg["num_pts"] - 1)) for seg in segments_data)
        lines.append(f"ndivk {ndivk_str}")
        return "\n".join(lines)

    def _to_fhi_aims_kpath(self, context: dict) -> str:
        """Serializes K-Path into FHI-aims control.in output k_point_path cards."""
        segments_data = context["segments_data"]
        lines = ["# FHI-aims control.in K-Path"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"output k_point_path {s[0]:.6f} {s[1]:.6f} {s[2]:.6f} "
                f"{e[0]:.6f} {e[1]:.6f} {e[2]:.6f} {pts} {seg['start_label']} {seg['end_label']}"
            )
        return "\n".join(lines)

    def _to_dftb_plus_kpath(self, context: dict) -> str:
        """Serializes K-Path into DFTB+ dftb_in.hsd Klines syntax."""
        segments_data = context["segments_data"]
        lines = ["KPointsAndWeights = Klines {"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"  {pts:<4d} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  # {seg['start_label']}")
            lines.append(f"  1    {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  # {seg['end_label']}")
        lines.append("}")
        return "\n".join(lines)

    def _to_openmx_kpath(self, context: dict) -> str:
        """Serializes K-Path into OpenMX Band.kpath block."""
        segments_data = context["segments_data"]
        lines = [f"Band.kpath  {len(segments_data)}"]
        lines.append("<Band.kpath")
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"  {pts}  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  "
                f"{e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  {seg['start_label']} {seg['end_label']}"
            )
        lines.append("Band.kpath>")
        return "\n".join(lines)

    def _to_wien2k_kpath(self, context: dict) -> str:
        """Serializes K-Path into WIEN2k case.klist_band formatted unrolled k-points."""
        segments_data = context["segments_data"]
        lines = ["WIEN2k case.klist_band generated by KPath Engine"]
        denominator = 10000
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            for i in range(pts):
                t = i / (pts - 1) if pts > 1 else 0.0
                k_pt = (1 - t) * s + t * e
                ix, iy, iz = int(round(k_pt[0] * denominator)), int(round(k_pt[1] * denominator)), int(round(k_pt[2] * denominator))
                tag = f"{seg['start_label']:<10}" if i == 0 else (f"{seg['end_label']:<10}" if i == pts - 1 else " " * 10)
                lines.append(f"{tag}{ix:10d}{iy:10d}{iz:10d}{denominator:10d}      1.0")
        lines.append("END")
        return "\n".join(lines)

    def _to_crystal_kpath(self, context: dict) -> str:
        """Serializes K-Path into CRYSTAL .d12 BAND block with shrinking factors."""
        segments_data = context["segments_data"]
        shrink = 1000
        lines = ["BAND", "K-Path Generated by KPath Engine", f"{len(segments_data)} {shrink}"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                f"  {int(round(s[0]*shrink))} {int(round(s[1]*shrink))} {int(round(s[2]*shrink))} "
                f"{int(round(e[0]*shrink))} {int(round(e[1]*shrink))} {int(round(e[2]*shrink))} # {seg['start_label']} -> {seg['end_label']}"
            )
        lines.append("END")
        return "\n".join(lines)

    def _to_elk_kpath(self, context: dict) -> str:
        """Serializes K-Path into Elk plot1d card with vertex and total point headers."""
        segments_data = context["segments_data"]
        if not segments_data:
            return "plot1d\n0 0"

        vertices = [segments_data[0]["start_frac"]]
        for seg in segments_data:
            vertices.append(seg["end_frac"])
        total_pts = sum(seg["num_pts"] for seg in segments_data)

        lines = ["plot1d", f"{len(vertices)} {total_pts}"]
        for v in vertices:
            lines.append(f"  {v[0]:12.8f} {v[1]:12.8f} {v[2]:12.8f}")
        return "\n".join(lines)

    def _to_exciting_kpath(self, context: dict) -> str:
        """Serializes K-Path into EXCITING XML <bandstructure> block."""
        segments_data = context["segments_data"]
        lines = ["<bandstructure>", "  <plot1d>"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f'    <path steps="{pts}">')
            lines.append(f'      <point coord="{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}" label="{seg["start_label"]}"/>')
            lines.append(f'      <point coord="{e[0]:.6f} {e[1]:.6f} {e[2]:.6f}" label="{seg["end_label"]}"/>')
            lines.append("    </path>")
        lines.extend(["  </plot1d>", "</bandstructure>"])
        return "\n".join(lines)

    def _to_jdftx_kpath(self, context: dict) -> str:
        """Serializes K-Path into JDFTx kpoint-path cards."""
        segments_data = context["segments_data"]
        lines = ["# JDFTx K-Path definition"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"kpoint-path {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
        return "\n".join(lines)

    def _to_bigdft_kpath(self, context: dict) -> str:
        """Serializes K-Path into BigDFT YAML Dict kpt_path structure."""
        segments_data = context["segments_data"]
        lines = ["# BigDFT YAML K-Path", "kpt_path:"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"  - [{s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}]  # {seg['start_label']}")
            lines.append(f"  - [{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}]  # {seg['end_label']}")
        return "\n".join(lines)

    def _to_octopus_kpath(self, context: dict) -> str:
        """Serializes K-Path into Octopus %KPointsPath block."""
        segments_data = context["segments_data"]
        lines = ["%KPointsPath"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"  {pts} | {s[0]:.6f} | {s[1]:.6f} | {s[2]:.6f} # {seg['start_label']}")
            lines.append(f"  {pts} | {e[0]:.6f} | {e[1]:.6f} | {e[2]:.6f} # {seg['end_label']}")
        lines.append("%")
        return "\n".join(lines)

    def _to_rmg_kpath(self, context: dict) -> str:
        """Serializes K-Path into RMG real-space kpoint_path block."""
        segments_data = context["segments_data"]
        lines = ['kpoint_path = """']
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f} {pts} {seg['start_label']} {seg['end_label']}")
        lines.append('"""')
        return "\n".join(lines)

    def _to_ams_band_kpath(self, context: dict) -> str:
        """Serializes K-Path into AMS BAND Kspace Path definition."""
        segments_data = context["segments_data"]
        lines = ["Kspace", "  Path"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"    {seg['start_label']} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}")
            lines.append(f"    {seg['end_label']} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
        lines.extend(["  End", "End"])
        return "\n".join(lines)

    def _to_phonopy_kpath(self, context: dict) -> str:
        """Serializes K-Path into Phonopy band.conf format with matching BAND_POINTS list."""
        segments_data = context["segments_data"]
        kspacing = context["kspacing"]
        q_pts, labels, points_list = [], [], []
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            q_pts.append(f"{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
            labels.append(f"{seg['start_label']} {seg['end_label']}")
            points_list.append(str(seg["num_pts"]))
        lines = [
            f"# Phonopy band.conf (k-spacing={kspacing:.3f})",
            "BAND = " + "  ".join(q_pts),
            "BAND_LABELS = " + "  ".join(labels),
            "BAND_POINTS = " + " ".join(points_list)
        ]
        return "\n".join(lines)

    def _to_shengbte_kpath(self, context: dict) -> str:
        """Serializes K-Path into ShengBTE BTE.qpoints format."""
        segments_data = context["segments_data"]
        lines = [f"{len(segments_data)}  # Number of q-path segments"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  {pts}")
        return "\n".join(lines)

    def _to_tdep_kpath(self, context: dict) -> str:
        """Serializes K-Path into TDEP infile.qpoints_path format."""
        segments_data = context["segments_data"]
        lines = [f"{len(segments_data)}  # q-path segments"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  {pts}  {seg['start_label']} {seg['end_label']}")
        return "\n".join(lines)

    def _to_phono3py_kpath(self, context: dict) -> str:
        """Serializes K-Path into Phono3py band.conf with explicit comma-separated segment pairs."""
        segments_data = context["segments_data"]
        pair_strings = []
        points_list = []
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            pair_strings.append(f"{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
            points_list.append(str(seg["num_pts"]))
        lines = [
            "# Phono3py band.conf",
            "BAND = " + " ,  ".join(pair_strings),
            "BAND_POINTS = " + " ".join(points_list)
        ]
        return "\n".join(lines)

    def _to_berkeleygw_kpath(self, context: dict) -> str:
        """Serializes K-Path into BerkeleyGW k.in format."""
        segments_data = context["segments_data"]
        lines = ["# BerkeleyGW K-Path Input", "begin kpoints"]
        for seg in segments_data:
            s = seg["start_frac"]
            lines.append(f"  {s[0]:12.8f} {s[1]:12.8f} {s[2]:12.8f}  1.0  # {seg['start_label']}")
        if segments_data:
            e = segments_data[-1]["end_frac"]
            lines.append(f"  {e[0]:12.8f} {e[1]:12.8f} {e[2]:12.8f}  1.0  # {segments_data[-1]['end_label']}")
        lines.append("end")
        return "\n".join(lines)

    def _to_yambo_kpath(self, context: dict) -> str:
        """Serializes K-Path into Yambo yambo.in QPkrange / BSEKPointPath syntax."""
        segments_data = context["segments_data"]
        lines = ["% BSKptL"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"  {s[0]:.4f} | {s[1]:.4f} | {s[2]:.4f} | # {seg['start_label']}")
            lines.append(f"  {e[0]:.4f} | {e[1]:.4f} | {e[2]:.4f} | # {seg['end_label']}")
        lines.append("%")
        return "\n".join(lines)

    def _to_west_kpath(self, context: dict) -> str:
        """Serializes K-Path into WEST GW west.in configuration format."""
        segments_data = context["segments_data"]
        lines = ["# WEST GW K-Path", "WEST_kpoints {"]
        for seg in segments_data:
            s, pts = seg["start_frac"], seg["num_pts"]
            lines.append(f"  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f} {pts} # {seg['start_label']}")
        lines.append("}")
        return "\n".join(lines)

    def _to_wannier90_kpath(self, context: dict) -> str:
        """Serializes K-Path into Wannier90 .win begin kpoint_path block."""
        segments_data = context["segments_data"]
        lines = ["begin kpoint_path"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"  {seg['start_label']} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {seg['end_label']} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
        lines.append("end kpoint_path")
        return "\n".join(lines)

    def _to_wanniertools_kpath(self, context: dict) -> str:
        """Serializes K-Path into WannierTools WT.in &KPATH_BULK block."""
        segments_data = context["segments_data"]
        lines = ["&KPATH_BULK", f"  NKPATH_BULK = {len(segments_data)}", "  KPATH_BULK"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"  '{seg['start_label']}' {s[0]:.4f} {s[1]:.4f} {s[2]:.4f}  '{seg['end_label']}' {e[0]:.4f} {e[1]:.4f} {e[2]:.4f}")
        lines.append("/")
        return "\n".join(lines)

    def _to_atk_kpath(self, context: dict) -> str:
        """Serializes K-Path into Quantum ATK NanoLab Python script syntax."""
        segments_data = context["segments_data"]
        lines = ["# Quantum ATK BandRoute script", "band_route = ["]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"    ([{s[0]:.4f}, {s[1]:.4f}, {s[2]:.4f}], [{e[0]:.4f}, {e[1]:.4f}, {e[2]:.4f}], '{seg['start_label']}', '{seg['end_label']}'),")
        lines.append("]")
        return "\n".join(lines)

    def _to_kwant_kpath(self, context: dict) -> str:
        """Serializes K-Path into Kwant continuous segment tuple list with interpolation steps."""
        segments_data = context["segments_data"]
        lines = ["import numpy as np", "", "# Kwant K-Path segment tuples: (start, end, pts, label_start, label_end)", "k_segments = ["]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"    (np.array([{s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}]), np.array([{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}]), {pts}, '{seg['start_label']}', '{seg['end_label']}'),")
        lines.append("]")
        return "\n".join(lines)

    def _to_kite_kpath(self, context: dict) -> str:
        """Serializes K-Path into KITE tight-binding path configuration."""
        segments_data = context["segments_data"]
        lines = ["# KITE Tight-Binding Path", "k_segments = ["]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"    ('{seg['start_label']}', [{s[0]:.4f}, {s[1]:.4f}, {s[2]:.4f}], '{seg['end_label']}', [{e[0]:.4f}, {e[1]:.4f}, {e[2]:.4f}], {pts}),")
        lines.append("]")
        return "\n".join(lines)

    def _to_wannierberri_kpath(self, context: dict) -> str:
        """Serializes K-Path into WannierBerri wberri.Path instance syntax."""
        segments_data = context["segments_data"]
        if not segments_data:
            return "import wannierberri as wberri\npath = wberri.Path([], [])"

        nodes = [segments_data[0]["start_frac"]]
        labels = [segments_data[0]["start_label"]]
        for seg in segments_data:
            nodes.append(seg["end_frac"])
            labels.append(seg["end_label"])

        lines = ["import wannierberri as wberri", "", "path = wberri.Path("]
        lines.append("    nodes=[")
        for n in nodes:
            lines.append(f"        [{n[0]:.6f}, {n[1]:.6f}, {n[2]:.6f}],")
        lines.append("    ],")
        lines.append(f"    labels={labels},")
        lines.append(f"    length={sum(seg['num_pts'] for seg in segments_data)}")
        lines.append(")")
        return "\n".join(lines)

    def _to_tb2j_kpath(self, context: dict) -> str:
        """Serializes K-Path into TB2J exchange coupling path script."""
        segments_data = context["segments_data"]
        lines = ["# TB2J K-Path", "kpath = ["]
        for seg in segments_data:
            s = seg["start_frac"]
            lines.append(f"    ('{seg['start_label']}', [{s[0]:.4f}, {s[1]:.4f}, {s[2]:.4f}]),")
        lines.append("]")
        return "\n".join(lines)

    def _to_rescu_kpath(self, context: dict) -> str:
        """Serializes K-Path into RESCU / Nanodcal MATLAB style k-path matrix."""
        segments_data = context["segments_data"]
        lines = ["% RESCU / Nanodcal K-Path", "kpath = ["]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"  {s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}, {pts}; % {seg['start_label']}")
        lines.append("];")
        return "\n".join(lines)

    def _to_pyscf_kpath(self, context: dict) -> str:
        """Serializes K-Path into continuous interpolated PySCF kpt array code."""
        segments_data = context["segments_data"]
        lines = [
            "import numpy as np",
            "",
            "# PySCF continuous interpolated K-Path generator",
            "def build_pyscf_kpath(cell):",
            "    kpts_list = []"
        ]
        for i, seg in enumerate(segments_data):
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"    # Segment {i+1}: {seg['start_label']} -> {seg['end_label']}")
            lines.append(f"    seg_{i} = np.linspace([{s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}], [{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}], {pts})")
            if i == 0:
                lines.append(f"    kpts_list.append(seg_{i})")
            else:
                lines.append(f"    kpts_list.append(seg_{i}[1:]) # Omit overlapping joint point")
        lines.extend([
            "    kpts_frac = np.vstack(kpts_list)",
            "    kpts_cart = cell.get_abs_kpts(kpts_frac)",
            "    return kpts_frac, kpts_cart"
        ])
        return "\n".join(lines)

    def _to_gpaw_kpath(self, context: dict) -> str:
        """Serializes K-Path into valid ASE / GPAW BandPath object script."""
        segments_data = context["segments_data"]

        # Build special points dict and path string
        sp_dict = {}
        path_str = ""
        for i, seg in enumerate(segments_data):
            s_label, e_label = seg["start_label"], seg["end_label"]
            sp_dict[s_label] = seg["start_frac"].tolist()
            sp_dict[e_label] = seg["end_frac"].tolist()
            if i == 0:
                path_str += s_label[0]
            path_str += e_label[0]

        lines = [
            "import numpy as np",
            "from ase.spectrum.band_structure import BandPath",
            "",
            "# ASE / GPAW BandPath constructor",
            f"special_points = {sp_dict}",
            "",
            "kpts_list = []"
        ]
        for i, seg in enumerate(segments_data):
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f"kpts_list.append(np.linspace([{s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}], [{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}], {pts})" + ("" if i == 0 else "[1:]") + ")")

        lines.extend([
            "kpts = np.vstack(kpts_list)",
            f"bandpath = BandPath(path='{path_str}', kpts=kpts, special_points=special_points)"
        ])
        return "\n".join(lines)

    def _to_pymatgen_kpath(self, context: dict) -> str:
        """Serializes K-Path into complete pymatgen HighSymmKPath dict payload with all special points."""
        segments_data = context["segments_data"]
        kpoints_dict = {}
        path_list = []
        for seg in segments_data:
            kpoints_dict[seg["start_label"]] = seg["start_frac"].tolist()
            kpoints_dict[seg["end_label"]] = seg["end_frac"].tolist()
            path_list.append([seg["start_label"], seg["end_label"]])

        lines = [
            "# Pymatgen HighSymmKPath complete payload",
            "kpath_dict = {",
            f"    'kpoints': {kpoints_dict},",
            f"    'path': {path_list}",
            "}"
        ]
        return "\n".join(lines)

    def _to_deepks_kpath(self, context: dict) -> str:
        """Serializes K-Path into DeepKS / DP-GEN sys_kpoints reference configuration."""
        segments_data = context["segments_data"]
        lines = ["# DeepKS / DP-GEN band reference path configuration"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"{seg['start_label']:<8} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  "
                f"{seg['end_label']:<8} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  {pts}"
            )
        return "\n".join(lines)

    # --------------------------------------------------------------------------
    # Public Serialization Dispatcher & Package Exporters
    # --------------------------------------------------------------------------

    def export_kpath(
        self,
        format: str = "vasp",
        kspacing: float = 0.03,
        segments: Optional[List[Tuple[str, str]]] = None
    ) -> str:
        """
        Evaluates and serializes K-Path text via dynamic method reflection dispatch.
        """
        fmt_key = format.lower().strip()
        method_name = self._KPATH_MAP.get(fmt_key) or f"_to_{fmt_key}_kpath"

        if not hasattr(self, method_name):
            raise ValueError(f"Unsupported K-Path format '{format}'. Method '{method_name}' not implemented.")

        context = {
            "segments_data": self._parse_segment_data(segments, kspacing),
            "kspacing": kspacing,
            "bravais_type": getattr(self, 'extended_bravais_type', 'N/A'),
            "dimension": getattr(self, 'dimension', 3),
            "format": fmt_key
        }

        handler = getattr(self, method_name)
        return handler(context)

    def export_bundle(
        self,
        format: str = "vasp",
        kspacing: float = 0.03,
        segments: Optional[List[Tuple[str, str]]] = None
    ) -> Tuple[str, bytes]:
        """
        Generates both K-Path text and Primitive Structure using StructureWriter,
        packaging them into an in-memory ZIP archive stream.
        """
        kpath_text = self.export_kpath(format=format, kspacing=kspacing, segments=segments)

        import io
        import zipfile

        from canvas.geometry.io.structure_writer import StructureWriter

        # A path-only dialect still needs a readable primitive structure.
        # Let serialization failures propagate before creating the archive.
        aliases = {
            "vasp_explicit": "vasp",
            "quantum_espresso": "qe",
            "fhi_aims": "fhi-aims",
            "aims": "fhi-aims",
            "dftb_plus": "dftbplus",
            "phonopy": "vasp",
            "phono3py": "vasp",
            "tdep": "vasp",
            "shengbte": "vasp",
        }
        fmt = format.lower().strip()
        structure_format = aliases.get(fmt, fmt)
        if structure_format not in StructureWriter.get_supported_formats():
            structure_format = "json"
        writer = StructureWriter(self.primitive_structure or self._initial_structure)
        struct_filename = StructureWriter.get_default_filename(structure_format)
        struct_stream = io.StringIO()
        writer.write(struct_stream, format=structure_format)
        struct_text = struct_stream.getvalue()

        default_kpath_names = {
            "vasp": "KPOINTS",
            "abacus": "KPT",
            "qe": "kpath.in",
            "quantum_espresso": "kpath.in",
            "phonopy": "band.conf",
            "vaspkit": "KPATH.in"
        }
        kpath_filename = default_kpath_names.get(format.lower(), f"kpath.{format}")

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(kpath_filename, kpath_text)
            zf.writestr(f"PRIMITIVE_{struct_filename}", struct_text)

        zip_name = f"kpath_{format.lower()}_bundle.zip"
        return zip_name, zip_buffer.getvalue()

    def to_file(
        self,
        format: str = "vasp",
        kspacing: float = 0.03,
        segments: Optional[List[Tuple[str, str]]] = None,
        bundle: bool = False,
        filename: Optional[str] = None
    ) -> str:
        """
        High-level Fluent API method to export K-Path or full calculation package directly to disk.
        """
        if bundle:
            zip_name, zip_bytes = self.export_bundle(format=format, kspacing=kspacing, segments=segments)
            output_path = filename or zip_name
            with open(output_path, "wb") as f:
                f.write(zip_bytes)
            print(f"[INFO] Packaged bundle successfully saved to '{output_path}'")
            return output_path
        else:
            kpath_text = self.export_kpath(format=format, kspacing=kspacing, segments=segments)
            default_names = {"vasp": "KPOINTS", "abacus": "KPT", "qe": "kpath.in"}
            output_path = filename or default_names.get(format.lower(), f"kpath.{format}")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(kpath_text)
            print(f"[INFO] K-Path successfully saved to '{output_path}'")
            return output_path

    # ==========================================================================
    # --- DYNAMIC MATHEMATICAL ENGINES (Low-Symmetry Systems) ---
    # Strictly translated from Fortran subroutines.
    # All lattice parameters (a, b, c, alpha, beta, gamma) are derived from 
    # the standardized CONVENTIONAL cell to match the exact mathematical 
    # context of the original SeeK-path and VASPKIT logic.
    # ==========================================================================

    def _get_cell_params(self, lattice):
        """Extracts lengths and angles (in degrees) from a row-major 3x3 matrix."""
        import numpy as np
        a_vec, b_vec, c_vec = lattice[0], lattice[1], lattice[2]
        a = np.linalg.norm(a_vec)
        b = np.linalg.norm(b_vec)
        c = np.linalg.norm(c_vec)
        # Prevent numerical errors in arccos
        clip = lambda val: max(min(val, 1.0), -1.0)
        alpha = np.degrees(np.arccos(clip(np.dot(b_vec, c_vec) / (b * c))))
        beta  = np.degrees(np.arccos(clip(np.dot(a_vec, c_vec) / (a * c))))
        gamma = np.degrees(np.arccos(clip(np.dot(a_vec, b_vec) / (a * b))))
        return a, b, c, alpha, beta, gamma

    # --------------------------------------------------------------------------
    # 1. Triclinic (aP)
    # Note: Dynamic lattice reduction is handled upstream. Coordinates are fixed.
    # --------------------------------------------------------------------------
    def _aP_get_kpath(self):
        """
        K-path solver for Triclinic (aP) lattices following SC2010/Seekpath standards.
        Since Triclinic lattices possess no centering (P), the conventional cell 
        is identical to the primitive cell. The high-symmetry points correspond 
        to the 8 Time-Reversal Invariant Momenta (TRIM) at the zone boundaries.
        """
        # Define high-symmetry points (Fractional coordinates in reciprocal space)
        self.points = {
            "GAMMA": [ 0.0,  0.0,  0.0],
            "X":       [ 0.5,  0.0,  0.0],
            "Y":       [ 0.0,  0.5,  0.0],
            "Z":       [ 0.0,  0.0,  0.5],
            "L":       [ 0.5,  0.5,  0.0],
            "M":       [ 0.0,  0.5,  0.5],
            "N":       [ 0.5,  0.0,  0.5],
            "R":       [ 0.5,  0.5,  0.5]
        }

        # Define the standard topological path segments for Triclinic systems
        self.path = [
            ["X", "GAMMA"], 
            ["GAMMA", "Y"], 
            ["L", "GAMMA"], 
            ["GAMMA", "Z"], 
            ["N", "GAMMA"], 
            ["GAMMA", "M"], 
            ["R", "GAMMA"]
        ]

    def _aP2_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Z': [0.0, 0.0, 0.5], 'Y': [0.0, 0.5, 0.0],
            'X': [0.5, 0.0, 0.0], 'V': [0.5, 0.5, 0.0], 'U': [0.5, 0.0, 0.5],
            'T': [0.0, 0.5, 0.5], 'R': [0.5, 0.5, 0.5]
        }
        self.path = [['GAMMA', 'X'], ['Y', 'GAMMA'], ['GAMMA', 'Z'], ['R', 'GAMMA'], 
                     ['GAMMA', 'T'], ['U', 'GAMMA'], ['GAMMA', 'V']]

    def _aP3_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Z': [0.0, 0.0, 0.5], 'Y': [0.0, 0.5, 0.0],
            'Y_2': [0.0, -0.5, 0.0], 'X': [0.5, 0.0, 0.0], 'V_2': [0.5, -0.5, 0.0],
            'U_2': [-0.5, 0.0, 0.5], 'T_2': [0.0, -0.5, 0.5], 'R_2': [-0.5, -0.5, 0.5]
        }
        self.path = [['GAMMA', 'X'], ['Y', 'GAMMA'], ['GAMMA', 'Z'], ['R_2', 'GAMMA'], 
                     ['GAMMA', 'T_2'], ['U_2', 'GAMMA'], ['GAMMA', 'V_2']]

    # --------------------------------------------------------------------------
    # 2. Monoclinic (mP, mC)
    # --------------------------------------------------------------------------
    def _mP1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))

        Y = (1.0 + a/c * cos_b) / (2.0 * sin_b**2)
        N = 0.5 + Y * c * cos_b / a

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Z': [0.0, 0.5, 0.0], 'B': [0.0, 0.0, 0.5],
            'B_2': [0.0, 0.0, -0.5], 'Y': [0.5, 0.0, 0.0], 'Y_2': [-0.5, 0.0, 0.0],
            'C': [0.5, 0.5, 0.0], 'C_2': [-0.5, 0.5, 0.0], 'D': [0.0, 0.5, 0.5],
            'D_2': [0.0, 0.5, -0.5], 'A': [-0.5, 0.0, 0.5], 'E': [-0.5, 0.5, 0.5],
            'H': [-Y, 0.0, 1.0 - N], 'H_2': [-1.0 + Y, 0.0, N], 'H_4': [-Y, 0.0, -N],
            'M': [-Y, 0.5, 1.0 - N], 'M_2': [-1.0 + Y, 0.5, N], 'M_4': [-Y, 0.5, -N]
        }
        self.path = [['GAMMA', 'Z'], ['Z', 'D'], ['D', 'B'], ['B', 'GAMMA'], ['GAMMA', 'A'],
                     ['A', 'E'], ['E', 'Z'], ['Z', 'C_2'], ['C_2', 'Y_2'], ['Y_2', 'GAMMA']]

    def _mC1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))

        Z = (2.0 + a/c * cos_b) / (4.0 * sin_b**2)
        H = 0.5 - 2.0 * Z * c * cos_b / a
        S = 0.75 - b**2 / (4.0 * a**2 * sin_b**2)
        P = S - (0.75 - S) * a * cos_b / c

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y_2': [-0.5, 0.5, 0.0], 'Y_4': [0.5, -0.5, 0.0],
            'A': [0.0, 0.0, 0.5], 'M_2': [-0.5, 0.5, 0.5], 'V': [0.5, 0.0, 0.0],
            'V_2': [0.0, 0.5, 0.0], 'L_2': [0.0, 0.5, 0.5],
            'C': [1.0 - S, 1.0 - S, 0.0], 'C_2': [-1.0 + S, S, 0.0], 'C_4': [S, -1.0 + S, 0.0],
            'D': [-1.0 + P, P, 0.5], 'D_2': [1.0 - P, 1.0 - P, 0.5],
            'E': [-1.0 + Z, 1.0 - Z, 1.0 - H], 'E_2': [-Z, Z, H], 'E_4': [Z, -Z, 1.0 - H]
        }
        self.path = [['GAMMA', 'C'], ['C_2', 'Y_2'], ['Y_2', 'GAMMA'], ['GAMMA', 'M_2'], 
                     ['M_2', 'D'], ['D_2', 'A'], ['A', 'GAMMA'], ['L_2', 'GAMMA'], ['GAMMA', 'V_2']]

    def _mC2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))

        # []:  Setyawan-Curtarolo (SC2010) 
        #  ATOMKIT/VASPKIT  Fortran 
        Z = (a**2 / b**2 + (1.0 + a/c * cos_b) / sin_b**2) / 4.0
        M = (1.0 + a**2 / b**2) / 4.0
        D = -a * c * cos_b / (2.0 * b**2)
        X = 0.5 - 2.0 * Z * c * cos_b / a
        P = 1.0 + Z - 2.0 * M
        S = X - 2.0 * D

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y': [0.5, 0.5, 0.0], 'A': [0.0, 0.0, 0.5],
            'M': [0.5, 0.5, 0.5], 'V_2': [0.0, 0.5, 0.0], 'L_2': [0.0, 0.5, 0.5],
            'F': [-1.0 + P, 1.0 - P, 1.0 - S], 'F_2': [1.0 - P, P, S], 'F_4': [P, 1.0 - P, 1.0 - S],
            'H': [-Z, Z, X], 'H_2': [Z, 1.0 - Z, 1.0 - X], 'H_4': [Z, -Z, 1.0 - X],
            'G': [-M, M, D], 'G_2': [M, 1.0 - M, -D], 'G_4': [M, -M, -D], 'G_6': [1.0 - M, M, D]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'M'], ['M', 'A'], ['A', 'GAMMA'], 
                     ['L_2', 'GAMMA'], ['GAMMA', 'V_2']]

    def _mC3_get_kpath(self):
        """
        K-path solver for Base-Centered Monoclinic (mC3) lattices.
        Provides only the fundamental path. Time-reversal symmetry mapping is 
        delegated to the global interceptor.
        """
        import numpy as np


        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))
        print(f"\n[DEBUG] Python feeding formula: a={a:.6f}, b={b:.6f}, c={c:.6f}, beta={beta:.6f}")
        # Rigorous math based on Setyawan-Curtarolo standard (SC2010)
        Z = (a**2 / b**2 + (1.0 + a/c * cos_b) / sin_b**2) / 4.0

        R = 1.0 - Z * b**2 / a**2
        E = 0.5 - 2.0 * Z * c * cos_b / a
        F = E / 2.0 + a**2 / (4.0 * b**2) + a * c * cos_b / (2.0 * b**2)
        U = 2.0 * F - Z
        W = c / (2.0 * a * cos_b) * (1.0 - 4.0 * U + a**2 * sin_b**2 / b**2)
        D = -0.25 + W / 2.0 - Z * c * cos_b / a
        print(-Z, Z, E)
        # 1. Define standard base points
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y': [0.5, 0.5, 0.0], 'A': [0.0, 0.0, 0.5],
            'M_2': [-0.5, 0.5, 0.5], 'V': [0.5, 0.0, 0.0], 'V_2': [0.0, 0.5, 0.0],
            'L_2': [0.0, 0.5, 0.5], 'I': [-1.0 + R, R, 0.5], 'I_2': [1.0 - R, 1.0 - R, 0.5],
            'K': [-U, U, W], 'K_2': [-1.0 + U, 1.0 - U, 1.0 - W], 'K_4': [1.0 - U, U, W],
            'H': [-Z, Z, E], 'H_2': [Z, 1.0 - Z, 1.0 - E], 'H_4': [Z, -Z, 1.0 - E],
            'N': [-F, F, D], 'N_2': [F, 1.0 - F, -D], 'N_4': [F, -F, -D], 'N_6': [1.0 - F, F, D]
        }

        # 2. Define the standard topological path segments
        self.path = [
            ['GAMMA', 'A'], ['A', 'I_2'], ['I', 'M_2'], ['M_2', 'GAMMA'], 
            ['GAMMA', 'Y'], ['L_2', 'GAMMA'], ['GAMMA', 'V_2']
        ]
    # --------------------------------------------------------------------------
    # 3. Orthorhombic Face-Centered (oF)
    # --------------------------------------------------------------------------
    def _oF1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        J = (1.0 + a**2 / b**2 - a**2 / c**2) / 4.0
        H = (1.0 + a**2 / b**2 + a**2 / c**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'T': [1.0, 0.5, 0.5], 'Z': [0.5, 0.5, 0.0],
            'Y': [0.5, 0.0, 0.5], 'SIGMA_0': [0.0, H, H], 'U_0': [1.0, 1.0 - H, 1.0 - H],
            'A_0': [0.5, 0.5 + J, J], 'C_0': [0.5, 0.5 - J, 1.0 - J], 'L': [0.5, 0.5, 0.5]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'T'], ['T', 'Z'], ['Z', 'GAMMA'], ['GAMMA', 'SIGMA_0'], 
                     ['U_0', 'T'], ['Y', 'C_0'], ['A_0', 'Z'], ['GAMMA', 'L']]

    def _oF2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        J = (1.0 + c**2 / a**2 - c**2 / b**2) / 4.0
        K = (1.0 + c**2 / a**2 + c**2 / b**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'T': [0.0, 0.5, 0.5], 'Z': [0.5, 0.5, 1.0],
            'Y': [0.5, 0.0, 0.5], 'LAMBDA_0': [K, K, 0.0], 'Q_0': [1.0 - K, 1.0 - K, 1.0],
            'G_0': [0.5 - J, 1.0 - J, 0.5], 'H_0': [0.5 + J, J, 0.5], 'L': [0.5, 0.5, 0.5]
        }
        self.path = [['GAMMA', 'T'], ['T', 'Z'], ['Z', 'Y'], ['Y', 'GAMMA'], ['GAMMA', 'LAMBDA_0'], 
                     ['Q_0', 'Z'], ['T', 'G_0'], ['H_0', 'Y'], ['GAMMA', 'L']]

    def _oF3_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        H = (1.0 + a**2 / b**2 - a**2 / c**2) / 4.0
        K = (1.0 + b**2 / a**2 - b**2 / c**2) / 4.0
        P = (1.0 + c**2 / b**2 - c**2 / a**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'T': [0.0, 0.5, 0.5], 'Z': [0.5, 0.5, 0.0],
            'Y': [0.5, 0.0, 0.5], 'A_0': [0.5, 0.5 + H, H], 'C_0': [0.5, 0.5 - H, 1.0 - H],
            'B_0': [0.5 + K, 0.5, K], 'D_0': [0.5 - K, 0.5, 1.0 - K],
            'G_0': [P, 0.5 + P, 0.5], 'H_0': [1.0 - P, 0.5 - P, 0.5], 'L': [0.5, 0.5, 0.5]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'C_0'], ['A_0', 'Z'], ['Z', 'B_0'], ['D_0', 'T'], 
                     ['T', 'G_0'], ['H_0', 'Y'], ['T', 'GAMMA'], ['GAMMA', 'Z'], ['GAMMA', 'L']]

    # --------------------------------------------------------------------------
    # 4. Orthorhombic Body-Centered (oI)
    # --------------------------------------------------------------------------
    def _oI1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        Z = (1.0 + a**2 / c**2) / 4.0
        H = (1.0 + b**2 / c**2) / 4.0
        D = (b**2 - a**2) / (4.0 * c**2)
        N = (a**2 + b**2) / (4.0 * c**2)

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, 0.5, -0.5], 'S': [0.5, 0.0, 0.0],
            'R': [0.0, 0.5, 0.0], 'T': [0.0, 0.0, 0.5], 'W': [0.25, 0.25, 0.25],
            'SIGMA_0': [-Z, Z, Z], 'F_2': [Z, 1.0 - Z, -Z], 'Y_0': [H, -H, H],
            'U_0': [1.0 - H, H, -H], 'L_0': [-N, N, 0.5 - D], 'M_0': [N, -N, 0.5 + D],
            'J_0': [0.5 - D, 0.5 + D, -N]
        }
        self.path = [['GAMMA', 'X'], ['X', 'F_2'], ['SIGMA_0', 'GAMMA'], ['GAMMA', 'Y_0'], 
                     ['U_0', 'X'], ['GAMMA', 'R'], ['R', 'W'], ['W', 'S'], ['S', 'GAMMA'], 
                     ['GAMMA', 'T'], ['T', 'W']]

    def _oI2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        Z = (1.0 + b**2 / a**2) / 4.0
        H = (1.0 + c**2 / a**2) / 4.0
        D = (c**2 - b**2) / (4.0 * a**2)
        N = (b**2 + c**2) / (4.0 * a**2)

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'X': [-0.5, 0.5, 0.5], 'S': [0.5, 0.0, 0.0],
            'R': [0.0, 0.5, 0.0], 'T': [0.0, 0.0, 0.5], 'W': [0.25, 0.25, 0.25],
            'Y_0': [Z, -Z, Z], 'U_2': [-Z, Z, 1.0 - Z], 'LAMBDA_0': [H, H, -H],
            'G_2': [-H, 1.0 - H, H], 'K': [0.5 - D, -N, N], 'K_2': [0.5 + D, N, -N],
            'K_4': [-N, 0.5 - D, 0.5 + D]
        }
        self.path = [['GAMMA', 'X'], ['X', 'U_2'], ['Y_0', 'GAMMA'], ['GAMMA', 'LAMBDA_0'], 
                     ['G_2', 'X'], ['GAMMA', 'R'], ['R', 'W'], ['W', 'S'], ['S', 'GAMMA'], 
                     ['GAMMA', 'T'], ['T', 'W']]

    def _oI3_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        Z = (1.0 + c**2 / b**2) / 4.0
        Y = (1.0 + a**2 / b**2) / 4.0
        D = (a**2 - c**2) / (4.0 * b**2)
        M = (c**2 + a**2) / (4.0 * b**2)

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, -0.5, 0.5], 'S': [0.5, 0.0, 0.0],
            'R': [0.0, 0.5, 0.0], 'T': [0.0, 0.0, 0.5], 'W': [0.25, 0.25, 0.25],
            'SIGMA_0': [-Y, Y, Y], 'F_0': [Y, -Y, 1.0 - Y], 'LAMBDA_0': [Z, Z, -Z],
            'G_0': [1.0 - Z, -Z, Z], 'V_0': [M, 0.5 - D, -M], 'H_0': [-M, 0.5 + D, M],
            'H_2': [0.5 + D, -M, 0.5 - D]
        }
        self.path = [['GAMMA', 'X'], ['X', 'F_0'], ['SIGMA_0', 'GAMMA'], ['GAMMA', 'LAMBDA_0'], 
                     ['G_0', 'X'], ['GAMMA', 'R'], ['R', 'W'], ['W', 'S'], ['S', 'GAMMA'], 
                     ['GAMMA', 'T'], ['T', 'W']]

    # --------------------------------------------------------------------------
    # 5. Orthorhombic Base-Centered (oA, oC)
    # --------------------------------------------------------------------------
    def _oA1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        _, b, c, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + b**2 / c**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y': [-0.5, 0.5, 0.0], 'T': [-0.5, 0.5, 0.5],
            'Z': [0.0, 0.0, 0.5], 'S': [0.0, 0.5, 0.0], 'R': [0.0, 0.5, 0.5],
            'SIGMA_0': [X, X, 0.0], 'C_0': [-X, 1.0 - X, 0.0],
            'A_0': [X, X, 0.5], 'E_0': [-X, 1.0 - X, 0.5]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'C_0'], ['SIGMA_0', 'GAMMA'], ['GAMMA', 'Z'], 
                     ['Z', 'A_0'], ['E_0', 'T'], ['T', 'Y'], ['GAMMA', 'S'], ['S', 'R'], 
                     ['R', 'Z'], ['Z', 'T']]

    def _oA2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        _, b, c, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + c**2 / b**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y': [0.5, 0.5, 0.0], 'T': [0.5, 0.5, 0.5],
            'T_2': [0.5, 0.5, -0.5], 'Z': [0.0, 0.0, 0.5], 'Z_2': [0.0, 0.0, -0.5],
            'S': [0.0, 0.5, 0.0], 'R': [0.0, 0.5, 0.5], 'R_2': [0.0, 0.5, -0.5],
            'DELTA_0': [-X, X, 0.0], 'F_0': [X, 1.0 - X, 0.0], 'B_0': [-X, X, 0.5],
            'B_2': [-X, X, -0.5], 'G_0': [X, 1.0 - X, 0.5], 'G_2': [X, 1.0 - X, -0.5]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'F_0'], ['DELTA_0', 'GAMMA'], ['GAMMA', 'Z'], 
                     ['Z', 'B_0'], ['G_0', 'T'], ['T', 'Y'], ['GAMMA', 'S'], ['S', 'R'], 
                     ['R', 'Z'], ['Z', 'T']]

    def _oC1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, _, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + a**2 / b**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y': [-0.5, 0.5, 0.0], 'T': [-0.5, 0.5, 0.5],
            'Z': [0.0, 0.0, 0.5], 'S': [0.0, 0.5, 0.0], 'R': [0.0, 0.5, 0.5],
            'SIGMA_0': [X, X, 0.0], 'C_0': [-X, 1.0 - X, 0.0],
            'A_0': [X, X, 0.5], 'E_0': [-X, 1.0 - X, 0.5]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'C_0'], ['SIGMA_0', 'GAMMA'], ['GAMMA', 'Z'], 
                     ['Z', 'A_0'], ['E_0', 'T'], ['T', 'Y'], ['GAMMA', 'S'], ['S', 'R'], 
                     ['R', 'Z'], ['Z', 'T']]

    def _oC2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, _, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + b**2 / a**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Y': [0.5, 0.5, 0.0], 'T': [0.5, 0.5, 0.5],
            'T_2': [0.5, 0.5, -0.5], 'Z': [0.0, 0.0, 0.5], 'Z_2': [0.0, 0.0, -0.5],
            'S': [0.0, 0.5, 0.0], 'R': [0.0, 0.5, 0.5], 'R_2': [0.0, 0.5, -0.5],
            'DELTA_0': [-X, X, 0.0], 'F_0': [X, 1.0 - X, 0.0], 'B_0': [-X, X, 0.5],
            'B_2': [-X, X, -0.5], 'G_0': [X, 1.0 - X, 0.5], 'G_2': [X, 1.0 - X, -0.5]
        }
        self.path = [['GAMMA', 'Y'], ['Y', 'F_0'], ['DELTA_0', 'GAMMA'], ['GAMMA', 'Z'], 
                     ['Z', 'B_0'], ['G_0', 'T'], ['T', 'Y'], ['GAMMA', 'S'], ['S', 'R'], 
                     ['R', 'Z'], ['Z', 'T']]

    # --------------------------------------------------------------------------
    # 6. Tetragonal Body-Centered (tI)
    # --------------------------------------------------------------------------
    def _tI1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)
        H = (1.0 + c**2 / a**2) / 4.0

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'M': [-0.5, 0.5, 0.5], 'X': [0.0, 0.0, 0.5],
            'P': [0.25, 0.25, 0.25], 'Z': [H, H, -H], 'Z_0': [-H, 1.0 - H, H],
            'N': [0.0, 0.5, 0.0]
        }
        self.path = [['GAMMA', 'X'], ['X', 'M'], ['M', 'GAMMA'], ['GAMMA', 'Z'], 
                     ['Z_0', 'M'], ['X', 'P'], ['P', 'N'], ['N', 'GAMMA']]

    def _tI2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)
        H = (1.0 + a**2 / c**2) / 4.0
        Z = a**2 / (2.0 * c**2)

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'M': [0.5, 0.5, -0.5], 'X': [0.0, 0.0, 0.5],
            'P': [0.25, 0.25, 0.25], 'N': [0.0, 0.5, 0.0], 'S_0': [-H, H, H],
            'S': [H, 1.0 - H, -H], 'R': [-Z, Z, 0.5], 'G': [0.5, 0.5, -Z]
        }
        self.path = [['GAMMA', 'X'], ['X', 'P'], ['P', 'N'], ['N', 'GAMMA'], 
                     ['GAMMA', 'M'], ['M', 'S'], ['S_0', 'GAMMA'], ['X', 'R'], ['G', 'M']]

    # --------------------------------------------------------------------------
    # 7. Rhombohedral (hR)
    # --------------------------------------------------------------------------
    def _hR1_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)

        D = a**2 / (4.0 * c**2)
        Y = 5.0 / 6.0 - 2.0 * D
        N = 1.0 / 3.0 + D

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'T': [0.5, 0.5, 0.5], 'L': [0.5, 0.0, 0.0],
            'L_2': [0.0, -0.5, 0.0], 'L_4': [0.0, 0.0, -0.5], 'F': [0.5, 0.0, 0.5],
            'F_2': [0.5, 0.5, 0.0], 'S_0': [N, -N, 0.0], 'S_2': [1.0 - N, 0.0, N],
            'S_4': [N, 0.0, -N], 'S_6': [1.0 - N, N, 0.0], 'H_0': [0.5, -1.0 + Y, 1.0 - Y],
            'H_2': [Y, 1.0 - Y, 0.5], 'H_4': [Y, 0.5, 1.0 - Y], 'H_6': [0.5, 1.0 - Y, -1.0 + Y],
            'M_0': [N, -1.0 + Y, N], 'M_2': [1.0 - N, 1.0 - Y, 1.0 - N], 'M_4': [Y, N, N],
            'M_6': [1.0 - N, 1.0 - N, 1.0 - Y], 'M_8': [N, N, -1.0 + Y]
        }
        self.path = [['GAMMA', 'T'], ['T', 'H_2'], ['H_0', 'L'], ['L', 'GAMMA'], 
                     ['GAMMA', 'S_0'], ['S_2', 'F'], ['F', 'GAMMA']]

    def _hR2_get_kpath(self):
        import numpy as np
        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)

        Z = 1.0 / 6.0 - c**2 / (9.0 * a**2)
        H = 0.5 - 2.0 * Z
        N = 0.5 + Z

        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'T': [0.5, -0.5, 0.5], 'P_0': [H, -1.0 + H, H],
            'P_2': [H, H, H], 'R_0': [1.0 - H, -H, -H], 'M': [1.0 - N, -N, 1.0 - N],
            'M_2': [N, -1.0 + N, -1.0 + N], 'L': [0.5, 0.0, 0.0], 'F': [0.5, -0.5, 0.0]
        }
        self.path = [['GAMMA', 'L'], ['L', 'T'], ['T', 'P_0'], ['P_2', 'GAMMA'], ['GAMMA', 'F']]

    # --------------------------------------------------------------------------
    # 8. Cubic System (cP, cF, cI) - Rigid Lattices
    # --------------------------------------------------------------------------
    def _cP1_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'R': [0.5, 0.5, 0.5], 'M': [0.5, 0.5, 0.0],
            'X': [0.0, 0.5, 0.0], 'X_1': [0.5, 0.0, 0.0]
        }
        self.path = [['GAMMA', 'X'], ['X', 'M'], ['M', 'GAMMA'], ['GAMMA', 'R'], 
                     ['R', 'X'], ['R', 'M'], ['M', 'X_1']]

    def _cP2_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'R': [0.5, 0.5, 0.5], 'M': [0.5, 0.5, 0.0],
            'X': [0.0, 0.5, 0.0], 'X_1': [0.5, 0.0, 0.0]
        }
        self.path = [['GAMMA', 'X'], ['X', 'M'], ['M', 'GAMMA'], ['GAMMA', 'R'], 
                     ['R', 'X'], ['R', 'M']]

    def _cF1_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, 0.0, 0.5], 'L': [0.5, 0.5, 0.5],
            'W': [0.5, 0.25, 0.75], 'W_2': [0.75, 0.25, 0.5], 
            'K': [0.375, 0.375, 0.75], 'U': [0.625, 0.25, 0.625]
        }
        self.path = [['GAMMA', 'X'], ['X', 'U'], ['K', 'GAMMA'], ['GAMMA', 'L'], 
                     ['L', 'W'], ['W', 'X'], ['X', 'W_2']]

    def _cF2_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, 0.0, 0.5], 'L': [0.5, 0.5, 0.5],
            'W': [0.5, 0.25, 0.75], 'W_2': [0.75, 0.25, 0.5], 
            'K': [0.375, 0.375, 0.75], 'U': [0.625, 0.25, 0.625]
        }
        self.path = [['GAMMA', 'X'], ['X', 'U'], ['K', 'GAMMA'], ['GAMMA', 'L'], 
                     ['L', 'W'], ['W', 'X']]

    def _cI1_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'H': [0.5, -0.5, 0.5], 'P': [0.25, 0.25, 0.25], 
            'N': [0.0, 0.0, 0.5]
        }
        self.path = [['GAMMA', 'H'], ['H', 'N'], ['N', 'GAMMA'], ['GAMMA', 'P'], 
                     ['P', 'H'], ['P', 'N']]

    # --------------------------------------------------------------------------
    # 9. Tetragonal Primitive (tP) - Rigid Lattice
    # --------------------------------------------------------------------------
    def _tP1_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'Z': [0.0, 0.0, 0.5], 'M': [0.5, 0.5, 0.0],
            'A': [0.5, 0.5, 0.5], 'R': [0.0, 0.5, 0.5], 'X': [0.0, 0.5, 0.0]
        }
        self.path = [['GAMMA', 'X'], ['X', 'M'], ['M', 'GAMMA'], ['GAMMA', 'Z'], 
                     ['Z', 'R'], ['R', 'A'], ['A', 'Z'], ['X', 'R'], ['M', 'A']]

    # --------------------------------------------------------------------------
    # 10. Hexagonal Primitive (hP) - Rigid Lattices
    # --------------------------------------------------------------------------
    def _hP1_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'A': [0.0, 0.0, 0.5], 'K': [1.0/3.0, 1.0/3.0, 0.0],
            'H': [1.0/3.0, 1.0/3.0, 0.5], 'H_2': [1.0/3.0, 1.0/3.0, -0.5], 
            'M': [0.5, 0.0, 0.0], 'L': [0.5, 0.0, 0.5]
        }
        self.path = [['GAMMA', 'M'], ['M', 'K'], ['K', 'GAMMA'], ['GAMMA', 'A'], 
                     ['A', 'L'], ['L', 'H'], ['H', 'A'], ['L', 'M'], ['H', 'K'], ['K', 'H_2']]

    def _hP2_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'A': [0.0, 0.0, 0.5], 'K': [1.0/3.0, 1.0/3.0, 0.0],
            'H': [1.0/3.0, 1.0/3.0, 0.5], 'H_2': [1.0/3.0, 1.0/3.0, -0.5], 
            'M': [0.5, 0.0, 0.0], 'L': [0.5, 0.0, 0.5]
        }
        self.path = [['GAMMA', 'M'], ['M', 'K'], ['K', 'GAMMA'], ['GAMMA', 'A'], 
                     ['A', 'L'], ['L', 'H'], ['H', 'A'], ['L', 'M'], ['H', 'K']]

    # --------------------------------------------------------------------------
    # 11. Orthorhombic Primitive (oP) - Rigid Lattice
    # --------------------------------------------------------------------------
    def _oP1_get_kpath(self):
        self.points = {
            'GAMMA': [0.0, 0.0, 0.0], 'X': [0.5, 0.0, 0.0], 'Z': [0.0, 0.0, 0.5],
            'U': [0.5, 0.0, 0.5], 'Y': [0.0, 0.5, 0.0], 'S': [0.5, 0.5, 0.0],
            'T': [0.0, 0.5, 0.5], 'R': [0.5, 0.5, 0.5]
        }
        self.path = [['GAMMA', 'X'], ['X', 'S'], ['S', 'Y'], ['Y', 'GAMMA'], 
                     ['GAMMA', 'Z'], ['Z', 'U'], ['U', 'R'], ['R', 'T'], 
                     ['T', 'Z'], ['X', 'U'], ['Y', 'T'], ['S', 'R']]


    def _get_primitive_from_conventional(self, bravais_symbol: str):
        """
        Constructs the standardized primitive cell directly from the conventional cell
        using rigorously defined transformation matrices, avoiding constructor side-effects.
        """
        P = self._get_transformation_matrix(bravais_symbol)

        correct_conv_lattice = self.conventional_structure.lattice_vectors
        correct_conv_coords = self.conventional_structure.frac_coords

        # ----------------------------------------------------------------------
        # CORE FIX 1: Tensor Algebra for Basis Vector Linear Combination
        # ----------------------------------------------------------------------
        # Since lattice vectors are row vectors (L_ij where i is the vector index 
        # and j is the Cartesian component), the transformation matrix P must be 
        # applied via LEFT-MULTIPLICATION: L_prim = P @ L_conv
        correct_prim_lattice = np.dot(P, correct_conv_lattice)       

        # ----------------------------------------------------------------------
        # CORE FIX 2: Inverse Mapping for Fractional Coordinates
        # ----------------------------------------------------------------------
        # Real-space Cartesian coordinates (R) must remain invariant: 
        # R = r_prim @ L_prim = r_conv @ L_conv
        # Substituting L_prim: r_prim @ (P @ L_conv) = r_conv @ L_conv
        # Therefore: r_prim = r_conv @ P^-1 (RIGHT-MULTIPLICATION by inverse P)
        P_inv = np.linalg.inv(P)
        prim_frac_coords_all = np.dot(correct_conv_coords, P_inv)

        # --- Robust atom deduplication based on symmetry precision ---
        unique_indices = []
        for i, pos in enumerate(prim_frac_coords_all):
            is_duplicate = False
            for j in unique_indices:
                diff = pos - prim_frac_coords_all[j]
                if (self.conventional_structure.atomic_species[i] == self.conventional_structure.atomic_species[j] and 
                    np.all(np.abs(diff - np.round(diff)) < self.symprec)):
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_indices.append(i)

        unique_species = [self.conventional_structure.atomic_species[i] for i in unique_indices]
        unique_frac_coords = prim_frac_coords_all[unique_indices]

        # ----------------------------------------------------------------------
        # CORE FIX 3: Clean OOP Instantiation (No Context Pollution)
        # ----------------------------------------------------------------------
        # Instantiate the Structure object cleanly through the constructor to 
        # guarantee internal state encapsulation and memory safety.
        self.primitive_structure = self._structure_class(
            lattice=correct_prim_lattice,
            species=unique_species,
            coords=unique_frac_coords,
            coords_are_cartesian=False
        )

        # Enforce periodic boundary conditions (wrapping fractional coordinates into [0, 1))
        self.primitive_structure.wrap_positions()




    def _determine_extended_bravais_type(self, symbol: str, spg_num: int, a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> str:
        """
        Determines the specific SeeK-path extended type based on the Bravais symbol and geometry.
        Rigorously adheres to SC2010, including the reciprocal lattice metric tensor calculation for aP.
        """
        import math
        import numpy as np

        if symbol == 'cP':
            return 'cP1' if 195 <= spg_num <= 206 else 'cP2'
        if symbol == 'cF':
            return 'cF1' if 195 <= spg_num <= 206 else 'cF2'
        if symbol == 'cI':
            return 'cI1'
        if symbol == 'tP':
            return 'tP1'
        if symbol == 'tI':
            return 'tI1' if c <= a else 'tI2'
        if symbol == 'oP':
            return 'oP1'
        if symbol == 'oF':
            tol = 1e-8
            a2_inv, b2_inv, c2_inv = 1 / (a*a), 1 / (b*b), 1 / (c*c)
            if a2_inv > b2_inv + c2_inv + tol: return 'oF1'
            if c2_inv > a2_inv + b2_inv + tol: return 'oF2'
            return 'oF3'
        if symbol == 'oI':
            if c > a and c > b: return 'oI1'
            if a > c and a > b: return 'oI2'
            if b > a and b > c: return 'oI3'
            return 'oI1' # Fallback for equilateral case
        if symbol == 'oC':
            return 'oC1' if a <= b else 'oC2'
        if symbol == 'oA':
            return 'oA1' if b <= c else 'oA2'
        if symbol == 'hP':
            hP1_spg_nums = {143, 144, 145, 146, 147, 148, 149, 151, 153, 157, 159, 160, 161, 162, 163}
            return 'hP1' if spg_num in hP1_spg_nums else 'hP2'
        if symbol == 'hR':
            return 'hR1' if math.sqrt(3.0) * a < math.sqrt(2.0) * c else 'hR2'
        if symbol == 'mP':
            return 'mP1'
        if symbol == 'mC':
            beta_rad = math.radians(beta)
            if b < a * math.sin(beta_rad):
                return 'mC1'
            else:
                condition = -a * math.cos(beta_rad) / c + (a**2 * math.sin(beta_rad)**2) / b**2
                return 'mC2' if condition <= 1 else 'mC3'

        # === The Missing Triclinic (aP) Logic ===
        if symbol == 'aP':
            # SC2010 classification for aP MUST use reciprocal space angles (alpha*, beta*, gamma*)
            ca, cb, cg = math.cos(math.radians(alpha)), math.cos(math.radians(beta)), math.cos(math.radians(gamma))

            # Construct Real Space Metric Tensor G
            G = np.array([
                [a*a,    a*b*cg, a*c*cb],
                [a*b*cg, b*b,    b*c*ca],
                [a*c*cb, b*c*ca, c*c   ]
            ])

            # Invert to get Reciprocal Metric Tensor G*
            G_inv = np.linalg.inv(G)

            # Extract cosines of reciprocal angles from G* elements
            cos_kalpha = G_inv[1, 2] / math.sqrt(G_inv[1, 1] * G_inv[2, 2])
            cos_kbeta  = G_inv[0, 2] / math.sqrt(G_inv[0, 0] * G_inv[2, 2])
            cos_kgamma = G_inv[0, 1] / math.sqrt(G_inv[0, 0] * G_inv[1, 1])

            # Type II (aP2): Reciprocal angles are > 90 degrees (cos <= 0)
            if cos_kalpha <= 1e-5 and cos_kbeta <= 1e-5 and cos_kgamma <= 1e-5:
                return 'aP2'
            # Type I (aP3): Reciprocal angles are < 90 degrees (cos >= 0)
            else:
                return 'aP3'

        return symbol

    def _get_triclinic_primitive_cell(self) -> Tuple[Structure, str]:
        """
        Implements the special standardization procedure for triclinic (aP) cells.
        This follows the SeeK-path methodology of standardizing the reciprocal lattice
        to find the correct real-space primitive cell for band path generation.
        This is a translation of the `get_primitive_cell_triclinic` Fortran subroutine.
        """
        from .structure import Structure # Local import to avoid circular dependency at module level

        # 1. Start with the Niggli-reduced reciprocal cell of the *initial* structure.
        reciprocal_cell = self._initial_structure.reciprocal_vectors
        spglib.niggli_reduce(reciprocal_cell, self.symprec)

        # This Niggli-reduced reciprocal cell corresponds to a specific real-space cell.
        # Note: (A^-1)^T = (A^T)^-1. The inverse transpose of the real lattice is the reciprocal lattice.
        # So, the inverse transpose of the reciprocal lattice is the real lattice.
        real_cell_2 = np.linalg.inv(reciprocal_cell).T

        # 2. Find the transformation matrix M2 that makes the first column of the
        #    reciprocal metric tensor have the smallest absolute value.
        #    g_ij = b_i . b_j
        b1, b2, b3 = reciprocal_cell
        cos_alpha_star = np.dot(b2, b3) / (np.linalg.norm(b2) * np.linalg.norm(b3))
        cos_beta_star  = np.dot(b1, b3) / (np.linalg.norm(b1) * np.linalg.norm(b3))
        cos_gamma_star = np.dot(b1, b2) / (np.linalg.norm(b1) * np.linalg.norm(b2))

        conditions = [
            abs(cos_alpha_star), abs(cos_beta_star), abs(cos_gamma_star)
        ]

        M2_matrices = [
            np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), # Corresponds to smallest |cos_alpha*|
            np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]), # Corresponds to smallest |cos_beta*|
            np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # Corresponds to smallest |cos_gamma*|
        ]

        # Sort matrices by condition value
        sorted_matrices = [m for _, m in sorted(zip(conditions, M2_matrices), key=lambda pair: pair[0])]
        M2 = sorted_matrices[0]

        # Apply M2 to the real-space cell
        real_cell_3 = M2 @ real_cell_2

        # 3. Determine the transformation M3 that ensures the reciprocal cell angles
        #    are either all acute (type 3, aP3) or all obtuse (type 2, aP2).
        reciprocal_cell_3 = np.linalg.inv(real_cell_3).T
        b1, b2, b3 = reciprocal_cell_3
        cos_alpha3_star = np.dot(b2, b3) / (np.linalg.norm(b2) * np.linalg.norm(b3))
        cos_beta3_star  = np.dot(b1, b3) / (np.linalg.norm(b1) * np.linalg.norm(b3))
        cos_gamma3_star = np.dot(b1, b2) / (np.linalg.norm(b1) * np.linalg.norm(b2))

        signs = [s > 0 for s in [cos_alpha3_star, cos_beta3_star, cos_gamma3_star]]
        num_positive = sum(signs)

        M3 = np.eye(3)
        if num_positive == 1: # Cases 2a, 3a, 4a
            if signs[0]: M3 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
            if signs[1]: M3 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
            if signs[2]: M3 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
        elif num_positive == 2: # Cases 2b, 3b, 4b (same matrices as above)
            if not signs[0]: M3 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
            if not signs[1]: M3 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
            if not signs[2]: M3 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])

        # Apply M3 to the real-space cell
        final_real_cell = M3 @ real_cell_3

        # 4. Determine final extended Bravais type (aP2 or aP3)
        final_reciprocal_cell = np.linalg.inv(final_real_cell).T
        b1, b2, b3 = final_reciprocal_cell
        cos_alpha_final = np.dot(b2, b3) / (np.linalg.norm(b2) * np.linalg.norm(b3))
        cos_beta_final  = np.dot(b1, b3) / (np.linalg.norm(b1) * np.linalg.norm(b3))
        cos_gamma_final = np.dot(b1, b2) / (np.linalg.norm(b1) * np.linalg.norm(b2))

        if cos_alpha_final <= 0 and cos_beta_final <= 0 and cos_gamma_final <= 0:
            extended_type = "aP2"
        else: # All other valid cases must be all-acute
            extended_type = "aP3"

        # 5. Create the new standardized primitive Structure object
        # The atoms must be remapped to this new cell. We do this by converting
        # the original Cartesian coordinates to fractional with the new lattice.
        final_primitive_structure = Structure(
            lattice=final_real_cell,
            species=self._initial_structure.atomic_species,
            coords=self._initial_structure.cart_coords,
            coords_are_cartesian=True
        )
        # Convert to fractional and wrap into the cell
        final_primitive_structure.to_direct()
        final_primitive_structure.wrap_positions()

        return final_primitive_structure, extended_type

    def __repr__(self) -> str:
        if self.path:
            path_str = " -> ".join(self.path[0])
            return (f"<KPath for '{self.extended_bravais_type}': "
                    f"{len(self.points)} points, {len(self.path)} segments. "
                    f"Example path: {path_str}>")
        return "<KPath: No valid path found>"


    def export_json(self, filename: str):
        """
        Exports the k-path and primitive structure data to a standardized JSON format
        focusing on fractional coordinates.
        """
        import json
        import numpy as np

        # 1. Coordinate Transformation Matrices
        real_lattice = np.array(self.primitive_structure.lattice_vectors, dtype=np.float64)
        rec_lattice = np.linalg.inv(real_lattice).T

        # 2. Map K-points (Cartesian & Relative)
        kpoints_cart = {}
        kpoints_rel = {}
        for label, frac_coords in self.points.items():
            frac_array = np.array(frac_coords, dtype=np.float64)
            cart_coords = np.dot(frac_array, rec_lattice)
            kpoints_cart[label] = cart_coords.tolist()
            kpoints_rel[label] = frac_array.tolist()

        # 3. Handle Atomic Positions (Fractional only)
        at_frac = np.array(self.primitive_structure.atomic_coords, dtype=np.float64)

        # 4. Assemble Payload based on User Schema
        data = {
            "b1": rec_lattice[0].tolist(),
            "b2": rec_lattice[1].tolist(),
            "b3": rec_lattice[2].tolist(),
            "kpoints": kpoints_cart,
            "kpoints_rel": kpoints_rel,
            "path": getattr(self, 'path', []),
            "primitive_lattice": real_lattice.tolist(),
            "primitive_positions": at_frac.tolist(),
            "primitive_symbols": self.primitive_structure.atomic_species
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        print(f"  -> SUCCESS: K-Path JSON exported to '{filename}'")   

    @classmethod
    def read_json(cls, filename: str) -> 'KPath':
        """
        Alternative Constructor: Reads a previously exported K-Path JSON file 
        and fully reconstructs the KPath object in memory.
        
        ARCHITECTURAL DESIGN:
        Uses `cls.__new__(cls)` to bypass the standard `__init__` method. 
        This prevents redundant and expensive spglib symmetry calculations, 
        achieving O(1) instant loading from the JSON payload.
        """
        import json
        import os

        if not os.path.exists(filename):
            raise FileNotFoundError(f"[FATAL] Cannot find JSON file: {filename}")

        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 1. Zero-overhead instantiation (Bypass __init__)
        instance = cls.__new__(cls)

        # 2. Restore K-path topological topology
        instance.points = data.get("kpoints_rel", {})
        instance.path = data.get("path", [])
        instance.extended_bravais_type = data.get("bravais_type", "Imported_from_JSON")

        # 3. Restore the primitive structure required for BZ visualization
        lattice = data.get("primitive_lattice")
        species = data.get("primitive_symbols")
        coords = data.get("primitive_positions")

        if lattice is not None and species is not None and coords is not None:
            try:
                # Dynamic import to handle both standalone and package execution
                import sys
                core_dir = os.path.dirname(os.path.abspath(__file__))
                if core_dir not in sys.path:
                    sys.path.insert(0, core_dir)
                from structure import Structure

                # Reconstruct the Structure object using Fractional coords
                instance.primitive_structure = Structure(
                    lattice=lattice, 
                    species=species, 
                    coords=coords, 
                    coords_are_cartesian=False
                )
            except Exception as e:
                import warnings
                warnings.warn(f"Failed to reconstruct Structure object from JSON: {e}")
                instance.primitive_structure = None
        else:
            instance.primitive_structure = None

        print(f"  -> SUCCESS: KPath instance flawlessly restored from '{filename}'")
        return instance

    @staticmethod
    def read_structure_from_json(filename: str) -> 'Structure':
        """
        Utility Function: Purely extracts and reconstructs the primitive Structure 
        object from a previously exported K-Path JSON file, ignoring topological data.
        
        ARCHITECTURAL DESIGN:
        This serves as a lightweight deserializer when downstream tasks (like DOS, 
        Charge Density, or ML Potentials) only need the atomic geometry and lattice, 
        without the overhead of loading K-Path matrices.
        """
        import json
        import os

        if not os.path.exists(filename):
            raise FileNotFoundError(f"[FATAL] Cannot find JSON file: {filename}")

        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Extract only the structural components
        lattice = data.get("primitive_lattice")
        species = data.get("primitive_symbols")
        coords = data.get("primitive_positions")

        if lattice is None or species is None or coords is None:
            raise ValueError(f"[FATAL] JSON file '{filename}' lacks complete structural data (lattice/symbols/positions).")

        # Dynamic import to ensure the Structure class is available
        try:
            import sys
            core_dir = os.path.dirname(os.path.abspath(__file__))
            if core_dir not in sys.path:
                sys.path.insert(0, core_dir)
            from structure import Structure
        except ImportError as e:
            raise RuntimeError(f"Failed to import Structure module: {e}")

        # Reconstruct and return purely the Structure object (fractional coords)
        struct = Structure(
            lattice=lattice, 
            species=species, 
            coords=coords, 
            coords_are_cartesian=False
        )

        print(f"  -> SUCCESS: Pure Structure object ({len(species)} atoms) extracted from '{filename}'")
        return struct

    def visualize_bz(self, show_fig: bool = True):
        """
        Renders 3D Brillouin Zone polyhedron, reciprocal basis vectors,
        and high-symmetry node markers using Plotly.

        Args:
            show_fig (bool): If True, invokes fig.show() to render the Plotly figure directly.

        Returns:
            plotly.graph_objects.Figure or None: The generated 3D Plotly figure object,
            or None if required dependencies (Plotly/NumPy) are missing.
        """
        try:
            import plotly.graph_objects as go
            import numpy as np
        except ImportError:
            import warnings
            warnings.warn("Plotly or NumPy is not installed. 3D visualization is disabled.")
            return None

        # Fetch standard crystal and BZ polyhedron geometry payload
        kpath_data = self.find_kpath()
        fig = go.Figure()

        # ----------------------------------------------------------------------
        # Trace 1: Wigner-Seitz Polyhedron Shell (Brillouin Zone Volume)
        # ----------------------------------------------------------------------
        if "verts" in kpath_data and len(kpath_data["verts"]) > 0:
            verts = kpath_data["verts"]
            fig.add_trace(go.Mesh3d(
                x=[v[0] for v in verts], 
                y=[v[1] for v in verts], 
                z=[v[2] for v in verts],
                alphahull=0, color='lightblue', opacity=0.15,
                name='First Brillouin Zone', hoverinfo='skip'
            ))

        # ----------------------------------------------------------------------
        # Trace 1.5: Brillouin Zone Edges (Wireframe Boundary Mesh)
        # ----------------------------------------------------------------------
        if "verts" in kpath_data and "faces" in kpath_data:
            verts = kpath_data["verts"]
            faces = kpath_data["faces"]
            edge_x, edge_y, edge_z = [], [], []
            for face in faces:
                for i in range(len(face)):
                    p1 = verts[face[i]]
                    p2 = verts[face[(i + 1) % len(face)]]
                    edge_x.extend([p1[0], p2[0], None])
                    edge_y.extend([p1[1], p2[1], None])
                    edge_z.extend([p1[2], p2[2], None])
            fig.add_trace(go.Scatter3d(
                x=edge_x, y=edge_y, z=edge_z, mode='lines',
                line=dict(color='black', width=3), name='BZ Edges', hoverinfo='skip'
            ))

        # ----------------------------------------------------------------------
        # Trace 2: Reciprocal Basis Vectors (b1, b2, b3 with Cones)
        # ----------------------------------------------------------------------
        if "basis" in kpath_data:
            basis_colors = ['red', 'green', 'blue']
            basis_labels = ['b\u2081', 'b\u2082', 'b\u2083']
            for idx, vec in enumerate(kpath_data["basis"]):
                v_norm = np.linalg.norm(vec)
                if v_norm == 0: continue
                u, v, w = vec[0] / v_norm, vec[1] / v_norm, vec[2] / v_norm
                fig.add_trace(go.Scatter3d(
                    x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]], mode='lines',
                    line=dict(color=basis_colors[idx], width=4), name=basis_labels[idx], hoverinfo='skip'
                ))
                fig.add_trace(go.Cone(
                    x=[vec[0]], y=[vec[1]], z=[vec[2]], u=[u], v=[v], w=[w],
                    sizemode="absolute", sizeref=max(0.2, v_norm * 0.1), anchor="tip",
                    colorscale=[[0, basis_colors[idx]], [1, basis_colors[idx]]], showscale=False, hoverinfo='skip'
                ))

        # ----------------------------------------------------------------------
        # Trace 3: High-Symmetry Nodes & Academic Typography
        # ----------------------------------------------------------------------
        annotations = []
        kpoint_labels = kpath_data.get("kpoint_labels", [])

        for kp in kpoint_labels:
            x, y, z = kp["cart_coords"]
            formatted_label = kp["label"]

            fig.add_trace(go.Scatter3d(
                x=[x], y=[y], z=[z], mode='markers',
                marker=dict(size=5, color='black'),
                name=formatted_label, hoverinfo='text',
                text=f"{formatted_label} | Frac: {kp['frac_coords']}"
            ))

            annotations.append(dict(
                showarrow=False, x=x, y=y, z=z, text=formatted_label,
                xanchor="left", xshift=8, yshift=8,
                font=dict(color="black", size=16)
            ))

        # Layout Configuration
        axis_clean = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='')
        fig.update_layout(
            scene=dict(xaxis=axis_clean, yaxis=axis_clean, zaxis=axis_clean, annotations=annotations),
            margin=dict(l=0, r=0, b=0, t=0), showlegend=False, plot_bgcolor='white', paper_bgcolor='white'
        )

        if show_fig:
            fig.show()

        return fig

    def visualize_kpath(self, segments: Optional[List[Tuple[str, str]]] = None, show_fig: bool = True):
        """
        Renders the 3D Brillouin Zone base geometry and overlays topological band path segments with arrows.

        Args:
            segments (Optional[List[Tuple[str, str]]]): Custom path segments to display. Uses standard self.path if None.
            show_fig (bool): If True, invokes fig.show() to display the combined rendering.
        """
        # Step 1: Render base Brillouin Zone geometry without displaying yet
        fig = self.visualize_bz(show_fig=False)
        if fig is None:
            return None

        import numpy as np
        import plotly.graph_objects as go

        # Step 2: Build coordinate lookup table for segment mapping
        kpath_data = self.find_kpath()
        coord_map = {}
        for kp in kpath_data.get("kpoint_labels", []):
            coords = tuple(kp["cart_coords"])
            coord_map[kp["raw_label"]] = coords
            coord_map[kp["label"]] = coords

        # Step 3: Overlay Path Segments & Directional Arrows onto BZ Figure
        target_segments = segments if segments is not None else self.path
        parsed_segments = self.get_segment_data(segments=target_segments)

        for seg in parsed_segments:
            start_key, end_key = seg["start_label"], seg["end_label"]

            if start_key in coord_map and end_key in coord_map:
                start_pt, end_pt = coord_map[start_key], coord_map[end_key]
                fig.add_trace(go.Scatter3d(
                    x=[start_pt[0], end_pt[0]], y=[start_pt[1], end_pt[1]], z=[start_pt[2], end_pt[2]],
                    mode='lines', line=dict(color='orange', width=5), showlegend=False, hoverinfo='none'
                ))

                vx, vy, vz = end_pt[0] - start_pt[0], end_pt[1] - start_pt[1], end_pt[2] - start_pt[2]
                v_norm = np.linalg.norm([vx, vy, vz])
                if v_norm > 1e-5:
                    mx, my, mz = start_pt[0] + vx * 0.5, start_pt[1] + vy * 0.5, start_pt[2] + vz * 0.5
                    ux, uy, uz = vx / v_norm, vy / v_norm, vz / v_norm
                    fig.add_trace(go.Cone(
                        x=[mx], y=[my], z=[mz], u=[ux], v=[uy], w=[uz],
                        sizemode="absolute", sizeref=0.2, anchor="center",
                        colorscale=[[0, 'orange'], [1, 'orange']], showscale=False, hoverinfo='skip'
                    ))

        if show_fig:
            fig.show()

        return fig


    def print_kpath(self):
        """
        Debug output: Prints Fractional and Cartesian coordinates of all points,
        along with the Reciprocal Lattice Basis (including the 2*PI factor).
        """
        import numpy as np
        print("\n" + "=" * 80)
        print("                 K-PATH ANALYSIS SUMMARY")
        print("=" * 80)

        bravais = getattr(self, 'extended_bravais_type', 'N/A')
        print(f"  Identified Bravais Type : {bravais}")
        print("-" * 80)

        # 1.  (Reciprocal Basis)
        #  2*PI  VASP/Seekpath 
        if self.primitive_structure:
            real_lattice = np.array(self.primitive_structure.lattice_vectors)
            # : B = 2 * PI * inv(A).T
            reciprocal_matrix = 2 * np.pi * np.linalg.inv(real_lattice).T

            print("  Reciprocal Lattice Basis (b1, b2, b3) [unit: 1/Angstrom]:")
            for i, b in enumerate(reciprocal_matrix):
                print(f"    b{i+1} : [ {b[0]:12.8f}, {b[1]:12.8f}, {b[2]:12.8f} ]")
        else:
            print("  [ERROR] Primitive structure missing. Reciprocal basis unknown.")
            return

        print("-" * 80)
        print(f"  {'Label':>8} | {'Fractional Coordinates':^30} | {'Cartesian Coordinates':^30}")
        print("-" * 80)

        # 2. 
        if hasattr(self, 'points') and self.points:
            for label in sorted(self.points.keys()):
                frac = np.array(self.points[label])
                cart = np.dot(frac, reciprocal_matrix)

                frac_str = f"{frac[0]:8.5f}, {frac[1]:8.5f}, {frac[2]:8.5f}"
                cart_str = f"{cart[0]:8.5f}, {cart[1]:8.5f}, {cart[2]:8.5f}"
                print(f"  {label:>8} | [ {frac_str} ] | [ {cart_str} ]")
        else:
            print("    No points defined.")

        print("-" * 80)
        print("  Suggested K-Path Segments:")
        if hasattr(self, 'path') and self.path:
            path_str = " | ".join([f"{p[0]}-{p[1]}" for p in self.path])
            print(f"    {path_str}")

        print("=" * 80 + "\n")         

    def write_primitive_poscar(self, filename="POSCAR_PRIMITIVE"):
        """
        Outputs the identified and standardized primitive cell in POSCAR format.
        Useful for verifying the structure before running VASP or VASPKIT.
        """
        if not hasattr(self, 'primitive_structure') or self.primitive_structure is None:
            print("[ERROR] Primitive structure has not been identified yet.")
            return

        try:
            with open(filename, 'w') as f:
                # Header with the identified Bravais type
                f.write(f"Standardized Primitive Cell ({self.extended_bravais_type})\n")
                f.write("1.0\n")

                # 1. Write Lattice Vectors (Real Space)
                # Extracted from self.primitive_structure.lattice_vectors
                for vec in self.primitive_structure.lattice_vectors:
                    f.write(f"  {vec[0]:15.10f} {vec[1]:15.10f} {vec[2]:15.10f}\n")

                # 2. Group species and counts
                # Based on primitive_symbols logic
                species_list = self.primitive_structure.atomic_species
                unique_species = []
                counts = []
                for s in species_list:
                    if s not in unique_species:
                        unique_species.append(s)
                        # Count occurrences in the primitive cell
                        counts.append(species_list.count(s))

                f.write(f"  {'  '.join(unique_species)}\n")
                f.write(f"  {'  '.join(map(str, counts))}\n")

                # 3. Write Coordinates (Direct/Fractional)
                f.write("Direct\n")
                for coord in self.primitive_structure.frac_coords:
                    f.write(f"  {coord[0]:15.10f} {coord[1]:15.10f} {coord[2]:15.10f}\n")

            print(f" -> SUCCESS: Identified primitive structure exported to '{filename}'")

        except Exception as e:
            print(f"[ERROR] Failed to write POSCAR: {e}")

class KPath_2D(KPath):
    """Convenience Subclass for 2D Brillouin Zone & K-Path Generation."""
    def __init__(
        self, 
        structure: 'Structure', 
        symprec: float = 1e-5, 
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True
    ):
        super().__init__(
            structure=structure,
            dimension=2,
            symprec=symprec,
            include_mirrored_path=include_mirrored_path,
            primitive_reduction=primitive_reduction
        )


class KPath_1D(KPath):
    """Convenience Subclass for 1D Brillouin Zone & K-Path Generation."""
    def __init__(
        self, 
        structure: 'Structure', 
        symprec: float = 1e-5, 
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True
    ):
        super().__init__(
            structure=structure,
            dimension=1,
            symprec=symprec,
            include_mirrored_path=include_mirrored_path,
            primitive_reduction=primitive_reduction
        )


# ==============================================================================
# --- STANDALONE TEST FUNCTIONS ---
# ==============================================================================

def _get_demo_structure():
    """Helper to load 'POSCAR' if present, or construct a default Silicon (FCC) cell."""
    try:
        from .structure import Structure
    except ImportError:
        import sys
        core_dir = os.path.dirname(os.path.abspath(__file__))
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        from structure import Structure

    poscar_path = "POSCAR"
    if os.path.exists(poscar_path):
        print(f"[Init] Reading crystal structure from '{poscar_path}'...")
        return Structure.from_file(poscar_path, backend=None)
    else:
        print(f"[Init] '{poscar_path}' not found. Generating default Silicon (FCC) cell...")
        a = 5.43
        lattice = [
            [0.0, a / 2.0, a / 2.0],
            [a / 2.0, 0.0, a / 2.0],
            [a / 2.0, a / 2.0, 0.0]
        ]
        species = ["Si", "Si"]
        coords = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
        return Structure(lattice=lattice, species=species, coords=coords, coords_are_cartesian=False)

def test_print_kpath():
    """Test 1: Prints high-symmetry points and exports standardized primitive POSCAR."""
    print("\n==================================================")
    print("  TEST 1: Print High-Symmetry Points & Save Primitive Cell")
    print("==================================================")
    
    struct = _get_demo_structure()
    kpath = struct.kpath

    # Print high-symmetry points & reciprocal basis
    kpath.print_kpath()

    # Save standardized primitive cell
    kpath.write_primitive_poscar("POSCAR_PRIMITIVE")


def test_visualize_kpath():
    """Test 2: Multi-format path exports (ABACUS & VASP Bundle) and 3D BZ rendering."""
    print("\n==================================================")
    print("  TEST 2: Plotly 3D BZ Visualization & Multi-Format Bundle Export")
    print("==================================================")
    
    struct = _get_demo_structure()
    kpath = struct.kpath

    #  cF2 (FCC) ("", "X"), ("X", "U"), ("K", ""), ("", "L")
    my_segments = [("\u0393", "X"), ("X", "U"), ("K", "\u0393"), ("\u0393", "L")]

    # 1.  ABACUS  (KPT)
    kpath.to_file(format="abacus", kspacing=0.03, segments=my_segments)

    # 2.  VASP ZIP  ( KPOINTS  PRIMITIVE_POSCAR)
    kpath.to_file(format="vasp", kspacing=0.03, segments=my_segments, bundle=True)

    # 3.  Plotly 3D 
    print("Rendering 3D Interactive Brillouin Zone...")
    kpath.visualize_kpath(show_fig=True)


# ==============================================================================
# --- CUSTOM PATH TEST FUNCTION ---
# ==============================================================================

def test_custom_bandpath():
    """
    Test 3: Custom band path definition, segment analysis, 
    multi-format export, and 3D BZ visualization.
    """
    print("\n==================================================")
    print("  TEST 3: Custom Band Path Definition & 3D Visualization")
    print("==================================================")

    struct = _get_demo_structure()
    kpath = struct.kpath

    # Define custom path using Unicode Greek letters
    custom_segments = [("\u0393", "X"), ("X", "L"), ("L", "\u0393")]

    # Fetch parsed segment details
    parsed_segments = kpath.get_segment_data(segments=custom_segments, kspacing=0.03)
    
    print("-" * 65)
    print(f"{'Segment Pair':<18} | {'Points':<8} | {'Start Frac Coords':<25}")
    print("-" * 65)
    for seg in parsed_segments:
        label_pair = f"{seg['start_unicode']} -> {seg['end_unicode']}"
        s_frac = f"[{seg['start_frac'][0]:.3f}, {seg['start_frac'][1]:.3f}, {seg['start_frac'][2]:.3f}]"
        print(f"{label_pair:<18} | {seg['num_pts']:<8} | {s_frac:<25}")
    print("-" * 65)

    # Export configuration files
    kpath.to_file(format="vasp", kspacing=0.03, segments=custom_segments, filename="KPOINTS_CUSTOM")
    kpath.to_file(format="qe", kspacing=0.03, segments=custom_segments, filename="kpath_custom.in")

    print("\nRendering 3D Interactive Brillouin Zone with custom path...")
    kpath.visualize_kpath(segments=custom_segments, show_fig=True)


def test_graphene_kpath():
    """
    Graphene monolayer test: Embeds structure definition inside the function,
    prints analysis summary, exports primitive POSCAR & VASP bundle,
    and visualizes the RECOMMENDED K-path in 3D.
    """
    print("\n==================================================")
    print("  TEST: Recommended K-Path for Graphene Monolayer")
    print("==================================================")

    # Dynamic import to guarantee Structure class availability
    try:
        from .structure import Structure
    except ImportError:
        import sys, os
        core_dir = os.path.dirname(os.path.abspath(__file__))
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        from structure import Structure

    # 1. Embed Graphene monolayer structure directly inside the test function
    a = 2.46
    c = 15.0
    lattice = [
        [a, 0.0, 0.0],
        [-a / 2.0, a * np.sqrt(3) / 2.0, 0.0],
        [0.0, 0.0, c]
    ]
    species = ["C", "C"]
    coords = [[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.0]]
    struct = Structure(lattice=lattice, species=species, coords=coords, coords_are_cartesian=False)

    # 2. Access KPath instance via property
    kpath = struct.kpath

    # 3. Print analysis summary (High-symmetry points, reciprocal basis, and recommended path)
    kpath.print_kpath()

    # 4. Save primitive cell and export default recommended K-path bundle
    kpath.write_primitive_poscar("POSCAR_GRAPHENE_PRIM")
    kpath.to_file(format="vasp", kspacing=0.03, bundle=True, filename="kpath_graphene_recommended.zip")

    # 5. Visualize the RECOMMENDED K-path (Not passing custom segments)
    print("Rendering 3D Interactive Brillouin Zone with RECOMMENDED path...")
    kpath.visualize_kpath(show_fig=True)


def test_graphene_3x3_folding():
    """
    Renders the overlay of Graphene 1x1x1 Primitive BZ and 3x3x1 Supercell BZ.
    Demonstrates the band-folding physics where primitive K-point (Dirac point) 
    folds directly onto the supercell Gamma point.
    """
    print("\n==================================================")
    print("  TEST: Graphene 1x1x1 vs 3x3x1 Band Folding BZ Overlay")
    print("==================================================")

    # Dynamic import to guarantee Structure class availability
    try:
        from .structure import Structure
    except ImportError:
        import sys, os
        core_dir = os.path.dirname(os.path.abspath(__file__))
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        from structure import Structure

    import numpy as np
    import plotly.graph_objects as go

    # 1. Construct 1x1x1 Primitive Graphene Monolayer
    a, c = 2.46, 15.0
    lattice_prim = [
        [a, 0.0, 0.0],
        [-a / 2.0, a * np.sqrt(3) / 2.0, 0.0],
        [0.0, 0.0, c]
    ]
    struct_prim = Structure(
        lattice=lattice_prim, 
        species=["C", "C"], 
        coords=[[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.0]], 
        coords_are_cartesian=False
    )

    # 2. Render 1x1x1 Primitive BZ Base Shell (Translucent Lightblue)
    kpath_prim = struct_prim.kpath
    fig = kpath_prim.visualize_bz(show_fig=False)

    # 3. Define 3x3x1 Expansion Matrix M and Construct Supercell
    M = np.array([
        [3, 0, 0],
        [0, 3, 0],
        [0, 0, 1]
    ], dtype=np.float64)

    real_prim = np.array(struct_prim.lattice_vectors, dtype=np.float64)
    real_super = M @ real_prim
    
    # Dummy supercell structure for BZ Voronoi decomposition
    struct_super = Structure(
        lattice=real_super,
        species=["C"] * 18,
        coords=[[0.0, 0.0, 0.0]] * 18,
        coords_are_cartesian=False
    )

    #  Instantiate Supercell KPath with primitive_reduction=False (Fast BZ calculation)
    kpath_super = KPath(struct_super, dimension=2, primitive_reduction=False)
    payload_super = kpath_super.find_kpath()

    # 4. Overlay 3x3x1 Folded BZ Polyhedron (Crimson Shell + Darkred Wireframe)
    verts_super = payload_super["verts"]
    faces_super = payload_super["faces"]

    if verts_super and len(verts_super) > 0:
        fig.add_trace(go.Mesh3d(
            x=[v[0] for v in verts_super],
            y=[v[1] for v in verts_super],
            z=[v[2] for v in verts_super],
            alphahull=0, color='crimson', opacity=0.35,
            name='3x3x1 Folded BZ', hoverinfo='skip'
        ))

        edge_x, edge_y, edge_z = [], [], []
        for face in faces_super:
            for i in range(len(face)):
                p1 = verts_super[face[i]]
                p2 = verts_super[face[(i + 1) % len(face)]]
                edge_x.extend([p1[0], p2[0], None])
                edge_y.extend([p1[1], p2[1], None])
                edge_z.extend([p1[2], p2[2], None])

        fig.add_trace(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z, mode='lines',
            line=dict(color='darkred', width=4),
            name='3x3x1 BZ Edges', hoverinfo='skip'
        ))

    # 5. Evaluate and Print K-Point Folding Coordinates
    rec_prim = 2.0 * np.pi * np.linalg.inv(real_prim).T
    M_T = M.T

    print("-" * 75)
    print(f"{'Node':<8} | {'1x1x1 Frac Coords':<22} | {'3x3x1 Frac Coords':<22} | {'Folding Status'}")
    print("-" * 75)

    for label, k_frac in kpath_prim.points.items():
        k_frac_arr = np.array(k_frac, dtype=np.float64)
        k_cart = np.dot(k_frac_arr, rec_prim)
        
        # Matrix projection: k_super = k_prim @ M^T
        k_super_frac = np.dot(k_frac_arr, M_T)
        
        if label == 'K':
            folding_note = "Folds -> \u0393 (Dirac Cone Folding)"
        elif label == 'M':
            folding_note = "Folds -> M (3x3 Zone Boundary)"
        else:
            folding_note = "Invariant Origin"

        k_prim_str = f"[{k_frac[0]:.3f}, {k_frac[1]:.3f}, {k_frac[2]:.3f}]"
        k_super_str = f"[{k_super_frac[0]:.2f}, {k_super_frac[1]:.2f}, {k_super_frac[2]:.2f}]"
        print(f"{label:<8} | {k_prim_str:<22} | {k_super_str:<22} | {folding_note}")

        # Highlight primitive node position with annotation
        marker_color = 'magenta' if label == 'K' else 'darkorange'
        fig.add_trace(go.Scatter3d(
            x=[k_cart[0]], y=[k_cart[1]], z=[k_cart[2]], mode='markers+text',
            marker=dict(size=7, color=marker_color),
            name=f"Prim {label}",
            text=f"{label} ({folding_note})" if label == 'K' else label,
            textposition="top center",
            textfont=dict(size=14, color='black')
        ))

    print("-" * 75)
    print("\nRendering 3D Interactive BZ Overlay (1x1x1 Primitive vs 3x3x1 Supercell)...")
    fig.show()


# ==============================================================================
# --- SILICON BRILLOUIN ZONE VISUALIZATION TEST ---
# ==============================================================================

def test_visualize_si_bz():
    """
    Silicon (Si) test: Constructs an FCC Silicon crystal structure,
    prints reciprocal lattice analysis, and renders purely the 3D 
    Brillouin Zone geometry without overlaying any band path lines.
    """
    print("\n==================================================")
    print("  TEST: Pure 3D Brillouin Zone Visualization for Silicon (FCC)")
    print("==================================================")

    # Dynamic import to guarantee Structure class availability
    try:
        from .structure import Structure
    except ImportError:
        import sys, os
        core_dir = os.path.dirname(os.path.abspath(__file__))
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        from structure import Structure

    # 1. Construct standard Silicon (FCC) crystal structure (a = 5.43 Angstroms)
    a = 5.43
    lattice = [
        [0.0, a / 2.0, a / 2.0],
        [a / 2.0, 0.0, a / 2.0],
        [a / 2.0, a / 2.0, 0.0]
    ]
    species = ["Si", "Si"]
    coords = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    struct = Structure(lattice=lattice, species=species, coords=coords, coords_are_cartesian=False)

    # 2. Access KPath instance via property
    kpath = struct.kpath

    # 3. Print analysis summary (Identified bravais: cF2, reciprocal basis, and nodes)
    kpath.print_kpath()

    # 4. Render PURELY the 3D Brillouin Zone geometry using visualize_bz()
    print("Rendering 3D Interactive Brillouin Zone for Silicon...")
    kpath.visualize_bz(show_fig=True)    

def test_visualize_sbz_tiling():

    """
    Tiles exactly 9 Supercell BZs (SBZs) to completely fill the Primitive BZ (PBZ) 
    for Graphene 3x3x1, rendered under pure Orthographic Projection (no 3D distortion).
    """
    print("\n==================================================")
    print("  TEST: Graphene 3x3x1 Full PBZ Tiling (Orthographic Projection)")
    print("==================================================")

    try:
        from .structure import Structure
    except ImportError:
        import sys, os
        core_dir = os.path.dirname(os.path.abspath(__file__))
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        from structure import Structure

    import numpy as np
    import plotly.graph_objects as go

    # 1.  1x1x1  PBZ 
    a, c = 2.46, 15.0
    lattice_prim = [[a, 0.0, 0.0], [-a / 2.0, a * np.sqrt(3) / 2.0, 0.0], [0.0, 0.0, c]]
    struct_prim = Structure(lattice=lattice_prim, species=["C", "C"], coords=[[0, 0, 0], [1/3, 2/3, 0]], coords_are_cartesian=False)
    
    kpath_prim = struct_prim.kpath
    fig = kpath_prim.visualize_bz(show_fig=False)
    rec_prim = 2.0 * np.pi * np.linalg.inv(np.array(lattice_prim)).T

    # 2.  3x3x1  SBZ  Wigner-Seitz 
    M_mat = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 1]], dtype=np.float64)
    real_super = M_mat @ np.array(lattice_prim)
    struct_super = Structure(lattice=real_super, species=["C"] * 18, coords=[[0, 0, 0]] * 18, coords_are_cartesian=False)
    
    kpath_super = KPath(struct_super, dimension=2, primitive_reduction=False)
    payload_super = kpath_super.find_kpath()
    verts_sbz = np.array(payload_super["verts"], dtype=np.float64)
    faces_sbz = payload_super["faces"]

    rec_super = 2.0 * np.pi * np.linalg.inv(real_super).T  # 

    # 3.  1  PBZ  9  (u, v)
    # (0,0)  Gamma(1,1)  Primitive K(-1,-1)  Primitive K'
    tiling_shifts = [
        (0, 0, "Central SBZ (\u0393)", "blue"),
        (1, 1, "Corner SBZ (K)", "crimson"),
        (-1, -1, "Corner SBZ (K')", "darkorchid"),
        (1, 0, "Edge SBZ (1,0)", "teal"),
        (0, 1, "Edge SBZ (0,1)", "teal"),
        (-1, 0, "Edge SBZ (-1,0)", "teal"),
        (0, -1, "Edge SBZ (0,-1)", "teal"),
        (1, -1, "Edge SBZ (1,-1)", "teal"),
        (-1, 1, "Edge SBZ (-1,1)", "teal")
    ]

    # 4.  9  SBZ 
    for u, v, name, color in tiling_shifts:
        center_pt = u * rec_super[0] + v * rec_super[1]
        shifted_verts = verts_sbz + center_pt

        edge_x, edge_y, edge_z = [], [], []
        for face in faces_sbz:
            for k in range(len(face)):
                p1 = shifted_verts[face[k]]
                p2 = shifted_verts[face[(k + 1) % len(face)]]
                edge_x.extend([p1[0], p2[0], None])
                edge_y.extend([p1[1], p2[1], None])
                edge_z.extend([p1[2], p2[2], None])

        fig.add_trace(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z, mode='lines',
            line=dict(color=color, width=3 if "Edge" in name else 4),
            name=name
        ))

    # 5.  M  SBZ 
    k_M = np.dot([0.5, 0.0, 0.0], rec_prim)
    fig.add_trace(go.Scatter3d(
        x=[k_M[0]], y=[k_M[1]], z=[k_M[2]],
        mode='markers+text',
        marker=dict(size=8, color='forestgreen', symbol='circle'),
        name="M Point",
        text="M (On Shared SBZ Boundary)",
        textposition="top center",
        textfont=dict(size=14, color='forestgreen')
    ))

    #  6.  (Orthographic View) + 1:1 
    axis_clean = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='')
    fig.update_layout(
        scene=dict(
            aspectmode='data',  #  1:1:1
            camera=dict(
                projection=dict(type='orthographic'),  # 
                eye=dict(x=0.0, y=0.0, z=2.5)           # 
            ),
            xaxis=axis_clean,
            yaxis=axis_clean,
            zaxis=axis_clean
        )
    )

    print("Rendering orthographic 9-SBZ full PBZ tiling...")
    fig.show()

# ==============================================================================
# --- MAIN ENTRY POINT ---
# ==============================================================================

if __name__ == "__main__":
#    test_print_kpath()
#    test_visualize_kpath()
#    test_custom_bandpath()    
#   test_graphene_kpath() 
#   test_visualize_si_bz()     
#    test_graphene_3x3_folding()
    test_visualize_sbz_tiling()                   
# ==============================================================================
# --- UNIT TESTS & COMMAND LINE INTERFACE (CLI) ---
# Execute this script directly to run the internal architecture tests or
# parse a specific POSCAR file.
# Usage: python structure_kpath.py [path_to_POSCAR]
# ==============================================================================
# ==============================================================================
# --- UNIT TESTS & CLI ---
# ==============================================================================
# if __name__ == "__main__":
#    import os
#    import argparse
#    import numpy as np
#    import json
#    try:
#        from structure import Structure
#    except ImportError:
#        import sys
#        core_dir = os.path.dirname(os.path.abspath(__file__))
#        if core_dir not in sys.path:
#            sys.path.insert(0, core_dir)
#        from structure import Structure
#
#    parser = argparse.ArgumentParser(description="K-Path Analyzer & JSON Exporter/Importer")
#    parser.add_argument("input_file", nargs="?", default=None,
#                        help="Path to POSCAR/structure file OR a previously exported .json file.")
#    parser.add_argument("--dim", type=int, choices=[1, 2, 3], default=3,
#                        help="Dimensionality of the crystal (1, 2, or 3). Default is 3.")
#    # []
#    parser.add_argument("--recalc", action="store_true",
#                        help="Force recalculation: Treat JSON input strictly as a pure structure container and re-run findkpath.")
#    args = parser.parse_args()
#
#    def run_demo(input_path=None, dim=3, recalc=False):
#        k_final = None
#
#        # ----------------------------------------------------------------------
#        # MODE A: Direct Deserialization (Input is JSON and NO --recalc flag)
#        # ----------------------------------------------------------------------
#        if input_path and input_path.lower().endswith('.json') and not recalc:
#            print(f"========== JSON IMPORT MODE ==========")
#            print(f"[1] Instantly restoring full KPath object from {input_path}...")
#            k_final = KPath.read_json(input_path)
#            print(f"  -> Restored Bravais Type: {getattr(k_final, 'extended_bravais_type', 'N/A')}")
#
#        # ----------------------------------------------------------------------
#        # MODE B & C: Calculation & Full Lifecycle Test
#        # ----------------------------------------------------------------------
#        else:
#            print(f"========== FULL LIFECYCLE / CALCULATION MODE ({dim}D) ==========")
#
#            # [ 1]
#            if input_path and os.path.exists(input_path):
#                if input_path.lower().endswith('.json') and recalc:
#                    #  JSON 
#                    print(f"\n[Step 1] Extracting pure atomic structure from JSON: {input_path}...")
#                    struct = KPath.read_structure_from_json(input_path)
#                else:
#                    #  POSCAR/CIF 
#                    print(f"\n[Step 1] Loading atomic structure from {input_path}...")
#                    struct = Structure.from_file(input_path)
#            else:
#                print(f"\n[Step 1] Constructing Internal {dim}D Test Case...")
#                if dim == 3:
#                    a = 5.43
#                    struct = Structure([[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]], ["Si", "Si"], [[0,0,0], [0.25, 0.25, 0.25]])
#                elif dim == 2:
#                    a = 2.46; c = 15.0
#                    struct = Structure([[a, 0, 0], [-a/2, a*np.sqrt(3)/2, 0], [0, 0, c]], ["C", "C"], [[0,0,0], [1/3, 2/3, 0]])
#                elif dim == 1:
#                    struct = Structure([[10, 0, 0], [0, 10, 0], [0, 0, 2.5]], ["C"], [[0,0,0]])
#
#            # [ 2] (findkpath)
#            print(f"\n[Step 2] Initializing {dim}D KPath Physics Engine (Running findkpath)...")
#            if dim == 3: k_init = KPath(struct)
#            elif dim == 2: k_init = KPath_2D(struct)
#            elif dim == 1: k_init = KPath_1D(struct)
#            if hasattr(k_init, 'print_kpath'):
#                k_init.print_kpath()
#
#            # [ 3]
#            k_init.write_primitive_poscar("POSCAR_TEST")
#            json_name = f"kpath_{dim}d_recalc.json" if recalc else f"kpath_{dim}d_test.json"
#            print(f"\n[Step 3] Exporting newly generated data to {json_name} ...")
#            if hasattr(k_init, 'export_json'):
#                k_init.export_json(json_name)
#
#            k_final = k_init
#
#        # ----------------------------------------------------------------------
#        # FINAL STEP: Universal Visualization Engine
#        # ----------------------------------------------------------------------
#        if k_final is not None:
#            print(f"\n[Final Step] Rendering 3D Interactive Visualization...")
#            if hasattr(k_final, 'visualize_kpath'):
#                k_final.visualize_kpath()
#        else:
#            print("\n[FATAL] Failed to generate or load KPath object.")
#
#    # Execute the unified workflow
#    run_demo(args.input_file, args.dim, args.recalc)
