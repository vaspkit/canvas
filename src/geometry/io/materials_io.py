# -*- coding: utf-8 -*-
# io_api.py - Unified I/O & WebGL Serialization Engine for Materials Science Data Structures

"""
io_api.py - Unified Materials Data Import, Export & WebGL Serialization Super-Facade.

Provides a centralized, multi-domain read(), write(), and to_unified_payload() API for:
1. Atomic Structure Objects (Structure - POSCAR, CIF, XYZ, QE, etc.)
2. Real-Space Volumetric Datasets (VolumetricData - CHGCAR, LOCPOT, Cube)
3. Reciprocal-Space Fermi Surface Objects (FermiSurfaceData - BXSF, FRMSF)
4. Materials Project API Online Fetching (read_mp)
5. Transparent Compressed File I/O (.gz, .bz2, .xz, .zip)
6. In-Memory Text / Web Upload Content Parsing (read_content)
"""

from __future__ import annotations

import base64
import bz2
from contextlib import contextmanager
import gzip
import io
import json
import lzma
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Generator, List, Optional, Tuple, Union
import zipfile

import numpy as np
# --- Core Physics & I/O Module Dependencies ---
try:
    from canvas.geometry.structures.model import Structure
except ImportError:
    Structure = None

try:
    from canvas.geometry.io.structure_reader import StructureReader
except ImportError:
    StructureReader = None

try:
    from canvas.geometry.io.structure_writer import StructureWriter
except ImportError:
    StructureWriter = None

try:
    from canvas.geometry.fields.volumetric_field import VolumetricData, VolumetricReader, VolumetricWriter
except ImportError:
    VolumetricData, VolumetricReader, VolumetricWriter = None, None, None

try:
    from canvas.geometry.fields.fermi_surface import FermiSurfaceData, FermiSurfaceReader, FermiSurfaceWriter
except ImportError:
    FermiSurfaceData, FermiSurfaceReader, FermiSurfaceWriter = None, None, None


# ==============================================================================
# 0. Transparent Compression & Helper Utilities
# ==============================================================================

COMPRESSION_EXTENSIONS = {
    ".gz": "gzip",
    ".bz2": "bz2",
    ".xz": "lzma",
    ".zip": "zip",
}


def strip_compression_suffix(filepath: Union[str, Path]) -> Tuple[Path, Optional[str]]:
    """
    Separates the inner target filename from any outer compression suffix.
    Example: 'Si.cif.gz' -> (Path('Si.cif'), 'gzip')
    """
    fp = Path(filepath)
    ext = fp.suffix.lower()
    if ext in COMPRESSION_EXTENSIONS:
        return fp.with_suffix(""), COMPRESSION_EXTENSIONS[ext]
    return fp, None


@contextmanager
def open_decompressed_path(
    filepath: Union[str, Path]
) -> Generator[Tuple[Path, Optional[str]], None, None]:
    """
    Transparently decompresses .gz, .bz2, .xz, and .zip files into a temporary file
    preserving the inner file extension for accurate downstream format inference.
    Automatically cleans up temporary artifacts on context exit.
    """
    fp = Path(filepath)
    real_path, comp_type = strip_compression_suffix(fp)

    if not comp_type:
        yield fp, None
        return

    suffix = real_path.suffix if real_path.suffix else ".txt"
    prefix = real_path.stem + "_" if real_path.name.upper().startswith(("CHG", "LOCPOT", "ELFCAR", "AECCAR", "PARCHG")) else "tmp"
    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        if comp_type == "gzip":
            with gzip.open(fp, "rb") as f_in, open(tmp_path, "wb") as f_out:
                f_out.write(f_in.read())
        elif comp_type == "bz2":
            with bz2.open(fp, "rb") as f_in, open(tmp_path, "wb") as f_out:
                f_out.write(f_in.read())
        elif comp_type == "lzma":
            with lzma.open(fp, "rb") as f_in, open(tmp_path, "wb") as f_out:
                f_out.write(f_in.read())
        elif comp_type == "zip":
            with zipfile.ZipFile(fp, "r") as zf:
                valid_members = [
                    name for name in zf.namelist()
                    if not name.startswith("__MACOSX") and not name.endswith("/") and not Path(name).name.startswith(".")
                ]
                if not valid_members:
                    raise ValueError(f"Zip archive contains no valid files: {fp}")
                tmp_path.write_bytes(zf.read(valid_members[0]))

        yield tmp_path, comp_type
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass

# Common system or editor temporary wrapper extensions to strip during format detection
IGNORED_WRAPPER_EXTENSIONS = {
    ".textclipping", ".txt", ".bak", ".tmp", ".dat"
}

def resolve_real_filename(filepath: Union[str, Path]) -> Tuple[Path, str]:
    fp, _ = strip_compression_suffix(filepath)
    while fp.suffix.lower() in IGNORED_WRAPPER_EXTENSIONS and len(fp.suffixes) > 1:
        fp = fp.with_suffix("")
    return fp, fp.suffix.lower()
    

def auto_subscript_chemical_formulas(text: str) -> str:
    """
    Converts trailing numbers in chemical formulas to Unicode subscripts using ASCII escapes.
    Guarantees 100% source file encoding stability across platforms.
    """
    if not text:
        return text

    def replace_numbers(match):
        element = match.group(1)
        numbers = match.group(2)
        subscript_map = str.maketrans("0123456789", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")
        return element + numbers.translate(subscript_map)

    return re.sub(r'([A-Z][a-z]*)(\d+)', replace_numbers, text)


def clean_numpy_types(obj: Any) -> Any:
    """
    Recursively converts NumPy scalar and array types into standard Python types
    to guarantee 100% JSON serialization compatibility for RESTful responses.
    """
    if isinstance(obj, dict):
        return {k: clean_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_numpy_types(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, np.generic)):
        return obj.item()
    return obj


def serialize_structure(struct: Any) -> Dict[str, Any]:
    """
    Serializes a Python Structure domain instance into a standardized, JSON-compatible dictionary.
    Exposes complete physical metadata including space group, volume, density, and coordinates.
    """
    data = struct.to_dict() if hasattr(struct, "to_dict") else {}
    selected_mask = []
    if hasattr(struct, 'selected_atoms'):
        selected_mask = [bool(x) for x in struct.selected_atoms]
    elif hasattr(struct, '_selected_atoms'):
        selected_mask = [bool(x) for x in struct._selected_atoms]
    else:
        selected_mask = [False] * int(getattr(struct, "num_atoms", 0))

    species_list = [str(s) for s in getattr(struct, "atomic_species", getattr(struct, "species", []))]
    frac_list = struct.frac_coords.tolist() if hasattr(struct, 'frac_coords') and struct.frac_coords is not None else []
    cart_list = struct.cart_coords.tolist() if hasattr(struct, 'cart_coords') and struct.cart_coords is not None else []
    lattice_list = struct.lattice_vectors.tolist() if hasattr(struct, 'lattice_vectors') and struct.lattice_vectors is not None else []

    data.update(
        {
            "elements": species_list,
            "atomic_species": species_list,
            "fractional_positions": frac_list,
            "frac_coords": frac_list,
            "cartesian_positions": cart_list,
            "positions": cart_list,
            "cart_coords": cart_list,
            "lattice_vectors": lattice_list,
            "cell": lattice_list,
            "formula": auto_subscript_chemical_formulas(str(getattr(struct, "formula", ""))),
            "num_atoms": int(getattr(struct, "num_atoms", len(species_list))),
            "dimension": int(getattr(struct, "dimension", 3)),
            "is_crystal": bool(getattr(struct, "is_crystal", True)),
            "volume": float(struct.volume) if hasattr(struct, "volume") else 0.0,
            "density": float(struct.density()) if hasattr(struct, "density") and callable(struct.density) else (float(getattr(struct, "density", 0.0))),
            "spacegroup": struct.get_spacegroup_info() if hasattr(struct, "get_spacegroup_info") else None,
            "vacuum_axes": [bool(x) for x in getattr(struct, "vacuum_axes", [False, False, False])],
            "selected_atoms": selected_mask,
        }
    )
    return clean_numpy_types(data)


def deserialize_structure(data: Dict[str, Any]) -> Any:
    """
    Deserializes a JSON dictionary payload back into a Python Structure domain object.
    """
    if Structure is None:
        raise ImportError("Structure class is not available for deserialization.")

    struct = None
    if hasattr(Structure, 'from_dict'):
        try:
            struct = Structure.from_dict(data)
        except Exception:
            if 'pbc' in data or 'io_metadata' in data:
                raise
            pass
    if struct is None:
        lattice = data.get("lattice_vectors") or data.get("cell") or np.eye(3)
        species = data.get("elements") or data.get("symbols") or data.get("atomic_species") or []
        frac_coords = data.get("fractional_positions") or data.get("frac_coords")
        cart_coords = data.get("positions") or data.get("cartesian_positions") or data.get("cart_coords")
        comment = data.get("comment", "Generated by ATOMKIT")
        struct = Structure(
            lattice=lattice,
            species=species,
            coords=frac_coords if frac_coords is not None else cart_coords,
            coords_are_cartesian=(frac_coords is None),
            comment=comment,
        )
    selected_atoms_raw = data.get("selected_atoms")
    if selected_atoms_raw and len(selected_atoms_raw) == struct.num_atoms:
        struct._selected_atoms = np.array(selected_atoms_raw, dtype=bool)
    return struct


# ==============================================================================
# 1. Unified Payload Adapter (WebGL JSON Serializer Engine)
# ==============================================================================

class UnifiedPayloadAdapter:
    """
    Adapter facade converting materials objects into WebGL-compatible JSON payloads.
    
    Converts domain-specific physics containers (Structure, VolumetricData, FermiSurfaceData) 
    into a standardized JSON schema tailored for 3D web graphics pipelines (e.g., Three.js).
    """

    @classmethod
    def to_unified_payload(cls, data_obj: Any) -> Dict[str, Any]:
        """
        Main conversion router inspecting object attributes and returning 
        the unified JSON response dictionary.
        """
        if cls._is_structure_object(data_obj):
            return cls._serialize_structure(data_obj)
        elif cls._is_volumetric_object(data_obj):
            return cls._serialize_volumetric(data_obj)
        elif cls._is_fermi_surface_object(data_obj):
            return cls._serialize_fermi_surface(data_obj)
        else:
            raise TypeError(
                f"Unsupported input object type: '{type(data_obj).__name__}'. "
                f"Expected Structure, VolumetricData, or FermiSurfaceData."
            )

    @staticmethod
    def _is_structure_object(obj: Any) -> bool:
        """Checks if object conforms to atomic structure interface."""
        has_coords = hasattr(obj, "cart_coords") or hasattr(obj, "atomic_coords")
        has_species = hasattr(obj, "atomic_species") or hasattr(obj, "species")
        return has_coords and has_species

    @staticmethod
    def _is_volumetric_object(obj: Any) -> bool:
        """Checks if object conforms to 3D real-space field interface."""
        return hasattr(obj, "data") and (hasattr(obj, "structure") or hasattr(obj, "cell"))

    @staticmethod
    def _is_fermi_surface_object(obj: Any) -> bool:
        """Checks if object conforms to reciprocal-space band/surface interface."""
        return hasattr(obj, "bands_energy") and hasattr(obj, "reciprocal_lattice")

    @classmethod
    def _serialize_structure(cls, struct: Any) -> Dict[str, Any]:
        """Serializes pure 3D crystal/molecular structure data (e.g., POSCAR)."""
        lattice_arr = getattr(struct, "lattice_vectors", getattr(struct, "lattice", np.eye(3)))
        lattice = np.asarray(lattice_arr, dtype=np.float64).tolist()

        if hasattr(struct, "atomic_species") and struct.atomic_species is not None:
            species = list(struct.atomic_species)
        elif hasattr(struct, "species") and struct.species is not None:
            species = list(struct.species)
        else:
            species = []

        cart_coords = np.asarray(struct.cart_coords, dtype=np.float64).tolist()

        frac_coords = (
            np.asarray(struct.frac_coords, dtype=np.float64).tolist()
            if hasattr(struct, "frac_coords") and struct.frac_coords is not None
            else []
        )
        fixed_atoms = (
            np.asarray(struct.fixed_atoms).tolist()
            if hasattr(struct, "fixed_atoms") and struct.fixed_atoms is not None
            else None
        )

        flat_serialized = serialize_structure(struct)

        return {
            "data_type": "structure",
            "metadata": {
                "num_atoms": len(species),
                "formula": flat_serialized.get("formula", getattr(struct, "formula", "")),
                "dimension": getattr(struct, "dimension", 3),
                "volume": flat_serialized.get("volume", 0.0),
                "density": flat_serialized.get("density", 0.0),
                "spacegroup": flat_serialized.get("spacegroup"),
            },
            "geometry": {
                "lattice": lattice,
            },
            "structure": {
                "species": species,
                "cart_coords": cart_coords,
                "frac_coords": frac_coords,
                "fixed_atoms": fixed_atoms,
            },
            "payload": None,
            "raw_structure_data": flat_serialized,
        }

    @classmethod
    def _serialize_volumetric(cls, vol: Any) -> Dict[str, Any]:
        """Serializes 3D real-space scalar fields (e.g., CHGCAR, LOCPOT)."""
        nested_struct = (
            cls._serialize_structure(vol.structure)["structure"]
            if hasattr(vol, "structure") and vol.structure is not None
            else None
        )

        if hasattr(vol, "structure") and vol.structure is not None:
            struct_obj = vol.structure
            lattice_arr = getattr(struct_obj, "lattice_vectors", getattr(struct_obj, "lattice", np.eye(3)))
        else:
            lattice_arr = getattr(vol, "cell", np.eye(3))

        lattice = np.asarray(lattice_arr, dtype=np.float64).tolist()
        origin = np.asarray(getattr(vol, "origin", np.zeros(3)), dtype=np.float64).tolist()

        grid_data = np.ascontiguousarray(vol.data, dtype=np.float32)
        data_b64 = base64.b64encode(grid_data.tobytes()).decode("utf-8")

        field_type = getattr(vol, "data_type", "charge")
        return {
            "data_type": "volumetric",
            "metadata": {
                "field_type": field_type,
                "grid_shape": list(vol.data.shape),
                "unit": "e/A^3" if field_type == "charge" else "eV",
                "min_val": float(vol.data.min()),
                "max_val": float(vol.data.max()),
                "mean_val": float(vol.data.mean()),
            },
            "geometry": {
                "lattice": lattice,
                "origin": origin,
            },
            "structure": nested_struct,
            "payload": {
                "grid_shape": list(vol.data.shape),
                "data_b64": data_b64,
            },
        }

    @classmethod
    def _serialize_fermi_surface(cls, fs: Any) -> Dict[str, Any]:
        """Serializes k-space Fermi surface band structure datasets (.bxsf / .frmsf)."""
        recip_lat = np.asarray(fs.reciprocal_lattice, dtype=np.float64).tolist()

        bands_data = np.ascontiguousarray(fs.bands_energy, dtype=np.float32)
        bands_b64 = base64.b64encode(bands_data.tobytes()).decode("utf-8")

        return {
            "data_type": "fermi_surface",
            "metadata": {
                "fermi_energy": float(fs.fermi_energy),
                "num_bands": int(getattr(fs, "num_bands", fs.bands_energy.shape[0])),
                "k_grid": list(fs.k_grid),
                "unit": "eV",
            },
            "geometry": {
                "reciprocal_lattice": recip_lat,
            },
            "structure": None,
            "payload": {
                "k_grid": list(fs.k_grid),
                "bands_b64": bands_b64,
            },
        }


# ==============================================================================
# 2. Unified Reader Engine (Import Super-Facade)
# ==============================================================================


from .materials_project import (
    download_mp as download_mp,
    format_mp_results as format_mp_results,
    list_mp_by_formula as list_mp_by_formula,
    read_mp_by_formula as read_mp_by_formula,
    read_mp_by_ids as read_mp_by_ids,
    search_mp as search_mp,
)


class UnifiedReader:
    """
    Super-Facade reader engine dispatching input files to StructureReader, 
    VolumetricReader, or FermiSurfaceReader based on explicit domain flags, 
    format indicators, or smart two-stage header sniffing.
    Seamlessly handles compressed files (.gz, .bz2, .xz, .zip) and Materials Project API queries.
    """

    download_mp = staticmethod(download_mp)
    list_mp_by_formula = staticmethod(list_mp_by_formula)
    read_mp_by_formula = staticmethod(read_mp_by_formula)
    read_mp_by_ids = staticmethod(read_mp_by_ids)
    search_mp = staticmethod(search_mp)
    
    @classmethod
    def detect_data_type(
        cls, filepath: Union[str, Path], fmt: Optional[str] = None, filename: Optional[str] = None
    ) -> str:
        """
        Hierarchical data domain classifier:
        Level 1: Explicit format parameter override.
        Level 2: Target filename suffix mapping (structure vs. volumetric vs. fermi).
        Level 3: Exact filename keyword identification (e.g., POSCAR, CHGCAR).
        Level 4: Signature-based file header inspection for ambiguous files.
        """
        # Level 1: Explicit format override
        if fmt:
            fmt_lower = fmt.lower()
            from canvas.geometry.io.volumetric.capabilities import ALIASES as FIELD_ALIASES, FORMATS as FIELD_FORMATS
            if fmt_lower in FIELD_ALIASES and FIELD_ALIASES[fmt_lower] in FIELD_FORMATS:
                return 'volumetric'
            from canvas.geometry.io.interchange import READ_FORMATS, ALIASES
            if ALIASES.get(fmt_lower, fmt_lower) in READ_FORMATS:
                return "structure"
            if fmt_lower in ["bxsf", "frmsf", "frm"]:
                return "fermi"
            if fmt_lower in ["cube", "cub", "den_fmt", "chdiff", "chgcar", "locpot", "elfcar", "volumetric"]:
                return "volumetric"
            if fmt_lower in [
                "vasp", "cif", "xyz", "pdb", "qe", "cp2k", "abacus",
                "siesta", "gulp", "gaussian", "structure"
            ]:
                return "structure"

        # Field content takes priority over overlapping structure suffixes.
        from canvas.geometry.io.volumetric.api import detect_format
        with open_decompressed_path(filepath) as (field_path, _):
            if detect_format(field_path) is not None:
                return 'volumetric'

        # Resolve primary filename and strip auxiliary wrapper extensions
        target_name = (filename or Path(filepath).name).strip()
        name_upper = target_name.upper()
        ext_lower = Path(target_name).suffix.lower()
        from canvas.geometry.io.interchange import SUFFIXES
        if ext_lower in SUFFIXES or name_upper.startswith('XDATCAR') or name_upper == 'GEOMETRY.IN':
            return "structure"

        # Level 2: Extension-first evaluation
        # Atomic structure file extensions
        if ext_lower in [
            ".cif", ".xyz", ".extxyz", ".pdb", ".vasp", ".stru",
            ".cell", ".xsf", ".in", ".pwi", ".pwo", ".inp",
            ".gjf", ".com", ".log", ".out", ".struct"
        ]:
            return "structure"

        # Volumetric scalar field extensions
        if ext_lower in [".cube", ".cub", ".den_fmt", ".chdiff"]:
            return "volumetric"

        # Reciprocal-space Fermi surface extensions
        if ext_lower in [".bxsf", ".frmsf", ".frm"]:
            return "fermi"

        # Level 3: Canonical calculation filename keywords without standard extensions
        if any(name_upper.startswith(kw) for kw in ["POSCAR", "CONTCAR", "STRU"]):
            return "structure"
        if any(name_upper.startswith(kw) for kw in ["CHGCAR", "LOCPOT", "ELFCAR", "PARCHG", "AECCAR"]):
            return "volumetric"
        if "FERMISURFACE" in name_upper:
            return "fermi"

        # Level 4: Conservative content sniffing for unrecognized or suffixless files
        try:
            with open_decompressed_path(filepath) as (decomp_path, _):
                with open(decomp_path, "r", encoding="utf-8", errors="ignore") as f:
                    header_lines = [f.readline().strip() for _ in range(40)]
                    header_text = "\n".join(header_lines).upper()

                    # Fermi surface signature tokens
                    if any(sig in header_text for sig in ["BEGIN_INFO", "BEGIN_BLOCK_BANDGRID_3D"]):
                        return "fermi"

                    # Volumetric field signature tokens
                    if any(sig in header_text for sig in ["BEGIN_DATAGRID_3D", "DATAGRID_3D"]):
                        return "volumetric"

                    # Crystallographic Information File (CIF) tokens
                    if "DATA_" in header_text or "_CELL_LENGTH_A" in header_text or "_ATOM_SITE_" in header_text:
                        return "structure"

                    # Protein Data Bank (PDB) tokens
                    if header_text.startswith("HEADER") or header_text.startswith("CRYST1") or "ATOM  " in header_text:
                        return "structure"

                    # Quantum simulation input cards (ABACUS / QE / CP2K)
                    if any(sig in header_text for sig in ["ATOMIC_POSITIONS", "&CONTROL", "&CELL"]):
                        return "structure"
        except Exception:
            pass

        # Default fallback domain
        return "structure"

    @classmethod
    def read_mp(
        cls,
        identifier: str,
        api_key: Optional[str] = None,
        experimental_only: bool = False,
        **kwargs: Any
    ) -> Any:
        """
        Directly queries and retrieves a crystal structure from the Materials Project API.
        """
        if StructureReader is None:
            raise ImportError("StructureReader component is not available.")
        if Structure is None:
            raise ImportError("Structure class is not available.")

        return StructureReader.from_mp(
            identifier=identifier,
            structure_class=Structure,
            api_key=api_key,
            experimental_only=experimental_only,
            **kwargs
        )

    @classmethod
    def read_content(
        cls,
        content: str,
        filename: Optional[str] = "structure.txt",
        data_type: Optional[str] = None,
        fmt: Optional[str] = None,
        **kwargs: Any
    ) -> Any:
        """
        Parses raw text content directly from memory (e.g. browser drag & drop file uploads).
        """
        if not content or not content.strip():
            raise ValueError("Uploaded file content is empty.")

        resolved_name = filename or "structure.txt"
        
        real_fp, real_suffix = resolve_real_filename(resolved_name)
        suffix = real_suffix if real_suffix else (Path(resolved_name).suffix or ".txt")
        prefix = f"{real_fp.stem}_"

        with tempfile.NamedTemporaryFile(
            mode="w", prefix=prefix, suffix=suffix, delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            return cls.read(
                tmp_path,
                data_type=data_type,
                fmt=fmt,
                original_filename_for_inference=real_fp.name, 
                **kwargs
            )
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    @classmethod
    def read(
        cls,
        filepath: Union[str, Path],
        data_type: Optional[str] = None,
        fmt: Optional[str] = None,
        **kwargs: Any
    ) -> Any:
        """
        Universal reading entry point for importing materials science data.
        Transparently decompresses archives (.gz, .bz2, .xz, .zip) and routes
        to StructureReader, VolumetricReader, FermiSurfaceReader, or Materials Project.
        """
        # 1. Prioritize routing to Materials Project
        is_mp_id = (
            isinstance(filepath, str)
            and filepath.lower().startswith(("mp-", "mvc-"))
            and not Path(filepath).exists()
        )
        if kwargs.get("source") == "mp" or is_mp_id:
            mp_kwargs = kwargs.copy()
            mp_kwargs.pop("source", None)
            return cls.read_mp(
                identifier=str(filepath),
                api_key=mp_kwargs.pop("api_key", None),
                experimental_only=mp_kwargs.pop("experimental_only", False),
                **mp_kwargs
            )

        # 2. Validate local file existence
        fp = Path(filepath).expanduser().resolve()
        if not fp.exists():
            raise FileNotFoundError(f"Target file not found: {fp}")

        # 3. Archive decompression and filename inference
        with open_decompressed_path(fp) as (decomp_path, comp_type):
            if comp_type:
                uncompressed_fp, _ = strip_compression_suffix(fp)
                inference_name = uncompressed_fp.name
            else:
                inference_name = fp.name

            # Allow explicit override of the inferred filename via kwargs
            inference_name = kwargs.pop("original_filename_for_inference", inference_name)

            # Infer data type based on the decompressed target path/name
            domain = (
                data_type.lower()
                if data_type
                else cls.detect_data_type(decomp_path, fmt=fmt, filename=inference_name)
            )

            if (not fmt or fmt.lower() == "grd") and Path(inference_name).suffix.lower() == ".grd":
                from canvas.geometry.fields.spin_texture_grd import spin_grid_dimension
                with open(decomp_path, encoding="utf-8") as grid:
                    dimensions = spin_grid_dimension(grid.read(8192))
                if dimensions == 3:
                    return FermiSurfaceReader.from_file(decomp_path, fmt="grd")
                from canvas.geometry.fields.grid_surface import GridSurfaceReader
                return GridSurfaceReader.from_file(decomp_path, structure=kwargs.get("structure"))

            if domain in ('volumetric','volume','density','field','chgcar'):
                if VolumetricData is None:
                    raise ImportError("Required volumetric parser is not available.")
                from canvas.geometry.io.volumetric.api import read_field
                options = {k: kwargs[k] for k in ('quantity','unit','channel','structure','kind') if k in kwargs}
                dataset = read_field(decomp_path, format=fmt, **options)
                dataset.provenance.update(filename=str(fp), original_filename=inference_name)
                if comp_type:
                    dataset.provenance["compression"] = comp_type
                return VolumetricData.from_dataset(dataset)

            # 4. Reader registry and dispatch mapping aligned with Reader signatures
            registry = {
                ("structure", "struct"): (
                    StructureReader,
                    lambda r, p: r.from_file(
                        str(p),
                        format=fmt,
                        original_filename_for_inference=inference_name,
                        **kwargs
                    ),
                ),
                ("volumetric", "volume", "density", "field", "chgcar"): (
                    VolumetricReader,
                    lambda r, p: r.from_file(
                        str(p),
                        fmt=fmt,
                        suppress_warnings=kwargs.get("suppress_warnings", False),
                    ),
                ),
                ("fermi", "fermi_surface", "bxsf", "frmsf"): (
                    FermiSurfaceReader,
                    lambda r, p: r.from_file(
                        str(p),
                        fmt=fmt,
                    ),
                ),
            }

            for aliases, (reader_cls, parse_fn) in registry.items():
                if domain in aliases:
                    if reader_cls is None:
                        raise ImportError(
                            f"Required parser for '{domain}' is not available "
                            "or an optional dependency is missing."
                        )
                    return parse_fn(reader_cls, decomp_path)

            raise ValueError(
                f"Unsupported or unrecognized data domain: '{domain}'. "
                f"Available domains: ['structure', 'volumetric', 'fermi']."
            )

    @classmethod
    def get_supported_formats(
        cls, domain: Optional[str] = None
    ) -> Union[Dict[str, List[Dict[str, str]]], List[Dict[str, str]]]:
        """Returns supported import formats formatted for frontend dropdown menus."""
        import_map = {
            "structure": StructureReader.get_supported_formats() if StructureReader else [],
            "volumetric": VolumetricReader.get_supported_formats() if VolumetricReader else [],
            "fermi": FermiSurfaceReader.get_supported_formats() if FermiSurfaceReader else [],
        }

        def _to_dropdown_options(fmt_list: List[str]) -> List[Dict[str, str]]:
            return [
                {"label": fmt.upper() if len(fmt) <= 4 else fmt.capitalize(), "value": fmt}
                for fmt in sorted(list(set(fmt_list)))
            ]

        res = {dom: _to_dropdown_options(fmts) for dom, fmts in import_map.items()}
        if domain:
            return res.get(domain.lower(), [])
        return res


# ==============================================================================
# 3. Unified Writer Engine (Export Super-Facade)
# ==============================================================================

class UnifiedWriter:
    """
    Super-Facade writer engine dispatching data objects to corresponding domain writers.
    Transparently supports writing into compressed archive streams (.gz, .bz2, .xz, .zip).
    """

    @classmethod
    def write(
        cls,
        obj: Any,
        filename: Union[str, Path, io.StringIO, io.BytesIO],
        fmt: Optional[str] = None,
        data_type: Optional[str] = None,
        **kwargs: Any
    ) -> None:
        """
        Universal export interface writing materials data structures to disk, memory,
        or transparently compressed files.
        """
        target_fmt = fmt or kwargs.get("format")

        # Resolve compression requirements if filename is a path
        comp_type = None
        target_path: Optional[Path] = None
        if isinstance(filename, (str, Path)):
            target_path = Path(filename)
            _, comp_type = strip_compression_suffix(target_path)
            if not comp_type and "compress" in kwargs:
                comp_type = kwargs.pop("compress")

        # Automatic Domain Resolution
        if data_type:
            domain = data_type.lower()
        else:
            if Structure is not None and isinstance(obj, Structure):
                domain = "structure"
            elif VolumetricData is not None and isinstance(obj, VolumetricData):
                domain = "volumetric"
            elif FermiSurfaceData is not None and isinstance(obj, FermiSurfaceData):
                domain = "fermi"
            else:
                if hasattr(obj, "lattice_vectors") and hasattr(obj, "frac_coords"):
                    domain = "structure"
                elif hasattr(obj, "charge_density") or hasattr(obj, "data_type"):
                    domain = "volumetric"
                elif hasattr(obj, "bands_energy") or hasattr(obj, "reciprocal_lattice"):
                    domain = "fermi"
                else:
                    raise TypeError(f"Cannot identify domain for object type: {type(obj)}")

        # Dispatch write execution (in-memory buffer if compression requested)
        if comp_type:
            mem_buf = io.StringIO()
            cls._dispatch_write(obj, mem_buf, domain=domain, fmt=target_fmt, **kwargs)
            encoded_bytes = mem_buf.getvalue().encode("utf-8")

            if target_path:
                if comp_type == "gzip":
                    with gzip.open(target_path, "wb") as f_out:
                        f_out.write(encoded_bytes)
                elif comp_type == "bz2":
                    with bz2.open(target_path, "wb") as f_out:
                        f_out.write(encoded_bytes)
                elif comp_type == "lzma":
                    with lzma.open(target_path, "wb") as f_out:
                        f_out.write(encoded_bytes)
                elif comp_type == "zip":
                    inner_name, _ = strip_compression_suffix(target_path)
                    with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr(inner_name.name, encoded_bytes)
                else:
                    raise ValueError(f"Unsupported compression method: '{comp_type}'")
            return

        cls._dispatch_write(obj, filename, domain=domain, fmt=target_fmt, **kwargs)

    @classmethod
    def _dispatch_write(
        cls,
        obj: Any,
        filename: Union[str, Path, io.StringIO, io.BytesIO],
        domain: str,
        fmt: Optional[str] = None,
        **kwargs: Any
    ) -> None:
        """Internal dispatcher invoking domain-specific writers."""
        if domain in ["structure", "struct"]:
            if StructureWriter is None:
                raise ImportError("StructureWriter component is not available.")
            writer = StructureWriter(obj)
            writer.write(filename, format=fmt, **kwargs)

        elif domain in ["volumetric", "volume", "density", "field"]:
            if VolumetricWriter is None:
                raise ImportError("VolumetricWriter component is not available.")
            writer = VolumetricWriter(obj)
            if isinstance(filename, (str, Path)):
                writer.to_file(str(filename), fmt=fmt, **kwargs)
            elif hasattr(filename, "write"):
                content = writer.to_string(fmt=fmt or "cube", target=kwargs.get("target", "charge"))
                filename.write(content)

        elif domain in ["fermi", "fermi_surface", "bxsf", "frmsf"]:
            if FermiSurfaceWriter is None:
                raise ImportError("FermiSurfaceWriter component is not available.")
            writer = FermiSurfaceWriter(obj)
            if isinstance(filename, (str, Path)):
                writer.to_file(Path(filename), fmt=fmt, **kwargs)
            elif hasattr(filename, "write"):
                content = writer.to_string(fmt=fmt or "bxsf", color_field=kwargs.get("color_field"))
                filename.write(content)

        else:
            raise ValueError(f"Unsupported data domain for write operation: '{domain}'")

    @classmethod
    def get_supported_formats(
        cls, domain: Optional[str] = None
    ) -> Union[Dict[str, List[Dict[str, str]]], List[Dict[str, str]]]:
        """Returns supported export formats formatted for frontend dropdown menus."""
        export_map = {
            "structure": list(StructureWriter.get_supported_formats().keys()) if StructureWriter else [],
            "volumetric": VolumetricWriter.get_supported_export_formats() if VolumetricWriter else [],
            "fermi": FermiSurfaceWriter.get_supported_export_formats() if FermiSurfaceWriter else [],
        }

        def _to_dropdown_options(fmt_list: List[str]) -> List[Dict[str, str]]:
            return [
                {"label": fmt.upper() if len(fmt) <= 4 else fmt.capitalize(), "value": fmt}
                for fmt in sorted(list(set(fmt_list)))
            ]

        res = {dom: _to_dropdown_options(fmts) for dom, fmts in export_map.items()}
        if domain:
            return res.get(domain.lower(), [])
        return res


# ==============================================================================
# 4. Top-Level Functional API Shortcuts
# ==============================================================================

def read(
    filepath: Union[str, Path],
    data_type: Optional[str] = None,
    fmt: Optional[str] = None,
    **kwargs: Any
) -> Any:
    """Unified read function for importing any materials data file or compressed archive."""
    return UnifiedReader.read(filepath, data_type=data_type, fmt=fmt, **kwargs)


def read_content(
    content: str,
    filename: Optional[str] = "structure.txt",
    data_type: Optional[str] = None,
    fmt: Optional[str] = None,
    **kwargs: Any
) -> Any:
    """Unified read function for in-memory string content uploads."""
    return UnifiedReader.read_content(content, filename=filename, data_type=data_type, fmt=fmt, **kwargs)


def read_mp(
    identifier: str,
    api_key: Optional[str] = None,
    experimental_only: bool = False,
    **kwargs: Any
) -> Any:
    """Unified read function for Materials Project crystal structures."""
    return UnifiedReader.read_mp(
        identifier=identifier,
        api_key=api_key,
        experimental_only=experimental_only,
        **kwargs
    )


def write(
    obj: Any,
    filename: Union[str, Path, io.StringIO, io.BytesIO],
    fmt: Optional[str] = None,
    data_type: Optional[str] = None,
    **kwargs: Any
) -> None:
    """Unified write function for exporting materials data objects to file or memory."""
    UnifiedWriter.write(obj, filename, fmt=fmt, data_type=data_type, **kwargs)


def to_unified_payload(data_obj: Any) -> Dict[str, Any]:
    """Top-level function converting parsed materials containers into WebGL JSON payloads."""
    return UnifiedPayloadAdapter.to_unified_payload(data_obj)


def get_supported_import_formats(
    domain: Optional[str] = None
) -> Union[Dict[str, List[Dict[str, str]]], List[Dict[str, str]]]:
    """Top-level shortcut fetching supported import formats."""
    return UnifiedReader.get_supported_formats(domain=domain)


def get_supported_export_formats(
    domain: Optional[str] = None
) -> Union[Dict[str, List[Dict[str, str]]], List[Dict[str, str]]]:
    """Top-level shortcut fetching supported export formats."""
    return UnifiedWriter.get_supported_formats(domain=domain)


def get_unified_format_metadata() -> Dict[str, Dict[str, str]]:
    """
    Dynamically scan supported formats across all domain readers and map them
    with FORMAT_METADATA into categorized UI metadata.

    Assigns a 'category' attribute ('Atomic Structure', 'Volumetric Field',
    or 'Fermi Surface') to each format to enable frontend grouped rendering
    (e.g., HTML <optgroup> separators).

    Returns:
        Dict[str, Dict[str, str]]: Dictionary mapping format keys to display
        metadata dictionaries containing 'name', 'ext', and 'category'.
    """
    from canvas.geometry.io.formats import FORMAT_METADATA

    combined_metadata: Dict[str, Dict[str, str]] = {}

    # 1. Base atomic structure domain presets derived from FORMAT_METADATA
    struct_keys = set(StructureReader.get_supported_formats()) if StructureReader else set()
    for key, meta in FORMAT_METADATA.items():
        canonical = StructureReader._format_aliases.get(key, key) if StructureReader else key
        if canonical not in struct_keys:
            continue
        combined_metadata[key] = {
            "name": meta.get("name", key.upper()),
            "ext": meta.get("ext", f".{key}"),
            "category": "Atomic Structure",
        }

    # 2. Volumetric real-space scalar field presets
    volumetric_presets = {
        "chgcar": {"name": "VASP CHGCAR", "ext": "CHGCAR", "category": "Volumetric Field"},
        "locpot": {"name": "VASP LOCPOT", "ext": "LOCPOT", "category": "Volumetric Field"},
        "elfcar": {"name": "VASP ELFCAR", "ext": "ELFCAR", "category": "Volumetric Field"},
        "cube": {"name": "Gaussian Cube", "ext": ".cube", "category": "Volumetric Field"},
        "den_fmt": {"name": "CASTEP Density", "ext": ".den_fmt", "category": "Volumetric Field"},
    }
    combined_metadata.update(volumetric_presets)

    # 3. Reciprocal-space Fermi surface presets
    fermi_presets = {
        "bxsf": {"name": "XCrySDen Fermi Surface", "ext": ".bxsf", "category": "Fermi Surface"},
        "frmsf": {"name": "FermiSurfer Surface", "ext": ".frmsf", "category": "Fermi Surface"},
        "frm": {"name": "FermiSurfer FRM", "ext": ".frm", "category": "Fermi Surface"},
    }
    combined_metadata.update(fermi_presets)

    # 4. Dynamically scan underlying domain readers and backfill unconfigured formats
    vol_keys = set(VolumetricReader.get_supported_formats()) if VolumetricReader else set()
    fermi_keys = set(FermiSurfaceReader.get_supported_formats()) if FermiSurfaceReader else set()

    # Backfill missing atomic structure formats
    for fmt in sorted(struct_keys):
        fmt_key = fmt.lower()
        if fmt_key not in combined_metadata:
            ext = "CONTCAR" if fmt_key == "contcar" else f".{fmt_key}"
            combined_metadata[fmt_key] = {
                "name": fmt_key.upper(),
                "ext": ext,
                "category": "Atomic Structure",
            }

    # Backfill missing volumetric field formats
    for fmt in sorted(vol_keys):
        fmt_key = fmt.lower()
        if fmt_key not in combined_metadata:
            combined_metadata[fmt_key] = {
                "name": fmt_key.upper(),
                "ext": f".{fmt_key}",
                "category": "Volumetric Field",
            }

    # Backfill missing Fermi surface formats
    for fmt in sorted(fermi_keys):
        fmt_key = fmt.lower()
        if fmt_key not in combined_metadata:
            combined_metadata[fmt_key] = {
                "name": fmt_key.upper(),
                "ext": f".{fmt_key}",
                "category": "Fermi Surface",
            }

    from .capabilities import capability, EXTENSIONS
    for key, meta in combined_metadata.items():
        canonical = StructureReader._format_aliases.get(key, key) if StructureReader else key
        if meta['category'] == 'Atomic Structure' and canonical in struct_keys:
            meta.update(capability(canonical))
            meta['ext'] = EXTENSIONS.get(canonical, meta['ext'])
    return combined_metadata


def demo_get_supported_formats():
    print("=" * 70)
    print("        ATOMKIT Materials I/O - Supported Formats Demo")
    print("=" * 70)

    # --------------------------------------------------------------------------
    # 1. Top-Level API Functions (Used for Frontend Dropdown Metadata)
    # --------------------------------------------------------------------------
    print("\n[1] Calling io_api.get_supported_import_formats():")
    import_options = get_supported_import_formats()
    for domain, options in import_options.items():
        print(f"\n  * Domain [{domain.upper()}] Supported Import Formats ({len(options)} total):")
        for opt in options:
            print(f"    - Value: {opt['value']:<12s} | Label: {opt['label']}")

    print("\n" + "-" * 70)

    print("\n[2] Calling io_api.get_supported_export_formats(domain='structure'):")
    export_options = get_supported_export_formats(domain="structure")
    print(f"  * [STRUCTURE] Domain Supported Export Formats ({len(export_options)} total):")
    for opt in export_options:
        print(f"    - Value: {opt['value']:<12s} | Label: {opt['label']}")

    # --------------------------------------------------------------------------
    # 2. Direct Call to Core Reader / Writer Class Methods
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("\n[3] Calling StructureReader.get_supported_formats() directly:")
    reader_formats = StructureReader.get_supported_formats()
    print(f"  * Registered Import Format Keys ({len(reader_formats)} total):")
    print("   ", reader_formats)

    print("\n[4] Calling StructureWriter.get_supported_formats() directly:")
    writer_formats = StructureWriter.get_supported_formats()
    print(f"  * Registered Export Formats & Coordinate Preferences ({len(writer_formats)} total):")
    for fmt_key, coord_modes in writer_formats.items():
        print(f"    - {fmt_key:<12s} : {coord_modes}")

    print("\n" + "=" * 70)

def convert_si_datasets(base_dir="."):
    # Base directory containing the Si input files
    base_dir = Path(base_dir)

    poscar_path = base_dir / "POSCAR"
    chgcar_path = base_dir / "CHGCAR"

    output_cif_path = base_dir / "Si.cif"
    output_cube_path = base_dir / "CHGCAR.cube"

    print("=" * 70)
    print("      ATOMKIT File Conversion: POSCAR -> CIF & CHGCAR -> Cube")
    print("=" * 70)

    # 1. Read POSCAR and export to CIF
    print(f"\n[1] Processing Crystal Structure...")
    if poscar_path.exists():
        print(f"    Reading: {poscar_path}")
        structure_obj = read(poscar_path)

        print(f"    Writing: {output_cif_path}")
        write(structure_obj, output_cif_path, fmt="cif")
        print("    [SUCCESS] Structure successfully converted to CIF!")
    else:
        print(f"    [ERROR] POSCAR file not found at: {poscar_path}")

    # 2. Read CHGCAR and export to Cube
    print(f"\n[2] Processing Volumetric Charge Density...")
    if chgcar_path.exists():
        print(f"    Reading: {chgcar_path}")
        volumetric_obj = read(chgcar_path)

        print(f"    Writing: {output_cube_path}")
        write(volumetric_obj, output_cube_path, fmt="cube")
        print("    [SUCCESS] Volumetric field successfully converted to Cube!")
    else:
        print(f"    [ERROR] CHGCAR file not found at: {chgcar_path}")

    print("\n" + "=" * 70)
    
    
if __name__ == "__main__":
#   demo_get_supported_formats()
   convert_si_datasets()
