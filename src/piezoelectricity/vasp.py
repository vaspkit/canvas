"""Read VASP piezoelectric response, including the known issue 119 workaround."""

import re
from pathlib import Path

import numpy as np
import spglib

from canvas.polarization.normalization import E_A2_TO_C_M2

from .tensors import LABELS, PAIRS


def _matrix(text, marker):
    """Read a single, labelled C/m² block in engineering strain order."""
    headers = re.findall(r"^ *" + re.escape(marker) + r".*\(C/m\^2\) *$", text, re.M)
    if not headers:
        return None
    if len(headers) != 1:
        raise ValueError("Expected a single VASP piezoelectric response")
    rows = text.split(headers[0], 1)[1].splitlines()
    if len(rows) < 6:
        raise ValueError("Incomplete piezoelectric tensor")
    labels = [s.lower().replace("zx", "xz") for s in rows[1].split()]
    if sorted(labels) != sorted(LABELS):
        raise ValueError("Invalid piezoelectric column labels")
    fields = [line.split() for line in rows[3:6]]
    if [row[:1] for row in fields] != [["x"], ["y"], ["z"]]:
        raise ValueError("Missing Cartesian piezoelectric rows")
    values = np.array([row[1:] for row in fields], float)
    if values.shape != (3, 6) or not np.isfinite(values).all():
        raise ValueError("Invalid piezoelectric values")
    return values[:, [labels.index(key) for key in LABELS]]


def _reference(text):
    """Get the undisplaced reference cell and VASP's point-group action."""

    def read_rows(key, n):
        if key not in text:
            raise ValueError(f"Missing OUTCAR geometry block: {key}")
        lines = text.split(key, 1)[1].splitlines()[1 : n + 1]
        if len(lines) != n:
            raise ValueError("Incomplete OUTCAR reference geometry")
        return np.array([line.split()[:3] for line in lines], float)

    lattice = read_rows("direct lattice vectors", 3)
    volume = abs(np.linalg.det(lattice))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Invalid OUTCAR cell volume")
    isym = re.search(r"\bISYM\s*=\s*(-?\d+)", text)
    if not isym:
        raise ValueError("Missing OUTCAR symmetry setting")
    if int(isym[1]) <= 0:
        return volume, np.eye(3)[None]
    counts = re.search(r"ions per type\s*=\s*([0-9 ]+)", text)
    if not counts:
        raise ValueError("Missing OUTCAR species counts")
    types = np.fromstring(counts[1], dtype=int, sep=" ")
    species = np.repeat(np.arange(1, len(types) + 1), types)
    frac = read_rows("position of ions in fractional coordinates", len(species))
    tol = re.search(r"\bSYMPREC\s*=\s*(\S+)", text)
    ops = spglib.get_symmetry(
        (lattice, frac, species), symprec=float(tol[1]) if tol else 1e-5
    )
    if ops is None:
        raise ValueError("Cannot reconstruct the reference symmetry")
    expected = re.search(r"INISYM returns: Found\s+(\d+) space group", text)
    if expected and int(expected[1]) != len(ops["rotations"]):
        raise ValueError("OUTCAR and reconstructed symmetry operations disagree")
    rotations = np.unique(ops["rotations"], axis=0)
    return volume, lattice.T @ rotations @ np.linalg.inv(lattice.T)


def _contributions(text):
    """Project both printed terms before mapping Cartesian jk to Voigt J."""
    matches = list(
        re.finditer(
            r"PIEZOELECTRIC TENSOR FIELD DIRECTION\s+([123])\s+\(e\s+Angst\)", text
        )
    )
    if not matches:
        return None
    if [m[1] for m in matches] != list("123"):
        raise ValueError("Incomplete or repeated directional piezoelectric blocks")
    blocks = []
    for match in matches:
        lines = text[match.end() :].splitlines()[2:5]
        if not all("(" in line and line.rstrip().endswith(")") for line in lines):
            raise ValueError("Missing PAW values in piezoelectric direction")
        blocks.append([line.strip().removesuffix(")").split("(") for line in lines])
    data = np.array(
        [[[part.split() for part in row] for row in block] for block in blocks], float
    )
    if data.shape != (3, 3, 2, 3) or not np.isfinite(data).all():
        raise ValueError("Invalid directional piezoelectric data")
    volume, rotations = _reference(text)
    # Apply the same polar rank-three projection to the total and PAW terms.
    # Engineering shear is already in the strain, so e_i,yz has no factor 2.
    projected = np.einsum(
        "ria,rjb,rkc,abtc->tijk", rotations, rotations, rotations, data
    ) / len(rotations)
    projected *= E_A2_TO_C_M2 / volume
    tensors = np.stack([projected[:, :, j, k] for j, k in PAIRS], axis=-1)
    return tensors[0], tensors[1], volume


def read_vasp_piezoelectricity(outcar, *, paw119="auto"):
    """Read one original OUTCAR. Never consume a previously computed tensor.

    Return signed (3, 6) arrays in C/m², even for a sheet in a periodic box.
    The columns are xx, yy, zz, yz, xz, xy. Use 'patched' for a known patched
    executable. Only 'affected' explicitly opts an unrecognized build in.
    A missing correction leaves e0 and e unavailable, with raw values intact.
    """
    if paw119 not in ("auto", "patched", "affected"):
        raise ValueError("paw119 must be auto, patched or affected")
    text = Path(outcar).read_text(errors="replace")
    if "General timing" not in text or "hard stop" in text:
        raise ValueError("Incomplete VASP run")
    versions = re.findall(r"^\s*vasp\.(\d+\.\d+\.\d+)\b", text, re.M)
    if len(versions) > 1:
        raise ValueError("Split concatenated VASP runs before parsing")
    version = versions[0] if versions else None
    raw = _matrix(text, "PIEZOELECTRIC TENSOR (including local field effects)")
    if raw is None:
        raise ValueError("Missing clamped-ion piezoelectric tensor in C/m^2")
    ion = _matrix(text, "PIEZOELECTRIC TENSOR IONIC CONTR")
    methods = [
        tag
        for tag in ("LEPSILON", "LCALCEPS")
        if re.search(rf"^\s*{tag}\s*=\s*\.?T", text, re.M | re.I)
    ]
    if len(methods) != 1:
        raise ValueError("Expected exactly one response method in OUTCAR")
    method = methods[0]
    result = dict(
        version=version,
        method=method,
        e0_raw=raw,
        ei=ion,
        e_raw=None if ion is None else raw + ion,
        paw=None,
        e0=None,
        e=None,
        applied=False,
        voigt=list(LABELS),
        unit="C/m2",
    )
    if paw119 == "patched":
        result.update(status="patched", e0=raw.copy())
    elif paw119 == "auto" and not (
        version and (5, 0, 0) <= tuple(map(int, version.split("."))) <= (6, 6, 1)
    ):
        result.update(status="unverified_version")
    else:
        terms = _contributions(text)
        if terms is None:
            result.update(status="missing_paw")
            return result
        total, paw, volume = terms
        result.update(paw=paw, volume_a3=volume)
        # Five decimals are printed independently in e Å and C/m².
        precision = 5e-6 * (1 + np.sqrt(27) * E_A2_TO_C_M2 / volume)
        if re.search(r"^\s*(?:ISPIN\s*=\s*2|LNONCOLLINEAR\s*=\s*\.?T)", text, re.M):
            raise ValueError("Magnetic symmetry requires an independent PAW projection")
        if np.max(abs(raw - total)) <= precision:
            result.update(status="corrected", applied=True, e0=raw - 2 * paw)
        elif np.max(abs(raw - (total - 2 * paw))) <= precision:
            result.update(status="already_corrected", e0=raw.copy())
        else:
            raise ValueError("Directional blocks do not reproduce the printed tensor")
    if ion is not None and result["e0"] is not None:
        result["e"] = result["e0"] + ion
    return result


def response_columns(result, outcar, *, paw119="auto"):
    """Keep bulk finite differences and VASP #119 terms separate in C/m².

    Only a side-by-side display. The caller must independently establish
    structural, electrical and mechanical equivalence before comparison.
    """
    if (result["dimension"] != 3 or list(result["voigt"]) != list(LABELS)
            or not result.get("field_scans") or result.get("e") is None):
        raise ValueError("Use a valid bulk response with verified converse scans.")
    vasp = read_vasp_piezoelectricity(outcar, paw119=paw119)
    return dict(
        unit="C/m²", voigt=list(LABELS), conditions_matched=None,
        vasp={key: (value.tolist() if isinstance(value, np.ndarray) else value)
              for key, value in vasp.items()},
        finite_differences=[
            {key: row[key] for key in ("strain_step", "field_step_v_a",
                                        "e_ion_force", "e_ion_polarization")}
            for row in result["field_scans"]
        ],
    )
