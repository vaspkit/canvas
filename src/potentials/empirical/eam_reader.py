"""Read DYNAMO funcfl and setfl EAM tables into native NumPy arrays."""

from dataclasses import dataclass
import re

import numpy as np

from canvas.core.structure import Structure
from .eam_spline import resample


@dataclass
class EAMTables:
    elements: tuple
    drho: float
    dr: float
    cutoff: float
    rhomax: float
    embedding: np.ndarray
    density: np.ndarray
    pair: np.ndarray


def _float(token):
    value = float(token.replace("D", "e").replace("d", "e"))
    if not np.isfinite(value):
        raise ValueError("nonfinite numeric field")
    return value


def _table(tokens, count):
    return np.fromiter((_float(next(tokens)) for _ in range(count)), float, count=count)


def _grid(line):
    fields = line.split()
    if len(fields) != 5:
        raise ValueError("expected five grid fields")
    nrho, nr = int(fields[0]), int(fields[2])
    drho, dr, cutoff = map(_float, (fields[1], fields[3], fields[4]))
    if min(nrho, nr) < 4 or min(drho, dr, cutoff) <= 0:
        raise ValueError("invalid table sizes, grid spacing or cutoff")
    return nrho, drho, nr, dr, cutoff


def _metadata(tokens):
    number = int(next(tokens))
    _float(next(tokens))  # mass
    _float(next(tokens))  # lattice constant
    next(tokens)  # lattice type
    return number


def read_table(path, style, explicit_element=None):
    """Read one file; funcfl returns unmixed tables for later resampling."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        header = " ".join(lines[:1 if style == "eam" else 3])
        units = re.search(r"\bUNITS:\s*(\S+)", header)
        if units and units.group(1) != "metal":
            raise ValueError("only metal units are supported")
        if style == "eam":
            nrho, drho, nr, dr, cutoff = _grid(lines[2])
            number = _metadata(iter(lines[1].split()))
            element = Structure.Z_TO_ELEMENT.get(number)
            if explicit_element is not None:
                if element is not None and element != explicit_element:
                    raise ValueError(f"atomic number identifies {element}, expected {explicit_element}")
                element = explicit_element
            if element is None:
                raise ValueError("unknown funcfl element; supply an explicit element mapping")
            tokens = iter(" ".join(lines[3:]).split())
            embedding = _table(tokens, nrho)
            charge = _table(tokens, nr)
            density = _table(tokens, nr)
            result = EAMTables((element,), drho, dr, cutoff, (nrho-1)*drho,
                               embedding, density, charge)
        else:
            count, *elements = lines[3].split()
            n = int(count)
            if n < 1 or n != len(elements) or n != len(set(elements)):
                raise ValueError("invalid setfl element list")
            nrho, drho, nr, dr, cutoff = _grid(lines[4])
            tokens = iter(" ".join(lines[5:]).split())
            embedding = np.empty((n, nrho))
            fs = style == "eam/fs"
            density = np.empty((n,n,nr) if fs else (n,nr))
            for source in range(n):
                _metadata(tokens)
                embedding[source] = _table(tokens, nrho)
                if fs:
                    for receiver in range(n):
                        density[receiver, source] = _table(tokens, nr)
                else:
                    density[source] = _table(tokens, nr)
            pair = np.empty((n,n,nr))
            for i in range(n):
                for j in range(i+1):
                    pair[i,j] = pair[j,i] = _table(tokens, nr)
            result = EAMTables(tuple(elements), drho, dr, cutoff, (nrho-1)*drho,
                               embedding, density, pair)
        if next(tokens, None) is not None:
            raise ValueError("unexpected extra table data")
        return result
    except (ValueError, IndexError, StopIteration, RuntimeError) as exc:
        raise ValueError(f"[EAM] {path} ({style}): invalid or truncated table ({exc})") from exc


def mix_funcfl(tables):
    dr = max(t.dr for t in tables)
    drho = max(t.drho for t in tables)
    rmax = max((len(t.pair)-1)*t.dr for t in tables)
    rhomax = max(t.rhomax for t in tables)
    nr, nrho = int(rmax/dr + .5), int(rhomax/drho + .5)
    if min(nr, nrho) < 3:
        raise ValueError("[EAM] funcfl common grid must have at least three nodes")
    r_grid, rho_grid = np.arange(nr)*dr, np.arange(nrho)*drho
    embedding = np.stack([resample(t.embedding, t.drho, rho_grid) for t in tables])
    density = np.stack([resample(t.density, t.dr, r_grid) for t in tables])
    charge = np.stack([resample(t.pair, t.dr, r_grid) for t in tables])
    pair = (27.2*.529) * charge[:, None, :] * charge[None, :, :]
    return EAMTables(tuple(t.elements[0] for t in tables), drho, dr,
                     max(t.cutoff for t in tables), rhomax, embedding, density, pair)
