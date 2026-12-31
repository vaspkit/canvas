"""Shared fixed-geometry references for property fitting and validation."""

from collections import Counter
from math import isfinite

import numpy as np


def volume_grid(ratios):
    """Return increasing V/V_ref values and the unstrained sample index."""
    grid = np.asarray(ratios)
    if (
        grid.ndim != 1
        or grid.dtype.kind not in "fiu"
        or len(grid) < 3
        or not np.isfinite(grid).all()
        or grid.min() <= 0
        or not np.all(grid[1:] > grid[:-1])
        or 1.0 not in grid[1:-1]
    ):
        raise ValueError(
            "Use increasing positive volume ratios bracketing and including 1"
        )
    return grid, int(np.flatnonzero(grid == 1)[0])


def volume_samples(cell, grid):
    """Apply F=(V/V_ref)^(1/3) I at fixed fractional coordinates in 3D."""
    if not all(cell.pbc):
        raise ValueError("Bulk EOS requires three periodic axes")
    cells = []
    for ratio in grid:
        sample = cell.copy()
        sample.lattice = cell.lattice * np.cbrt(ratio)
        sample.frac_coords = cell.frac_coords.copy()
        cells.append(sample)
    return cells


def formation_reference(host, defect, mu):
    """Return coefficients a,b for E_form=E_defect-a E_host-b (total eV).

    With fixed chemical potentials b=sum_s (N_def,s-N_host,s) mu_s.
    A monatomic bulk reservoir instead uses each model's own E_host/N_host.
    Charged defects and their electrostatic corrections are not inferred.
    """
    if tuple(host.pbc) != tuple(defect.pbc) or not np.allclose(
        host.lattice, defect.lattice, rtol=0, atol=1e-9
    ):
        raise ValueError("Use the same lattice and PBC for host and defect")
    delta = Counter(defect.elements)
    delta.subtract(host.elements)
    delta = {k: v for k, v in delta.items() if v}
    if mu == "bulk":
        if len(set(host.elements) | set(defect.elements)) != 1 or not all(host.pbc):
            raise ValueError("Bulk self-reference requires one periodic bulk species")
        return len(defect) / len(host), 0.0
    if (
        not isinstance(mu, dict)
        or set(mu) != set(delta)
        or any(type(v) not in (int, float) or not isfinite(v) for v in mu.values())
    ):
        raise ValueError("Provide finite chemical potentials in eV for changed species")
    return 1.0, sum(n * mu[k] for k, n in delta.items())
